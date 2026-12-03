#!/usr/bin/env python3
"""
AIOS Planner - the "brain" of a hardware-adaptive AI OS layer.

It probes the machine (CPU, RAM, GPU/VRAM, battery), then works out the best
way to run an LLM on it: which model size, which quantization, how many layers
go on the GPU, how many threads, and how long a context fits - without
starving the rest of the system. It prints a ready-to-run llama.cpp command.

Pure Python standard library. Works on Linux, macOS and Windows (best on Linux).

Usage:
    python3 aios_planner.py                 # auto: pick the best model that fits
    python3 aios_planner.py --model llama3-8b
    python3 aios_planner.py --mode eco      # battery-saver profile
    python3 aios_planner.py --json          # machine-readable plan
"""
import argparse, json, os, platform, re, shutil, subprocess

GiB = 1024 ** 3

# ---------------------------------------------------------------- model catalog
# params in billions; layers; kv_dim = n_kv_heads * head_dim (GQA aware)
MODELS = {
    "qwen2.5-0.5b": dict(params=0.5,  layers=24, kv_dim=128,  quality=1),
    "llama3.2-1b":  dict(params=1.2,  layers=16, kv_dim=512,  quality=2),
    "qwen2.5-1.5b": dict(params=1.5,  layers=28, kv_dim=256,  quality=3),
    "llama3.2-3b":  dict(params=3.2,  layers=28, kv_dim=1024, quality=4),
    "phi3-mini":    dict(params=3.8,  layers=32, kv_dim=3072, quality=5),
    "qwen2.5-7b":   dict(params=7.6,  layers=28, kv_dim=512,  quality=6),
    "llama3-8b":    dict(params=8.0,  layers=32, kv_dim=1024, quality=7),
    "gemma2-9b":    dict(params=9.2,  layers=42, kv_dim=2048, quality=7),
    "qwen2.5-14b":  dict(params=14.8, layers=48, kv_dim=1024, quality=8),
    "qwen2.5-32b":  dict(params=32.8, layers=64, kv_dim=1024, quality=9),
    "llama3-70b":   dict(params=70.6, layers=80, kv_dim=1024, quality=10),
    # PrismML's ternary Bonsai models (Qwen3.5 / Qwen3.8 bases): only one layer in four
    # keeps a KV cache, so kv_dim is that layer's (kv heads x 256) / 4
    "bonsai2-2b":    dict(params=1.88, layers=24, kv_dim=128, quality=4, ternary=True),
    "bonsai2-4b":    dict(params=4.2,  layers=32, kv_dim=256, quality=6, ternary=True),
    "bonsai2-9b":    dict(params=8.9,  layers=32, kv_dim=256, quality=7, ternary=True),
    "bonsai2.5-27b": dict(params=26.4, layers=64, kv_dim=256, quality=9, ternary=True),
}

# GGUF quantizations: effective bits per weight, quality penalty (lower = better)
QUANTS = [  # best first
    ("Q8_0",   8.5, 0), ("Q6_K", 6.6, 1), ("Q5_K_M", 5.7, 2),
    ("Q4_K_M", 4.85, 3), ("Q3_K_M", 3.9, 8), ("Q2_K", 2.6, 25),
]
# a ternary model's packings: the same weights, so no quality lost between them; Q2_0
# first (stock llama.cpp runs it), then PrismML's PQ2_0 and the smallest, PTQ1_0
TERNARY_QUANTS = [("Q2_0", 2.33, 0), ("PQ2_0", 2.20, 0), ("PTQ1_0", 1.83, 0)]

# ---------------------------------------------------------------- hardware probe
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""

def probe_ram():
    """Return (total_bytes, available_bytes)."""
    if os.path.exists("/proc/meminfo"):
        info = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
        total = info["MemTotal"]
        # respect container/cgroup limits (Docker, phones, SBCs)
        for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                lim = open(p).read().strip()
                if lim.isdigit() and int(lim) < total:
                    total = int(lim)
            except OSError:
                pass
        return total, min(info.get("MemAvailable", total), total)
    if platform.system() == "Darwin":
        total = int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
        return total, int(total * 0.6)
    if platform.system() == "Windows":
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        m = MS(); m.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total, m.avail
    return 4 * GiB, 2 * GiB

def probe_cpu():
    logical = os.cpu_count() or 1
    physical, flags, name = logical, set(), platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        txt = open("/proc/cpuinfo").read()
        cores = set(re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", txt))
        if cores:
            physical = len(cores)
        m = re.search(r"model name\s*:\s*(.+)", txt) or re.search(r"Hardware\s*:\s*(.+)", txt)
        if m:
            name = m.group(1).strip()
        f = re.search(r"^(flags|Features)\s*:\s*(.+)$", txt, re.M)
        if f:
            flags = set(f.group(2).split())
    elif platform.system() == "Darwin":
        physical = int(_run(["sysctl", "-n", "hw.physicalcpu"]) or logical)
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or name
    simd = [s for s in ("avx512f", "avx2", "avx", "neon", "asimd", "sve") if s in flags]
    if platform.machine() in ("arm64", "aarch64") and not simd:
        simd = ["neon"]
    return dict(name=name, logical=logical, physical=max(1, physical), simd=simd,
                arch=platform.machine())

def probe_gpu():
    """Return list of dicts: vendor, name, vram_total, vram_free, backend."""
    gpus = []
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits"])
        for line in out.strip().splitlines():
            n, t, f = [x.strip() for x in line.split(",")]
            gpus.append(dict(vendor="nvidia", name=n, vram_total=int(t) * 1024**2,
                             vram_free=int(f) * 1024**2, backend="cuda"))
    if shutil.which("rocm-smi") and not gpus:
        out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"])
        try:
            for card, d in json.loads(out).items():
                t = int(d.get("VRAM Total Memory (B)", 0)); u = int(d.get("VRAM Total Used Memory (B)", 0))
                gpus.append(dict(vendor="amd", name=card, vram_total=t, vram_free=t - u, backend="hip"))
        except Exception:
            pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        total, _ = probe_ram()  # Apple Silicon: unified memory, ~70% usable by GPU
        gpus.append(dict(vendor="apple", name="Apple Silicon GPU", vram_total=int(total * 0.7),
                         vram_free=int(total * 0.6), backend="metal", unified=True))
    if not gpus and (shutil.which("vulkaninfo") or os.path.exists("/dev/dri/renderD128")):
        gpus.append(dict(vendor="generic", name="Integrated/Vulkan GPU", vram_total=0,
                         vram_free=0, backend="vulkan", unified=True))
    return gpus

def probe_power():
    """Return (on_battery, percent) where known."""
    base = "/sys/class/power_supply"
    if os.path.isdir(base):
        on_bat, pct = False, None
        for d in os.listdir(base):
            p = os.path.join(base, d)
            try:
                typ = open(os.path.join(p, "type")).read().strip()
                if typ == "Battery":
                    pct = int(open(os.path.join(p, "capacity")).read())
                    on_bat = open(os.path.join(p, "status")).read().strip() == "Discharging"
            except OSError:
                pass
        return on_bat, pct
    return False, None

# ---------------------------------------------------------------- planner
def weights_bytes(m, bpw):
    return m["params"] * 1e9 * bpw / 8

def kv_bytes(m, ctx, kv_bits=16):
    return 2 * m["layers"] * ctx * m["kv_dim"] * kv_bits / 8

def plan(hw, model_name=None, mode="balanced", min_ctx=2048):
    ram_total, ram_avail = hw["ram"]
    # Always leave room for the OS & apps. Eco mode leaves more.
    reserve = {"eco": 0.40, "balanced": 0.25, "max": 0.12}[mode]
    ram_budget = max(0, min(ram_avail, ram_total * (1 - reserve)) - 0.5 * GiB)

    gpu = hw["gpus"][0] if hw["gpus"] else None
    vram_budget = 0
    if gpu and not gpu.get("unified"):
        vram_budget = max(0, gpu["vram_free"] - 0.6 * GiB)  # driver/context overhead
    elif gpu and gpu.get("unified") and gpu["vram_total"]:
        vram_budget = ram_budget  # unified: GPU and CPU share the same pool
    total_budget = ram_budget + (vram_budget if gpu and not gpu.get("unified") else 0)

    # Rough decode speed: LLM generation is memory-bandwidth bound,
    # so tokens/sec ~= usable bandwidth / bytes of weights read per token.
    if gpu and gpu["backend"] in ("cuda", "hip"):
        bw = 300 * GiB
    elif gpu and gpu["backend"] == "metal":
        bw = 100 * GiB
    else:
        bw = min(60, 7 * hw["cpu"]["physical"]) * GiB
    min_tps = {"eco": 8, "balanced": 6, "max": 3}[mode]

    candidates = [model_name] if model_name else sorted(MODELS, key=lambda k: -MODELS[k]["quality"])
    best = None
    for name in candidates:
        m = MODELS[name]
        for qname, bpw, penalty in (TERNARY_QUANTS if m.get("ternary") else QUANTS):
            w = weights_bytes(m, bpw) * 1.05  # +5% for graph / scratch buffers
            # pick the biggest context (power of 2) that still fits
            for ctx in (32768, 16384, 8192, 4096, 2048):
                if ctx < min_ctx:
                    continue
                kv_bits = 8 if mode != "max" else 16  # quantized KV cache saves ~50%
                need = w + kv_bytes(m, ctx, kv_bits)
                tps = bw / w
                if need <= total_budget and (model_name or tps >= min_tps):
                    score = m["quality"] * 10 - penalty + (ctx >= 8192)
                    if best is None or score > best["score"]:
                        best = dict(model=name, quant=qname, ctx=ctx, kv_bits=kv_bits,
                                    weights=w, need=need, score=score, tps=round(tps, 1))
                    break
            # quality ladder: a smaller quant of a bigger model is usually better
            # than a big quant of a smaller model, so keep scanning
    if not best:
        return dict(error="Not enough free memory for even the smallest model. "
                          "Close apps or add swap / zram.")

    m = MODELS[best["model"]]
    # GPU offload: how many transformer layers fit in VRAM
    if gpu and gpu.get("unified") and gpu["backend"] == "metal":
        ngl = m["layers"] + 1
    elif gpu and vram_budget > 0:
        per_layer = best["weights"] / m["layers"] + kv_bytes(m, best["ctx"], best["kv_bits"]) / m["layers"]
        ngl = min(m["layers"] + 1, int(vram_budget // per_layer))
    else:
        ngl = 0

    phys = hw["cpu"]["physical"]
    threads = {"eco": max(1, phys // 2), "balanced": max(1, phys - 1 if phys > 4 else phys), "max": phys}[mode]
    if ngl >= m["layers"]:
        threads = min(threads, 4)  # GPU does the work; don't burn CPU

    flags = ["-m", f"models/{best['model']}-{best['quant']}.gguf",
             "-c", str(best["ctx"]), "-t", str(threads), "-ngl", str(ngl),
             "--mlock" if best["need"] < ram_budget * 0.8 else "--no-mmap"]
    if best["kv_bits"] == 8:
        flags += ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]
    best.update(threads=threads, gpu_layers=ngl, total_layers=m["layers"],
                ram_budget=ram_budget, vram_budget=vram_budget, mode=mode,
                command="llama-server " + " ".join(flags) + " --host 127.0.0.1 --port 8080")
    return best

# ---------------------------------------------------------------- main
def gb(x):
    return f"{x / GiB:.1f} GB"

def main():
    ap = argparse.ArgumentParser(description="Hardware-adaptive LLM planner")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--mode", choices=["eco", "balanced", "max"])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    on_bat, pct = probe_power()
    mode = a.mode or ("eco" if on_bat and (pct or 100) < 50 else "balanced")
    hw = dict(ram=probe_ram(), cpu=probe_cpu(), gpus=probe_gpu(), power=(on_bat, pct))
    p = plan(hw, a.model, mode)

    if a.json:
        print(json.dumps(dict(hardware=hw, plan=p), indent=2, default=str)); return

    c = hw["cpu"]
    print("=== Hardware ===")
    print(f"CPU   : {c['name']} | {c['physical']} cores / {c['logical']} threads | SIMD: {', '.join(c['simd']) or 'none'}")
    print(f"RAM   : {gb(hw['ram'][0])} total, {gb(hw['ram'][1])} free")
    for g in hw["gpus"] or [dict(name="none", backend="cpu", vram_total=0)]:
        print(f"GPU   : {g['name']} [{g['backend']}] {gb(g['vram_total']) if g['vram_total'] else ''}")
    print(f"Power : {'battery ' + str(pct) + '%' if on_bat else 'plugged in / unknown'} -> mode '{mode}'")
    print("\n=== Plan ===")
    if "error" in p:
        print(p["error"]); return
    print(f"Model     : {p['model']} @ {p['quant']}  (~{gb(p['need'])} incl. cache)")
    print(f"Speed     : ~{p['tps']} tokens/sec (estimate)")
    print(f"Context   : {p['ctx']} tokens (KV cache {p['kv_bits']}-bit)")
    print(f"GPU layers: {p['gpu_layers']}/{p['total_layers']}   CPU threads: {p['threads']}")
    print(f"Budget    : RAM {gb(p['ram_budget'])}, VRAM {gb(p['vram_budget'])}")
    print(f"\nRun:\n  {p['command']}")

if __name__ == "__main__":
    main()
