#!/usr/bin/env python3
"""The AIOS planner in Ganit (aios/planner.gn) must make the same plan as the Python
one (aios/aios_planner.py) for every machine: 400 made-up machines (RAM, free RAM,
cores, GPU, power mode, a chosen model or not), run with the interpreter, with
`ganitc run` and as a native program built by `ganitc build`.

    python3 tests/compare_planner.py
"""
import os, pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "aios"))
import aios_planner as py  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

GANIT = ROOT / "interpreter" / "ganit.py"
GANITC = ROOT / "compiler" / "target" / "release" / "ganitc"
GiB = 1024 ** 3

def machines(n=400):
    rng = random.Random(2026)
    out = []
    for _ in range(n):
        total = rng.choice([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128]) * GiB
        avail = total * rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])
        cores = rng.choice([1, 2, 4, 6, 8, 16])
        kind = rng.choice(["none", "nvidia-small", "nvidia-big", "apple", "vulkan"])
        gpus = {
            "none": [],
            "nvidia-small": [dict(name="GPU", backend="cuda", vram_total=6 * GiB, vram_free=5.5 * GiB, unified=False)],
            "nvidia-big": [dict(name="GPU", backend="cuda", vram_total=24 * GiB, vram_free=23 * GiB, unified=False)],
            "apple": [dict(name="GPU", backend="metal", vram_total=total * 0.7, vram_free=total * 0.6, unified=True)],
            "vulkan": [dict(name="GPU", backend="vulkan", vram_total=0.0, vram_free=0.0, unified=True)],
        }[kind]
        mode = rng.choice(["eco", "balanced", "max"])
        model = rng.choice(["", "", "", "llama3-8b", "qwen2.5-0.5b", "qwen2.5-14b"])
        out.append((float(total), float(avail), cores, gpus, mode, model))
    return out

def show(v):
    """How Ganit prints a number."""
    return str(int(v)) if float(v).is_integer() else repr(v)

def python_line(m):
    total, avail, cores, gpus, mode, model = m
    hw = dict(ram=(total, avail), cpu=dict(physical=cores), gpus=[dict(g) for g in gpus])
    for g in hw["gpus"]:
        if not g["unified"]:
            del g["unified"]   # the Python planner looks for the key itself
    p = py.plan(hw, model or None, mode)
    if "error" in p:
        return p["error"]
    return (f"{p['model']} {p['quant']} {p['ctx']} {p['kv_bits']} {p['gpu_layers']} {p['threads']} "
            f"{show(p['tps'])} | {p['command']}")

def ganit_program(ms):
    def gpu(g):
        return (f'p.Gpu("{g["name"]}", "{g["backend"]}", {float(g["vram_total"])!r}, '
                f'{float(g["vram_free"])!r}, {str(g["unified"]).lower()})')
    rows = []
    for total, avail, cores, gpus, mode, model in ms:
        rows.append(f'    [p.Hardware({total!r}, {avail!r}, {cores}, [{", ".join(gpu(g) for g in gpus)}]), '
                    f'"{mode}", "{model}"],')
    return ("import planner as p\n"
            "let cases = [\n" + "\n".join(rows) + "\n]\n"
            "for c in cases {\n"
            "    let r = p.plan(c[0], c[2], c[1])\n"
            "    if has(r, \"error\") { print(r[\"error\"]) } else {\n"
            "        print(r[\"model\"], r[\"quant\"], r[\"ctx\"], r[\"kv_bits\"], r[\"gpu_layers\"], r[\"threads\"],\n"
            "              r[\"tps\"], \"|\", r[\"command\"])\n"
            "    }\n"
            "}\n")

def main():
    ms = machines()
    expected = [python_line(m) for m in ms]
    fd, name = tempfile.mkstemp(suffix=".gn", dir=ROOT / "aios")
    probe = pathlib.Path(name)
    failed = 0
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(ganit_program(ms))
        runs = [("interpreter", [sys.executable, str(GANIT), str(probe)])]
        if GANITC.exists():
            runs.append(("ganitc run", [str(GANITC), "run", str(probe)]))
            exe = pathlib.Path(tempfile.mkdtemp()) / "plans"
            b = subprocess.run([str(GANITC), "build", str(probe), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode == 0:
                runs.append(("native", EXEC + [str(exe)]))
            else:
                print("native build failed:", b.stderr)
                failed += 1
        for label, cmd in runs:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            got = (r.stdout + r.stderr).splitlines()
            bad = [i for i in range(len(ms)) if i >= len(got) or got[i] != expected[i]]
            if bad or len(got) != len(ms):
                failed += 1
                i = bad[0] if bad else len(ms)
                print(f"{label}: {len(bad)} plans differ; first, machine {i}: {ms[i] if i < len(ms) else ''}\n"
                      f"  python: {expected[i] if i < len(ms) else ''}\n  ganit : {got[i] if i < len(got) else ''}")
            else:
                print(f"{label}: all {len(ms)} plans match the Python planner")
    finally:
        probe.unlink()
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
