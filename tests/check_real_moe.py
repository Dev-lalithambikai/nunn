#!/usr/bin/env python3
"""MoE expert offload on a real mixture-of-experts model (llama.split_experts and
llama.expert_cache, decision 118; tracker row 50). CI: MiniMind-3-MoE. The model is copied
with each expert in a file of its own, then each prompt runs three ways, each
in a process of its own (built as native code): the whole model, and the split model
keeping 2 and 1 experts in memory. The ids must be the same; the peak memory (VmHWM) and
time of each way are printed, so what offload saves on real weights is measured.

    python3 tests/check_real_moe.py MODEL-FOLDER
"""
import pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Water boils at"]
N = 16


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        split = tmp / "experts"
        split.mkdir()
        (tmp / "split.nn").write_text(f'import llama\nprint(llama.split_experts("{model}", "{split}"))\n', encoding="utf-8")
        prompts = "[" + ", ".join('"' + p + '"' for p in PROMPTS) + "]"
        (tmp / "run.nn").write_text(f"""import llama
let a = args()
if int(a[1]) > 0 {{ llama.expert_cache(int(a[1])) }}
llama.use(a[0])
let t0 = clock()
for p in {prompts} {{ print(llama.run(llama.M[0], llama.encode(llama.T[0], p), {N})) }}
print(clock() - t0)
for line in lines(read("/proc/self/status")) {{
    if find(line, "VmHWM") == 0 {{ print(line) }}
}}
""", encoding="utf-8")
        for name in ("split", "run"):
            subprocess.run([str(NUNNC), "build", str(tmp / f"{name}.nn"), "-o", str(tmp / name)], check=True)
        r = subprocess.run([str(tmp / "split")], capture_output=True, text=True)
        if r.returncode:
            print(f"split_experts failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            sys.exit(1)
        print(f"info {model.name}: {r.stdout.strip()} experts written to files of their own")
        bad, want = 0, None
        for label, folder, keep in (("whole", model, 0), ("2 experts kept", split, 2), ("1 expert kept", split, 1)):
            r = subprocess.run([str(tmp / "run"), str(folder), str(keep)], capture_output=True, text=True, timeout=3600)
            out = r.stdout.splitlines()
            if r.returncode or len(out) != len(PROMPTS) + 2:
                print(f"DIFF {label}: the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
                bad += 1
                continue
            ids, took, peak = out[:len(PROMPTS)], out[-2], out[-1].split(":", 1)[1].strip()
            want = want or ids
            ok = ids == want
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {label}: {'the same ids' if ok else 'other ids'}, peak memory {peak}, "
                  f"{len(PROMPTS)} prompts + {N} tokens in {took}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
