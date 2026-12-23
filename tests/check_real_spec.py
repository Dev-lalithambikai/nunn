#!/usr/bin/env python3
"""Speculative decoding on a real model pair (llama.speculate, decision 101; tracker row
50): a small model drafting for a larger one of the same family (CI: SmolLM2-135M-Instruct
for SmolLM2-360M-Instruct). Built as native code; each prompt is run by the large model
alone and then with the draft guessing k tokens (k = 2, 4), and must give the same ids
(speculation may only change the time). Prints tokens a second each way and how many
guesses were kept, so the speed-up on real weights is measured, not predicted.

    python3 tests/check_real_spec.py LARGE-FOLDER DRAFT-FOLDER
"""
import pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Water boils at",
           "Once upon a time, there was a little"]
N = 32


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    large, draft = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        prompts = "[" + ", ".join('"' + p + '"' for p in PROMPTS) + "]"
        (tmp / "spec.nn").write_text(f"""import llama
let small = llama.load("{draft}")
llama.use("{large}")
let big = llama.M[0]
let prompts = {prompts}
var want = []
var t0 = clock()
var made = 0
for p in prompts {{
    let ids = llama.run(big, llama.encode(llama.T[0], p), {N})
    push(want, ids)
    made = made + len(ids)
}}
print("alone", made, clock() - t0)
for k in [2, 4] {{
    llama.speculate(small, k)
    let before = [llama.SPEC["drafted"], llama.SPEC["kept"]]
    t0 = clock()
    var same = 0
    var i = 0
    for p in prompts {{
        if llama.run(big, llama.encode(llama.T[0], p), {N}) == want[i] {{ same = same + 1 }}
        i = i + 1
    }}
    print("k", k, clock() - t0, same, llama.SPEC["drafted"] - before[0], llama.SPEC["kept"] - before[1])
}}
""", encoding="utf-8")
        exe = tmp / "spec"
        subprocess.run([str(NUNNC), "build", str(tmp / "spec.nn"), "-o", str(exe)], check=True)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=3600)
        if r.returncode:
            print(f"the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            sys.exit(1)
        # (clock() gives seconds with their unit: the "s" words are left out)
        lines = [[x for x in l.split() if x != "s"] for l in r.stdout.splitlines()]
        made, alone = int(lines[0][1]), float(lines[0][2])
        print(f"info {large.name} alone: {made} tokens in {alone:.1f} s ({made / alone:.2f} tokens/s)")
        bad = 0
        for _, k, took, same, drafted, kept in lines[1:]:
            ok = int(same) == len(PROMPTS)
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {draft.name} drafting {k} tokens: the same ids for {same} of {len(PROMPTS)} "
                  f"prompts, {float(took):.1f} s ({made / float(took):.2f} tokens/s, {alone / float(took):.2f}x), "
                  f"{kept} of {drafted} guesses kept")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
