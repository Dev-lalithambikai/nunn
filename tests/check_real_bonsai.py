#!/usr/bin/env python3
"""aios/ai/llama.nn on a real Bonsai model (PrismML's ternary Qwen3.5), a known-answer test.

    python3 tests/check_real_bonsai.py <model.gguf> [--bits 2|8|0]

The file is one of PrismML's GGUF packings (Q2_0, PQ2_0 or PTQ1_0), for example
Ternary-Bonsai-2-2B-Q2_0.gguf. A Nunn program built natively with nunnc loads it (the
ternary matrices kept in their 2 bits by default, so a 2B model needs about 1.2 GB), and
continues each prompt greedily. Bonsai's weights are stored in a Hadamard-rotated basis:
with the rotation, the shape of the layers or the ternary decoding wrong in any way, the
text comes out as gibberish (PrismML's own warning about runtimes that miss the
rotation), so the continuations must hold the known answers below. It also prints the
memory the program took, the load time and the speed (tokens a second), the numbers
docs/README.md records.

tests/compare_bonsai.py checks the same code against numpy on small synthetic files in
the same format; CI downloads the 2B model and runs this (.github/workflows/native.yml,
job real-model). The sandbox the project is developed in cannot download models.
"""
import pathlib, resource, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
# prompt, words of which one must be in the continuation
KNOWN = [("The capital of France is", ["Paris"]),
         ("1, 2, 3, 4, 5,", ["6"]),
         ("Water freezes at 0 degrees Celsius and boils at", ["100"])]
N = 12


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    bits = 2
    if "--bits" in sys.argv:
        bits = int(sys.argv[sys.argv.index("--bits") + 1])
        args = [a for a in args if a != str(bits)]
    path = pathlib.Path(args[0]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", "let t0 = clock()", f'let g = llama.load_gguf("{path}", {bits})',
                 'print("loaded in", round(value(clock() - t0), 1), "s")']
        for i, (p, _) in enumerate(KNOWN):
            lit = '"' + p.replace('"', '\\"') + '"'
            lines += [f"let ids{i} = llama.encode(g[1], {lit})",
                      f"let s{i} = clock()",
                      f"let out{i} = llama.run(g[0], ids{i}, {N})",
                      f'print("ids", ids{i}, "time", round(value(clock() - s{i}), 2), "tokens", len(out{i}))',
                      f'print("text", llama.decode(g[1], out{i}))']
        prog = tmp / "bonsai_real.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        exe = tmp / "bonsai_real"
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True)
        start = time.time()
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=7200)
        wall = time.time() - start
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024   # MiB (Linux gives KiB)
    print(r.stdout + r.stderr)
    out = r.stdout.splitlines()
    texts = [line[5:] for line in out if line.startswith("text ")]
    bad = 0
    if r.returncode != 0 or len(texts) != len(KNOWN):
        print("the Nunn program failed")
        sys.exit(1)
    for (p, want), got in zip(KNOWN, texts):
        ok = any(w in got for w in want)
        bad += not ok
        print(f"{'ok  ' if ok else 'BAD '} {p!r} -> {got!r}" + ("" if ok else f" (want one of {want})"))
    speeds = []
    for line in out:
        if line.startswith("ids "):
            parts = line.split()
            t, n = float(parts[parts.index("time") + 1]), int(parts[parts.index("tokens") + 1])
            if t > 0:
                speeds.append(n / t)
    print(f"{path.name}, weights read with quantize {bits or 'none'}: peak memory {rss:.0f} MiB, whole run {wall:.0f} s, "
          f"prompt + {N} tokens at {min(speeds, default=0):.2f}-{max(speeds, default=0):.2f} tokens/s")
    print(f"{len(KNOWN)} known answers: {bad} wrong")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
