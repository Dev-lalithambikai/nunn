#!/usr/bin/env python3
"""from_json() in the interpreter (Python's json) against the runtime's own JSON reader
(compiler/src/json.rs): random JSON documents, written in different styles, and broken
copies of them (a character dropped, added or changed). Each must give the same value
or the same mistake.

    python3 tests/compare_json.py [seed] [count]
"""
import json, pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
CHARS = "abc xyz019_-./\\\"\n\t{}[]:,"

def rand_value(rng, depth=0):
    k = rng.randrange(9 if depth < 3 else 6)
    if k == 0: return rng.randrange(-1000, 1000)
    if k == 1: return rng.choice([0.5, -2.25, 1e-5, 3.0, 1.5e300, -0.0, 123456789.125])
    if k == 2: return "".join(rng.choice(CHARS) for _ in range(rng.randrange(6)))
    if k == 3: return rng.choice([True, False, None])
    if k == 4: return rng.choice([2 ** 63 - 1, -2 ** 63, 2 ** 64, 10 ** 20])
    if k == 5: return "தமிழ் ✓"
    if k in (6, 7): return [rand_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {"".join(rng.choice("abk") for _ in range(rng.randrange(1, 3))): rand_value(rng, depth + 1)
            for _ in range(rng.randrange(4))}

def rand_text(rng):
    v = rand_value(rng)
    style = rng.randrange(3)
    if style == 0: t = json.dumps(v)
    elif style == 1: t = json.dumps(v, indent=rng.randrange(1, 3), ensure_ascii=False)
    else: t = json.dumps(v, separators=(",", ":"))
    return t.replace("1e-05", rng.choice(["1e-05", "1E-5", "0.00001", "1e-5"]))

def broken(rng, t):
    if not t: return "x"
    i = rng.randrange(len(t))
    k = rng.randrange(3)
    if k == 0: return t[:i] + t[i + 1:]
    if k == 1: return t[:i] + rng.choice(",]}\"\\:0.e-+ tnx") + t[i:]
    return t[:i] + rng.choice(",]}\"\\:0.e-+ tnx") + t[i + 1:]

def literal(t):
    return '"' + t.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") \
        .replace("\r", "\\r") + '"'

def run_both(prog):
    a = subprocess.run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                       capture_output=True, text=True, timeout=60)
    b = subprocess.run([str(NUNNC), "run", str(prog)], capture_output=True, text=True, timeout=60)
    return a.stdout + a.stderr, b.stdout + b.stderr

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 150
    rng = random.Random(seed)
    good = [rand_text(rng) for _ in range(count)]
    bad = [broken(rng, rng.choice(good)) for _ in range(count)]
    differ = 0
    with tempfile.TemporaryDirectory() as d:
        prog = pathlib.Path(d) / "j.nn"
        # the documents that are JSON: one program prints them all
        valid = []
        for t in good + bad:
            try:
                json.loads(t)
                valid.append(t)
            except ValueError:
                pass
        prog.write_text("".join(f"print(from_json({literal(t)}))\n" for t in valid), encoding="utf-8")
        a, b = run_both(prog)
        if a != b:
            differ += 1
            print("DIFFER on the valid documents:\n" + a[:2000] + "\n---\n" + b[:2000])
        # the others, one at a time: each must be the same mistake (or the same value)
        others = [t for t in bad if t not in valid]
        for t in others:
            prog.write_text(f"print(from_json({literal(t)}))\n", encoding="utf-8")
            a, b = run_both(prog)
            if a != b:
                differ += 1
                print(f"DIFFER on {t!r}:\n{a}---\n{b}")
    print(f"{len(valid)} JSON documents and {len(others)} broken ones: {differ} differ")
    sys.exit(1 if differ else 0)

if __name__ == "__main__":
    main()
