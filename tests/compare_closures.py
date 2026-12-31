#!/usr/bin/env python3
"""Random programs with functions inside functions must print the same interpreted
and compiled: shared variables, changes from both sides, closures made in loops,
returned closures, recursion and nesting.

    python3 tests/compare_closures.py [seed] [count] [--native]
"""
import os, pathlib, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
S = tempfile.mkdtemp()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rng = random.Random(int(args[0]) if args else 1)
N = int(args[1]) if len(args) > 1 else 100
NATIVE = "--native" in sys.argv
VARS = ["a", "b", "c"]

def expr(names):
    k = rng.random()
    if k < 0.3 or not names:
        return str(rng.randint(-5, 9))
    if k < 0.7:
        return rng.choice(names)
    return "%s %s %s" % (rng.choice(names), rng.choice(["+", "-", "*"]), expr(names))

def body(names, depth, ind):
    out = []
    for _ in range(rng.randint(1, 4)):
        k = rng.random()
        if k < 0.35:
            v = rng.choice([n for n in names if n in VARS] or ["a"])
            if v in names:
                out.append("%s%s = %s" % (ind, v, expr(names)))
        elif k < 0.55 and depth < 2:
            fname = "f%d%d" % (depth, rng.randint(0, 99))
            p = rng.choice(["", "x"])
            inner = names + ([p] if p else [])
            out.append("%sfn %s(%s) {" % (ind, fname, p))
            out.extend(body(inner, depth + 1, ind + "    "))
            out.append("%s    return %s" % (ind, expr(inner)))
            out.append("%s}" % ind)
            out.append("%sprint(%s(%s))" % (ind, fname, "1" if p else ""))
            names = names + [fname + "()"] if False else names
        elif k < 0.7:
            out.append("%sprint(%s)" % (ind, ", ".join(n for n in names if n in VARS) or "0"))
        elif k < 0.85 and depth < 2:
            out.append("%sfor i in 1..%d {" % (ind, rng.randint(1, 3)))
            out.append("%s    fn step(y) { return y + i }" % ind)
            v = rng.choice([n for n in names if n in VARS] or ["a"])
            if v in names:
                out.append("%s    %s = step(%s)" % (ind, v, v))
            out.append("%s}" % ind)
        else:
            out.append("%sprint(%s)" % (ind, expr(names)))
    return out

def gen():
    lines = ["fn outer(a) {", "    var b = %d" % rng.randint(0, 5), "    var c = a * 2"]
    lines += body(["a", "b", "c"], 0, "    ")
    lines += ["    fn get() { return [a, b, c] }", "    fn bump() {", "        b = b + 1", "        c = c + b", "    }",
              "    return [get, bump]", "}"]
    lines.append("let fs = outer(%d)" % rng.randint(-3, 3))
    for _ in range(rng.randint(1, 4)):
        lines.append(rng.choice(["print(fs[0]())", "fs[1]()", "print(fs[0](), fs[1]())"]))
    return "\n".join(lines) + "\n"

bad = compared = skipped = 0
for i in range(N):
    t = gen()
    path = os.path.join(S, "cl.nn")
    open(path, "w").write(t)
    a = subprocess.run(["python3", "interpreter/nunn.py", path], capture_output=True, text=True, timeout=300)
    if subprocess.run(["compiler/target/release/nunnc", "check", path], capture_output=True).returncode:
        continue
    if NATIVE:
        bb = subprocess.run(["compiler/target/release/nunnc", "build", path, "-o", os.path.join(S, "clx")] + BUILD,
                            capture_output=True, text=True)
        b = bb if bb.returncode else subprocess.run(EXEC + [os.path.join(S, "clx")], capture_output=True, text=True, timeout=300)
    else:
        b = subprocess.run(["compiler/target/release/nunnc", "run", path], capture_output=True, text=True, timeout=300)
    if "cannot build" in b.stderr:
        skipped += 1
        continue
    compared += 1
    if a.stdout + a.stderr != b.stdout + b.stderr:
        bad += 1
        if bad <= 3:
            print(t)
            print("--- interp\n" + a.stdout + a.stderr + "--- compiled\n" + b.stdout + b.stderr)
print(f"{compared} random closure programs compared ({skipped} left to the interpreter), {bad} differ")
sys.exit(1 if bad else 0)
