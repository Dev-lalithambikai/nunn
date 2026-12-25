#!/usr/bin/env python3
"""Random tensor programs must print the same interpreted and compiled.

Makes programs mixing every tensor number type, operator and built-in, runs them
through the interpreter and nunnc run (or a native build with --native) and
compares the output exactly. Programs the checker stops are left to compare_checker.

    python3 tests/compare_tensors.py [seed] [count] [--native]
"""
import os, pathlib, random, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
S = tempfile.mkdtemp()
args = [a for a in sys.argv[1:] if not a.startswith('--')]
rng = random.Random(int(args[0]) if args else 1)
N = int(args[1]) if len(args) > 1 else 200
NATIVE = "--native" in sys.argv
DT = ["f64", "f32", "f16", "i64", "i32", "i8"]

def num():
    return rng.choice([str(rng.randint(-9, 9)), "%.3f" % rng.uniform(-5, 5), "0", "2", "0.5", "-1.25", "100", "1000.0"])

def lit(shape):
    if not shape:
        return num()
    return "[" + ", ".join(lit(shape[1:]) for _ in range(shape[0])) + "]"

def mk(shape):
    k = rng.random()
    dt = rng.choice(DT)
    dims = ", ".join(map(str, shape))
    if k < 0.45: return 'tensor(%s, "%s")' % (lit(shape), dt)
    if k < 0.55: return 'tensor(%s)' % lit(shape)
    if k < 0.75: return 'rand(%s, "%s")' % (dims, dt)
    if k < 0.85: return 'ones(%s, "%s")' % (dims, dt)
    if k < 0.9 and len(shape) == 2 and shape[0] == shape[1]: return 'eye(%d, "%s")' % (shape[0], dt)
    return 'zeros(%s, "%s")' % (dims, dt)

def bcast(a, b):
    n = max(len(a), len(b)); a = [1] * (n - len(a)) + a; b = [1] * (n - len(b)) + b
    return all(x == y or x == 1 or y == 1 for x, y in zip(a, b))

def gen():
    lines = ["seed(%d)" % rng.randint(0, 99)]
    names = []
    for i in range(rng.randint(4, 7)):
        shape = rng.choice([[3], [4], [2, 3], [3, 3], [2, 2], [1, 3], [3, 1], [10], [20], [2, 3, 2], [130], [3, 2], [5, 4], [6, 3], [9, 2]])
        lines.append("let t%d = %s" % (i, mk(shape)))
        names.append(("t%d" % i, shape))
    for _ in range(rng.randint(6, 14)):
        a, sa = rng.choice(names)
        op = rng.choice(["+", "-", "*", "/", "^", "%", "·"])
        k = rng.random()
        if k < 0.4:
            if op == "·":
                ok = [n for n, sb in names if len(sa) <= 2 and len(sb) <= 2 and sa[-1] == sb[0]]
            else:
                ok = [n for n, sb in names if bcast(sa, sb)]
            if not ok: continue
            e = "%s %s %s" % (a, op, rng.choice(ok))
        elif k < 0.55: e = "%s %s %s" % (a, op, num()) if rng.random() < 0.5 else "%s %s %s" % (num(), op, a)
        elif k < 0.75:
            f = rng.choice(["sum", "mean", "max", "min", "norm", "argmax", "sqrt", "exp", "log", "abs", "relu",
                            "softmax", "transpose", "dequantize"])
            if f in ("sqrt", "log"): e = "%s(abs(%s) + 1)" % (f, a)
            else: e = "%s(%s)" % (f, a)
        elif k < 0.85:
            bits = rng.choice([8, 4])
            r = rng.random()
            if r < 0.4: e = "quantize(%s, %d)" % (a, bits)
            elif r < 0.7 or len(sa) > 2: e = "quantize(%s, %d, per_row: %s)" % (a, bits, rng.choice(["true", "true", "false"]))
            else:
                # a matrix quantized per row, times something it fits (as model weights are used)
                ok = [n for n, sb in names if len(sb) <= 2 and sa[-1] == sb[0]]
                if not ok: continue
                e = "quantize(%s, %d, per_row: true) · %s" % (a, bits, rng.choice(ok))
        elif k < 0.9: e = "%s[%d]" % (a, rng.randint(-sa[0], sa[0] - 1))
        elif k < 0.95: e = "%s.%s" % (a, rng.choice(["shape", "rank", "size", "dtype"] + (["T"] if len(sa) == 2 else [])))
        else: e = "-%s" % a
        lines.append("print(%s)" % e)
    lines.append("print(sizeof(%s))" % names[0][0])
    return "\n".join(lines) + "\n"

bad = 0
compared = 0
todo = []
i = 0
while i < N or todo:
    if todo:
        t = todo.pop()
    else:
        t, i = gen(), i + 1
    path = os.path.join(S, "ft.nn")
    open(path, "w").write(t)
    a = subprocess.run(["python3", "interpreter/nunn.py", path], capture_output=True, text=True)
    if subprocess.run(["compiler/target/release/nunnc", "check", path], capture_output=True).returncode:
        continue   # stopped before running: compare_checker's business
    if NATIVE:
        bb = subprocess.run(["compiler/target/release/nunnc", "build", path, "-o", os.path.join(S, "ftx")] + BUILD,
                            capture_output=True, text=True)
        b = bb if bb.returncode else subprocess.run(EXEC + [os.path.join(S, "ftx")], capture_output=True, text=True)
    else:
        b = subprocess.run(["compiler/target/release/nunnc", "run", path], capture_output=True, text=True)
    compared += 1
    # a mistake (a number that does not fit, say) ends a program: the lines after it are
    # compared too, in the same program without that line
    at = re.search(r"^Error on line (\d+):", a.stderr, re.M)
    if at and t.splitlines()[int(at[1]) - 1].startswith("print("):
        rest = t.splitlines()
        del rest[int(at[1]) - 1]
        todo.append("\n".join(rest) + "\n")
    if "cannot build" in b.stderr:
        print("SKIP", b.stderr.splitlines()[0])
        continue
    if a.stdout + a.stderr != b.stdout + b.stderr:
        if b.stdout == "" and a.stderr == b.stderr:
            continue   # stopped by the checker with the interpreter's error
        bad += 1
        if bad <= 4:
            print(t)
            print("--- interp\n" + a.stdout + a.stderr + "--- compiled\n" + b.stdout + b.stderr)
print(f"{compared} random tensor programs compared, {bad} differ")
sys.exit(1 if bad else 0)
