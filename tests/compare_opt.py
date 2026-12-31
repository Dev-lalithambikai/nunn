#!/usr/bin/env python3
"""Random programs full of constants, branches and loops must print the same
interpreted, compiled with the optimiser (SSA constant propagation included), compiled
without it (NUNN_NO_OPT=1) and, with --native, as native code.

    python3 tests/compare_opt.py [seed] [count] [--native]
"""
import os, pathlib, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
S = tempfile.mkdtemp()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rng = random.Random(int(args[0]) if args else 1)
N = int(args[1]) if len(args) > 1 else 150
NATIVE = "--native" in sys.argv
NUNNC = "compiler/target/release/nunnc"


def ival(names):
    k = rng.random()
    if k < 0.35 or not names["int"]:
        return str(rng.randint(-6, 9))
    if k < 0.7:
        return rng.choice(names["int"])
    return "%s %s %s" % (rng.choice(names["int"]), rng.choice(["+", "-", "*"]), rng.randint(-3, 5))


def fval(names):
    k = rng.random()
    if k < 0.4 or not names["f64"]:
        return rng.choice(["0.5", "1.25", "-2.0", "3.0", "0.1"])
    if k < 0.7:
        return rng.choice(names["f64"])
    return "%s %s %s" % (rng.choice(names["f64"]), rng.choice(["+", "-", "*", "/"]), rng.choice(["2.0", "0.5", "4.0"]))


def bval(names):
    k = rng.random()
    if k < 0.3 and names["bool"]:
        return rng.choice(names["bool"])
    if k < 0.5:
        return rng.choice(["true", "false"])
    if k < 0.8:
        return "%s %s %s" % (ival(names), rng.choice(["<", "<=", ">", ">=", "==", "!="]), ival(names))
    return "%s %s %s" % (fval(names), rng.choice(["<", ">", "=="]), fval(names))


def body(names, depth, ind, out, counter):
    for _ in range(rng.randint(2, 5)):
        k = rng.random()
        if k < 0.2:
            t = rng.choice(["int", "f64", "bool"])
            v = "%s%d" % (t[0], len(names[t]) + 10 * depth + rng.randint(0, 9) * 100)
            if v in names[t]:
                continue
            val = {"int": ival, "f64": fval, "bool": bval}[t](names)
            out.append("%s%s %s = %s" % (ind, rng.choice(["let", "var"]), v, val))
            names = {**names, t: names[t] + [v]}
            if out[-1].lstrip().startswith("var"):
                names = {**names, "vars": names["vars"] + [(t, v)]}
        elif k < 0.4 and names["vars"]:
            t, v = rng.choice(names["vars"])
            out.append("%s%s = %s" % (ind, v, {"int": ival, "f64": fval, "bool": bval}[t](names)))
        elif k < 0.55 and depth < 2:
            out.append("%sif %s {" % (ind, bval(names)))
            body(names, depth + 1, ind + "    ", out, counter)
            if rng.random() < 0.5:
                out.append("%s} else {" % ind)
                body(names, depth + 1, ind + "    ", out, counter)
            out.append("%s}" % ind)
        elif k < 0.7 and depth < 2:
            counter[0] += 1
            c = "k%d" % counter[0]
            out.append("%svar %s = 0" % (ind, c))
            out.append("%swhile %s < %d {" % (ind, c, rng.randint(0, 4)))
            body({**names, "int": names["int"] + [c]}, depth + 1, ind + "    ", out, counter)
            out.append("%s    %s = %s + 1" % (ind, c, c))
            out.append("%s}" % ind)
        else:
            pool = names["int"] + names["f64"] + names["bool"]
            out.append("%sprint(%s)" % (ind, ", ".join(rng.sample(pool, min(3, len(pool)))) if pool else "0"))
    return names


def gen():
    out = ["fn work(p: int) -> int {"]
    names = {"int": ["p"], "f64": [], "bool": [], "vars": []}
    names = body(names, 0, "    ", out, [0])
    out.append("    return %s" % ival(names))
    out.append("}")
    out.append("print(work(%d))" % rng.randint(-2, 3))
    top = {"int": [], "f64": [], "bool": [], "vars": []}
    body(top, 0, "", out, [50])
    return "\n".join(out) + "\n"


bad = compared = 0
for i in range(N):
    t = gen()
    path = os.path.join(S, "opt.nn")
    open(path, "w").write(t)
    if subprocess.run([NUNNC, "check", path], capture_output=True).returncode:
        continue
    a = subprocess.run(["python3", "interpreter/nunn.py", path], capture_output=True, text=True, timeout=120)
    b = subprocess.run([NUNNC, "run", path], capture_output=True, text=True, timeout=120)
    c = subprocess.run([NUNNC, "run", path], capture_output=True, text=True, timeout=120, env={**os.environ, "NUNN_NO_OPT": "1"})
    outs = [("interp", a), ("optimised", b), ("not optimised", c)]
    if NATIVE:
        exe = os.path.join(S, "optx")
        bb = subprocess.run([NUNNC, "build", path, "-o", exe] + BUILD, capture_output=True, text=True, timeout=120)
        outs.append(("native", bb if bb.returncode else subprocess.run(EXEC + [exe], capture_output=True, text=True, timeout=120)))
    compared += 1
    texts = [o.stdout + o.stderr for _, o in outs]
    if len(set(texts)) > 1:
        bad += 1
        if bad <= 3:
            print(t)
            for (name, _), text in zip(outs, texts):
                print("--- " + name + "\n" + text)
print(f"{compared} random constant-and-branch programs compared, {bad} differ")
sys.exit(1 if bad else 0)
