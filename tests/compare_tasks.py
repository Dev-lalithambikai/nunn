#!/usr/bin/env python3
"""Random task programs: memory_used() and budget errors must match exactly in the
interpreter, the IR machine (nunnc run) and native code.

    python3 tests/compare_tasks.py [seed] [count]
"""
import os, pathlib, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
S = tempfile.mkdtemp()
args = [a for a in sys.argv[1:] if not a.startswith('--')]
rng = random.Random(int(args[0]) if args else 1)
stmts = [
    'var a{n} = [1, 2, 3]', 'let b{n} = 1..{k}', 'var m{n} = {{"x": 1, "y": [1, 2]}}',
    'let c{n} = g', 'let d{n} = gm', 'let t{n} = "abc" + "d{n}"', 'push(vs, {k})',
    'vs[0] = {k}', 'mm["k{n}"] = {k}', 'mm["x"] = {k}', 'let r{n} = P(x: {k})',
    'let q{n} = Q(x: {k}, ys: [1, 2])', 'let e{n} = len(g)', 'print(len(vs), g)',
    'let s{n} = ∑(i in 1..{k}) i', 'for i in 1..{k} {{ push(vs, i) }}', 'let f{n} = helper(g)',
    'let h{n} = keys(gm)', 'let w{n} = split("a b c", " ")', 'let l{n} = vs + [1]',
    'let z{n} = text({k}) + "x"', 'var cp{n} = vs', 'let k{n} = [g, g]', 'let u{n} = {{"a": g}}',
    'let p{n} = 5 km + {k} m', 'let x{n} = sizeof(g)',
]
def prog():
    body = []
    for n in range(rng.randint(3, 10)):
        body.append(rng.choice(stmts).format(n=n, k=rng.randint(0, 40)))
        if rng.random() < 0.5:
            body.append("print(memory_used())")
    budget = rng.choice(["", "    memory <= %d B\n" % rng.randint(100, 3000)])
    head = ('record P { x: int, y: int = 2 }\nrecord Q { x: int, ys: list }\n'
            'let g = [1, 2, 3, 4]\nlet gm = {"a": [1], "b": "xy"}\n'
            'fn helper(xs: list) -> list {\n    var c = xs\n    push(c, 9)\n    return c\n}\n')
    inner = rng.random() < 0.3
    t = head + "task work(n: int) -> int\n" + budget + "    power max\n{\n    var vs = [0]\n    var mm = {\"x\": 0}\n"
    t += "".join("    " + b + "\n" for b in body)
    if inner:
        t += "    print(sub(3))\n"
    t += "    print(memory_used(), power_mode())\n    return 1\n}\n"
    if inner:
        t = t.replace("task work", "task sub(k: int) -> int\n    memory <= 500 B\n{\n    let a = 1..k\n    print(memory_used())\n    return k\n}\ntask work")
    t += "print(work(1))\nprint(memory_used())\n"
    return t
bad = 0
for i in range(int(args[1]) if len(args) > 1 else 200):
    t = prog()
    path = os.path.join(S, "f.nn")
    open(path, "w").write(t)
    a = subprocess.run(["python3", "interpreter/nunn.py", path], capture_output=True, text=True, timeout=300)
    b = subprocess.run(["compiler/target/release/nunnc", "run", path], capture_output=True, text=True, timeout=300)
    subprocess.run(["compiler/target/release/nunnc", "build", path, "-o", os.path.join(S, "fx")] + BUILD, capture_output=True)
    c = subprocess.run(EXEC + [os.path.join(S, "fx")], capture_output=True, text=True, timeout=300)
    if not (a.stdout + a.stderr == b.stdout + b.stderr == c.stdout + c.stderr):
        bad += 1
        if bad <= 3:
            print(t); print("--- interp\n" + a.stdout + a.stderr + "--- ir\n" + b.stdout + b.stderr + "--- native\n" + c.stdout + c.stderr)
print(f"{bad} of the random task programs differ")
sys.exit(1 if bad else 0)
