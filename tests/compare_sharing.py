#!/usr/bin/env python3
"""Random programs that hand lists, maps and records around: given to functions, given back
whole or in part, kept by functions inside functions, put into each other, and changed at
every moment in between, also by the function they were just given to. A value never changes
through another name (grammar.md, rule 6), so the interpreter, which lends values to
functions (decision 237), and compiled code, which copies when something is written, must
print the same after every step.

    python3 tests/compare_sharing.py [--programs 2000] [--seed 0]
"""
import argparse, pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_checker import interpret_full  # noqa: E402

VARS = ["a", "b", "c"]                # each {"k": [numbers], "l": [[numbers], ...]}, or a record with those fields


def program(seed):
    r = random.Random(seed)
    rec = r.random() < 0.4
    key = (lambda v, k: f"{v}.{k}") if rec else (lambda v, k: f'{v}["{k}"]')
    make = (lambda k, l: f"R({k}, {l})") if rec else (lambda k, l: f'{{"k": {k}, "l": {l}}}')
    fns = []

    def value(names):                   # something of the shape of the variables
        v = r.choice(names)
        pick = r.randrange(6)
        if pick < 2 or not fns and pick < 5: return v
        if pick == 5: return make(key(v, "k"), key(r.choice(names), "l"))
        f, two = r.choice(fns)
        return f"{f}({value(names)}, {r.choice(names)})" if two else f"{f}({value(names)})"

    def row(names):                     # a list of numbers inside one
        v = r.choice(names)
        return key(v, "k") if r.random() < 0.5 else key(v, "l") + "[0]"

    def change(places, names, loop=False):   # one statement that changes something (in a loop: not what makes lists double)
        v, n = r.choice(places), r.randrange(100)
        return r.choice([
            f"push({key(v, 'k')}, {n})", f"{key(v, 'k')}[0] = {n}", f"push({key(v, 'l')}[0], {n})",
            f"{key(v, 'l')}[0] = {row(names)}" if loop else f"push({key(v, 'l')}, {row(names)})", f"{key(v, 'l')}[0] = {row(names)}", f"{key(v, 'k')} = {row(names)}",
            f"{key(v, 'k')}[0] = {n}" if loop else f"{v} = {value(names)}", f"{key(v, 'l')}[0][0] = {n}"])

    out = ["record R { k: list, l: list }"] if rec else []
    for i, v in enumerate(VARS): out.append(f"var {v} = {make(f'[{i}]', f'[[{i}, 1]]')}")
    out.append("var kept = []")
    out.append("fn keep(x) { fn get() { return x }  return get }")
    out.append(f"var held = keep({r.choice(VARS)})")
    for i in range(r.randint(2, 6)):
        two = r.random() < 0.4
        names, body = ["x", "y"] if two else ["x"], []
        own = r.random() < 0.6
        if own: body.append(f"var o = {value(names)}")
        for _ in range(r.randint(0, 3)):
            pick = r.randrange(5)
            if pick == 0: body.append(change(VARS, names + VARS))                    # the program's own variables
            elif pick == 1: body.append(f"push(kept, {row(names)})")
            elif pick == 2: body.append(f"for w in {key(r.choice(names), 'l')} {{ {change(VARS, names, True)}  print(w) }}")
            elif own: body.append(change(["o"], names + ["o"]))
        if own and r.random() < 0.3:
            body.append(f"fn inner() {{ {change(['o'], names)}  return {r.choice(names + ['o'])} }}  "
                        f"let was = inner()  {change(['o'], names)}  print(was)")
        body.append(f"return {value(names + (['o'] if own else []) + (VARS if r.random() < 0.3 else []))}")
        out.append(f"fn f{i}({', '.join(names)}) {{ " + "\n    ".join(body) + " }")
        fns.append((f"f{i}", two))
    for _ in range(r.randint(4, 10)):
        pick = r.randrange(5)
        if pick == 0: out.append(f"for q in {key(value(VARS), 'l')} {{ {change(VARS, VARS, True)}  print(q) }}")
        elif pick == 1: out.append(f"print({value(VARS)}, {value(VARS)})")
        else: out.append(change(VARS, VARS))
        if r.random() < 0.2: out.append(f"held = keep({value(VARS)})")
        out.append("print(a, b, c, kept, held())")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    bad = failed = 0
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "p.nn"
        for seed in range(o.seed, o.seed + o.programs):
            src = program(seed)
            path.write_text(src, encoding="utf-8")
            want = interpret_full(src, path)
            r = subprocess.run([str(NUNNC), "run", str(path)], capture_output=True, text=True)
            got = r.stdout + r.stderr
            failed += r.returncode != 0
            if "".join(want).strip() != got.strip():
                bad += 1
                if bad <= 3: print(f"DIFFERENT: seed {seed}\n{src}--- interpreter ---\n{''.join(want)[-700:]}\n--- nunnc run ---\n{got[-700:]}")
    print(f"{o.programs} programs that share values: {bad} differ ({failed} ended with a mistake)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
