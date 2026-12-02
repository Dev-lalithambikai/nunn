#!/usr/bin/env python3
"""Attack lab: deeply nested code. Every way of nesting code (brackets, blocks, chains of
operators, calls and fields, prefix operators, else-if chains, nested types) is tried at
exactly the limit (parser MAX_NEST = 256 levels, which must work) and one level past it
(which must be the mistake "this is nested too deeply"), in the interpreter, `nunnc parse`,
`nunnc check` and `nunnc run`, which must agree exactly and never crash. The parser written
in Nunn (selfhost/parser.nn) must give the same mistake; as a Nunn program it can only go
900 calls deep itself, so it is tried on chains (which it reads in a loop) at the limit and
on brackets at shallower depths.

    python3 tests/attack/nesting.py
"""
import pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LIMIT = 256

def shapes(n):
    """Programs whose deepest point is n levels (counted as the parsers count)."""
    return {
        "brackets": f"let x = {'(' * (n - 1)}1{')' * (n - 1)}\nprint(x)\n",
        "lists": f"let x = {'[' * (n - 1)}1{']' * (n - 1)}\nprint(len(x))\n",
        "sum chain": f"let x = 1{' + 1' * (n - 1)}\nprint(x)\n",
        "product chain": f"let x = 1{' * 1' * (n - 1)}\nprint(x)\n",
        "and chain": f"let x = true{' and true' * (n - 1)}\nprint(x)\n",
        "comparison chain": f"let x = 1{' == 1' * (n - 1)}\nprint(x)\n",
        "minus signs": f"let x = {'- ' * (n - 1)}1\nprint(x)\n",
        "not chain": f"let x = {'not ' * (n - 1)}true\nprint(x)\n",
        "powers": f"let x = 1{' ^ 1' * (n - 1)}\nprint(x)\n",
        "field chain": f"record R {{ r: int }}\nlet x = R(1){'.r' * (n - 1)}\n",
        "index chain": f"let x = [1]{'[0]' * (n - 1)}\n",
        "blocks": f"{'if true { ' * (n - 3)}print(1){' }' * (n - 3)}\n",
        "else-if chain": "let v = 0\nif v == 0 { print(0) }" + "".join(f" else if v == {k} {{ print({k}) }}" for k in range(1, n - 3)) + "\n",
        "nested list types": f"let x: {'list<' * (n - 1)}int{'>' * (n - 1)} = []\nprint(x)\n",
    }

def run(cmd, path):
    try:
        r = subprocess.run(cmd + [str(path)], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    out = r.stdout + r.stderr
    if "Traceback" in out or "panicked" in out or r.returncode < 0 or r.returncode == 101:
        return "CRASH: " + out[-300:]
    return out

def main():
    if not NUNNC.exists():
        sys.exit("build the compiler first: cd compiler && cargo build --release")
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        cases = []
        for n in (LIMIT - 1, LIMIT + 3):
            for name, src in shapes(n).items():
                cases.append((f"{name} at {n}", src, n > LIMIT))
        selfhost = []
        for k, (name, src, over) in enumerate(cases):
            p = tmp / f"n{k}.nn"
            p.write_text(src, encoding="utf-8")
            py = run([sys.executable, str(NUNN)], p)
            rs = run([str(NUNNC), "run"], p)
            parse = run([str(NUNNC), "parse"], p)
            check = run([str(NUNNC), "check"], p)
            too_deep = "nested too deeply" in py
            problems = []
            if "CRASH" in py + rs + parse + check or "TIMEOUT" in py + rs + parse + check:
                problems.append("crash or hang")
            if too_deep != over:
                problems.append("limit in the wrong place")
            if py != rs:
                problems.append("interpreter and nunnc run differ")
            if over and (parse != py or check != py):
                problems.append("nunnc parse/check give a different mistake")
            if problems:
                bad += 1
                print(f"FAIL {name}: {', '.join(problems)}\n  nunn.py: {py[:200]!r}\n  nunnc run: {rs[:200]!r}"
                      f"\n  parse: {parse[:200]!r}\n  check: {check[:200]!r}")
            if not name.startswith(("brackets", "lists", "blocks", "else-if")):
                selfhost.append((name, p))
        # the parser written in Nunn: chains at the limit, brackets and blocks shallower
        for n in (20, 40):
            for name in ("brackets", "blocks", "lists", "minus signs"):
                p = tmp / f"s{name.replace(' ', '_')}{n}.nn"
                p.write_text(shapes(n)[name], encoding="utf-8")
                selfhost.append((f"{name} at {n}", p))
        listing = tmp / "files.txt"
        listing.write_text("\n".join(str(p) for _, p in selfhost) + "\n", encoding="utf-8")
        driver = ROOT / "selfhost" / ".nesting_driver.nn"
        driver.write_text("import parser as ps\n"
                          f"for path in lines(read(\"{listing}\")) {{\n"
                          "    if path != \"\" { print(\"#FILE \" + path)\n print(ps.show_program(read(path))) }\n}\n",
                          encoding="utf-8")
        try:
            r = subprocess.run([str(NUNNC), "run", str(driver)], capture_output=True, text=True, timeout=600)
        finally:
            driver.unlink()
        got = {}
        for part in r.stdout.split("#FILE ")[1:]:
            path, _, body = part.partition("\n")
            got[path] = body.rstrip("\n")
        for name, p in selfhost:
            want = subprocess.run([str(NUNNC), "sexpr", str(p)], capture_output=True, text=True)
            want = want.stderr.splitlines()[0] if want.returncode else want.stdout.rstrip("\n")
            mine = got.get(str(p), "(no output: " + r.stderr[-200:] + ")")
            if mine.splitlines()[:1] != want.splitlines()[:1] or ("Error" not in want and mine != want):
                bad += 1
                print(f"FAIL selfhost parser, {name}:\n  nunnc sexpr: {want[:200]!r}\n  parser.nn: {mine[:200]!r}")
    print(f"{len(cases)} nested programs and {len(selfhost)} through the Nunn parser: {bad} failures")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
