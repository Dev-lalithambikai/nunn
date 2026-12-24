#!/usr/bin/env python3
"""The test runner (devtools/test.nn): what it says about tests that pass, fail, crash and
should crash, to the letter, run by the interpreter and by nunnc; the tools' own tests; and
that the copy it runs is the programmer's program with only the checks wrapped, on every .nn
file in the repository and on random programs.

    python3 tests/check_test_runner.py [--programs 300] [--seed 1]"""
import argparse, pathlib, random, re, subprocess, sys, tempfile
from check_format import Maker

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER = str(ROOT / "devtools" / "test.nn")
INTERPRETER = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = [str(ROOT / "compiler" / "target" / "release" / "nunnc"), "run"]

AREA = """fn square(a) { return a² }
fn bad(a) { return a["x"] }
fn noisy() {
    print("loud")
    return 5
}
"""
TESTS = """import area as a

let xs = [1, 2]
fn test_square() {
    a.square(3) == 9
    a.square(3) == 8
    a.square(2) ==
        a.square(3) - 1
}
fn test_text() { "a" + "b" == "ab" }
fn test_floats() { 0.1 + 0.2 == 0.3 }
fn test_crash() {
    a.noisy() == 5
    let y = 5 kg + 3 m
}
// stops: cannot use '+'
fn test_units() { 5 kg + 3 m }
fn test_module() { a.bad(xs) }
fn same(x, y) { x == y }
fn test_helper() {
    same([1, 2], [1, 3])
    has(xs, 3)
    not has(xs, 1)
    -3 < 4 and true
    ∑(i in 1..3) i² == 14
    a.square(a.noisy()) >= 5 * 5
    if xs[0] == 1 { √16 == 4 } else { false }
    a.noisy()
}
fn test_none() { let z = 1 }
// stops: something
fn test_not() { 5 km/h to m/s < 2 m/s }
"""
SAYS = """tests/area_test.nn
  FAIL  test_square
        line 6: a.square(3) == 8
          left:  9
          right: 8
        line 7: a.square(2) ==
          left:  4
          right: 8
  ok    test_text
  FAIL  test_floats
        line 11: fn test_floats() { 0.1 + 0.2 == 0.3 }
          left:  0.3
          right: 0.3
          (decimals are shown to 10 digits, so these differ after that; try abs(a - b) < 0.000001)
  FAIL  test_crash
        Error on line 14: cannot use '+' on mass and length
            14 | let y = 5 kg + 3 m
          Hint: both sides must measure the same kind of thing
  ok    test_units
  FAIL  test_module
        Error on line 2 of a file it imports: list positions must be whole numbers
  FAIL  test_helper
        line 19: fn same(x, y) { x == y }
          left:  [1, 2]
          right: [1, 3]
        line 22: has(xs, 3)
        line 23: not has(xs, 1)
        it printed:
          loud
          loud
  ok    test_none  (no line in it is a check)
  FAIL  test_not
        this should have stopped with: something

3 passed, 6 failed
"""

def run(command, cwd):
    r = subprocess.run(command, capture_output=True, text=True, cwd=cwd, timeout=600)
    return r.returncode, r.stdout

REWRITE = """import devtools.checks as ch
for f in args() { write(f + ".out", ch.rewrite(read(f), [], {}, 0, "K")) }
"""

def tree(path):
    """The program as nested lists, without line numbers."""
    r = subprocess.run([NUNNC[0], "sexpr", str(path)], capture_output=True, text=True)
    if r.returncode: return None
    stack = [[]]
    for m in re.finditer(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()"]+', r.stdout):
        if m[0] == "(": stack.append([])
        elif m[0] == ")":
            done = stack.pop()
            if len(done) > 1 and isinstance(done[1], str) and done[1].isdigit(): del done[1]
            stack[-1].append(done)
        else: stack[-1].append(m[0])
    return stack[0]

def unwrapped(t, seen):
    """The tree without _nunn_check(LINE, _nunn_side(a) OP _nunn_side(b)) and _nunn_value(LINE, a)."""
    if not isinstance(t, list): return t
    if t[:1] == ["call"] and isinstance(t[1], list) and t[1][0] == "name" and t[1][1].startswith("_nunn_"):
        seen.append(t[1][1])
        return unwrapped(t[2][-1], seen)
    return [unwrapped(x, seen) for x in t]

def statements(t):
    """How many lines of the program are only a value."""
    return (t[:1] == ["expr"]) + sum(statements(x) for x in t if isinstance(x, list)) if isinstance(t, list) else 0

def rewriting(check, programs, seed):
    rnd = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        files = [p for p in ROOT.rglob("*.nn") if not any(x.startswith(".") or x == "target" for x in p.relative_to(ROOT).parts)]
        texts = [p.read_text(encoding="utf-8") for p in files] + [Maker(rnd).body(3) for _ in range(programs * 3)]
        paths = {}
        for n, text in enumerate(texts):
            p = tmp / f"{n}.nn"
            p.write_text(text, encoding="utf-8")
            t = tree(p)
            if t is not None and len(paths) < len(files) + programs: paths[p] = t
        script = ROOT / "devtools" / ".rewrite.nn"
        script.write_text(REWRITE)
        try: subprocess.run(NUNNC + [str(script)] + [str(p) for p in paths], check=True)
        finally: script.unlink()
        wrong, checks = [], 0
        for p, t in paths.items():
            out = pathlib.Path(str(p) + ".out")
            out.rename(p.with_suffix(".new.nn"))
            seen = []
            new = tree(p.with_suffix(".new.nn"))
            got = new and unwrapped(new[HELPERS:], seen)
            tops = [s for s in seen if s != "_nunn_side"]
            checks += len(tops)
            if got != t or len(tops) != statements(t): wrong.append(p.read_text(encoding="utf-8")[:1500])
        check(f"{len(paths)} programs with {checks} checks wrapped", wrong[:2], [])

HELPERS = 6      # the statements checks.nn puts before the program

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    bad = 0
    def check(what, got, want):
        nonlocal bad
        if got == want: print("ok  ", what); return
        bad += 1
        print(f"FAIL {what}\n--- got\n{got}\n--- wanted\n{want}")
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp) / "tests"
        folder.mkdir()
        (folder / "area.nn").write_text(AREA, encoding="utf-8")
        test = folder / "area_test.nn"
        test.write_text(TESTS, encoding="utf-8")
        for name, engine in (("interpreter", INTERPRETER), ("nunnc run", NUNNC)):
            status, out = run(engine + [RUNNER, "tests"], tmp)
            if engine is NUNNC:     # nunnc sees the wrong units before anything runs: those tests come first
                def tests(s):
                    head, _, rest = s.partition("\n")
                    body, _, end = rest.rpartition("\n\n")
                    return [head, end] + sorted(("\n" + body).replace("\n  ok ", "\0  ok ").replace("\n  FAIL", "\0  FAIL").split("\0"))
                check(name, (status, tests(out)), (1, tests(SAYS)))
            else: check(name, (status, out), (1, SAYS))
            check(name + ": the files are as they were", sorted(p.name for p in folder.iterdir()), ["area.nn", "area_test.nn"])
            check(name + ": --only", run(engine + [RUNNER, "tests/area_test.nn", "--only", "text"], tmp),
                  (0, "tests/area_test.nn\n  ok    test_text\n\n1 passed, 0 failed\n"))
        test.write_text("let x = [1][3]\nfn test_a() { 1 == 1 }\nfn test_b() { 1 == 1 }\n")
        _, out = run(INTERPRETER + [RUNNER, "tests"], tmp)
        check("a file that stops by itself", out, "tests/area_test.nn\n  FAIL  the file itself stops, so its tests cannot run\n"
              "        Error on line 1: position 3 is outside the list (it has 1 items)\n            1 | let x = [1][3]\n"
              "          Hint: positions start at 0, so the last one is 0\n\n0 passed, 2 failed\n")
        test.write_text("fn test_a() { 1 == }\n")
        _, out = run(INTERPRETER + [RUNNER, "tests"], tmp)
        check("a file that cannot be read", out, "tests/area_test.nn\n  FAIL  Error on line 1: expected a value but found '}'\n\n0 passed, 1 failed\n")
    rewriting(check, o.programs, o.seed)
    status, out = run(NUNNC + [RUNNER, "devtools"], ROOT)
    print(out); check("the tools' own tests", status, 0)
    print(f"{bad} wrong" if bad else "all right")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
