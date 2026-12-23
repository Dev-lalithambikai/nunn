#!/usr/bin/env python3
"""The debugger and --trace (interpreter/debug.py, docs/README.md decision 171): what they
show for a small program with a function, a module, a task and a mistake; and with --trace a
program still prints what it prints without it.

    python3 tests/check_debug.py
"""
import pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]

PROGRAM = """import steps
let names = ["ravi", "meena"]
var total = 0

fn add_one(n: int) -> int {
    let m = n + 1
    return m
}
for name in names {
    total = add_one(total)
}
print(total, steps.twice(total))
task quick(x: int) -> int
    latency < 100 ms
{
    return x * 3
}
print(quick(2))
print(names[5])
"""
STEPS = "fn twice(x) {\n    let y = x * 2\n    return y\n}\n"
MISTAKE = """Error on line 19: position 5 is outside the list (it has 2 items)
    19 | print(names[5])
  Hint: positions start at 0, so the last one is 1
"""
TRACE = """1 | import steps
steps.nn 1 | fn twice(x) {
2 | let names = ["ravi", "meena"]
        names = ["ravi", "meena"]
3 | var total = 0
        total = 0
5 | fn add_one(n: int) -> int {
9 | for name in names {
        name = "ravi"
10 | total = add_one(total)
        n = 0
  6 | let m = n + 1
        m = 1
  7 | return m
        name = "meena"
        total = 1
10 | total = add_one(total)
        n = 1
  6 | let m = n + 1
        m = 2
  7 | return m
        total = 2
12 | print(total, steps.twice(total))
        x = 2
  steps.nn 2 | let y = x * 2
        y = 4
  steps.nn 3 | return y
2 4
13 | task quick(x: int) -> int
18 | print(quick(2))
        x = 2
  16 | return x * 3
6
19 | print(names[5])
"""
# (what is typed, what is shown for it)
SESSION = [
    ("b 11", """  nothing starts on line 11: stopping at the next line that runs
  stops at 12 | print(total, steps.twice(total))
"""),
    ("b 6", "  stops at 6 | let m = n + 1\n"),
    ("b 99", "  there is no line 99\n"),
    ("b none.nn 2", "  no file none.nn has been read yet\n"),
    ("c", """        n = 0
        names = ["ravi", "meena"]
        total = 0
-> 6 | let m = n + 1
"""),
    ("w", "  add_one(), called on line 10\n  6 | let m = n + 1\n"),
    ("", "        m = 1\n-> 7 | return m\n"),
    ("m + n", "  1\n"),
    ("d 6", ""),
    ("d", "  Error on line 1: 'd' has not been declared\n    1 | d\n  Hint: declare it first: let d = ...\n"),
    ("o", "        name = \"meena\"\n        total = 1\n-> 10 | total = add_one(total)\n"),
    ("p total = 40", ""),
    ("nope", "  Error on line 1: 'nope' has not been declared\n    1 | nope\n  Hint: declare it first: let nope = ...\n"),
    ("n", "        total = 41\n-> 12 | print(total, steps.twice(total))\n"),
    ("b steps.nn 3", "  stops at steps.nn 3 | return y\n"),
    ("b", "  12 | print(total, steps.twice(total))\n  steps.nn 3 | return y\n"),
    ("v", "  names = [\"ravi\", \"meena\"]\n  total = 41\n"),
    ("c", "        x = 41\n        y = 82\n-> steps.nn 3 | return y\n"),
    ("l", "   1 | fn twice(x) {\n   2 |     let y = x * 2\n-> 3 |     return y\n   4 | }\n"),
    ("o", "41 82\n-> 13 | task quick(x: int) -> int\n"),
    ("n", "-> 18 | print(quick(2))\n"),
    ("s", "        x = 2\n-> 16 | return x * 3\n"),
    ("sleep(150 ms)", ""),
    ("c", """6
a mistake stops the program here: position 5 is outside the list (it has 2 items)
-> 19 | print(names[5])
"""),
    ("len(names)", "  2\n"),
    ("c", ""),
]


def main():
    bad = 0

    def same(what, got, want):
        nonlocal bad
        if got != want:
            bad += 1
            print(f"DIFFERS: {what}:\n{got}--- not:\n{want}")

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "prog.nn"
        p.write_text(PROGRAM, encoding="utf-8")
        (p.parent / "steps.nn").write_text(STEPS, encoding="utf-8")
        run = lambda *a, typed="": subprocess.run(NUNN + [*a], input=typed, capture_output=True, text=True, timeout=60)
        r = run("--trace", str(p))
        same("--trace", r.stdout, TRACE)
        same("--trace's mistake", r.stderr, MISTAKE)
        r = run("--debug", str(p), typed="".join(t + "\n" for t, _ in SESSION))
        parts = r.stdout.split("debug> ")
        same("the first line", parts[0],
             "Nunn debugger: Enter runs a line, v shows the variables, h lists the rest\n-> 1 | import steps\n")
        for (typed, want), got in zip(SESSION, parts[1:]):
            same(f"debug> {typed}", got, want)
        same("the number of prompts", str(len(parts) - 1), str(len(SESSION)))
        same("--debug's mistake", r.stderr, MISTAKE)
        same("the exit status", str(r.returncode), "1")
        # no more input: the program runs to its end; q: it stops
        r = run("--debug", str(p))
        same("end of input", r.stdout.split("debug> ")[1], "\n2 4\n6\n")
        r = run("--debug", str(p), typed="q\n")
        same("q", r.stdout.split("debug> ")[1] + str(r.returncode), "0")
        # a program prints the same with --trace, among the trace's own lines
        for prog in ("hello.nn", "records.nn"):
            plain = run(str(ROOT / "examples" / prog)).stdout.splitlines()
            traced = iter(run("--trace", str(ROOT / "examples" / prog)).stdout.splitlines())
            same(f"{prog} with --trace", str([ln for ln in plain if ln not in traced]), "[]")
    print(f"debugger: {bad} wrong")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
