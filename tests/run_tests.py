#!/usr/bin/env python3
"""Runs every Nunn program in examples/, tests/cases/, aios/*_test.nn and selfhost/*_test.nn and compares the
output with tests/expected/. Run with --update to record new expected output."""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
EXPECTED = ROOT / "tests" / "expected"

def run(prog):
    r = subprocess.run([sys.executable, str(NUNN), str(prog)], capture_output=True, text=True, timeout=60)
    return r.stdout + r.stderr

def main():
    update = "--update" in sys.argv
    progs = (sorted((ROOT / "examples").glob("*.nn")) + sorted((ROOT / "tests" / "cases").glob("*.nn"))
             + sorted((ROOT / "aios").glob("*_test.nn")) + sorted((ROOT / "aios" / "ai").glob("*_test.nn")) + sorted((ROOT / "quantum").glob("*_test.nn")) + sorted((ROOT / "selfhost").glob("*_test.nn")))
    failed = 0
    for prog in progs:
        out, exp = run(prog), EXPECTED / (prog.stem + ".out")
        if update:
            exp.write_text(out); print(f"recorded {prog.name}"); continue
        if not exp.exists():
            print(f"MISSING  {prog.name} (run with --update)"); failed += 1
        elif exp.read_text() != out:
            print(f"FAIL     {prog.name}"); failed += 1
        else:
            print(f"ok       {prog.name}")
    if not update:
        print(f"\n{len(progs) - failed}/{len(progs)} passed")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
