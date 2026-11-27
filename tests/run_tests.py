#!/usr/bin/env python3
"""Runs every Ganit program in examples/, tests/cases/, aios/*_test.gn and selfhost/*_test.gn and compares the
output with tests/expected/. Run with --update to record new expected output."""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GANIT = ROOT / "interpreter" / "ganit.py"
EXPECTED = ROOT / "tests" / "expected"

def run(prog):
    r = subprocess.run([sys.executable, str(GANIT), str(prog)], capture_output=True, text=True, timeout=60)
    return r.stdout + r.stderr

def main():
    update = "--update" in sys.argv
    progs = (sorted((ROOT / "examples").glob("*.gn")) + sorted((ROOT / "tests" / "cases").glob("*.gn"))
             + sorted((ROOT / "aios").glob("*_test.gn")) + sorted((ROOT / "selfhost").glob("*_test.gn")))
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
