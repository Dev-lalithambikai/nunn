#!/usr/bin/env python3
"""Runs every Nunn program in examples/, tests/cases/, aios/*_test.nn, aios/ai/, aios/lotus/,
quantum/ and selfhost/*_test.nn and compares the output with tests/expected/. Run with --update
to record new expected output."""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
EXPECTED = ROOT / "tests" / "expected"

NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
# Public-key cryptography takes minutes in the interpreter: these run compiled (`nunnc
# run`, the same output) when nunnc is built; --interpret-all runs them interpreted too.
COMPILED = {"mlkem_test", "x25519_test", "mldsa_test", "signing_test", "duress_test", "recipe_test",
            "agent_test"}   # agent_test: its sealed memory (AES-GCM) is slow interpreted

def run(prog):
    if prog.stem in COMPILED and NUNNC.exists() and "--interpret-all" not in sys.argv:
        cmd = [str(NUNNC), "run", str(prog)]
    else:
        cmd = [sys.executable, str(NUNN), str(prog)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return r.stdout + r.stderr

def main():
    update = "--update" in sys.argv
    progs = (sorted((ROOT / "examples").glob("*.nn")) + sorted((ROOT / "tests" / "cases").glob("*.nn"))
             + sorted((ROOT / "aios").glob("*_test.nn")) + sorted((ROOT / "aios" / "ai").glob("*_test.nn")) + sorted((ROOT / "quantum").glob("*_test.nn")) + sorted((ROOT / "selfhost").glob("*_test.nn"))
             + sorted((ROOT / "aios" / "lotus").glob("*_test.nn")))
    # hidden files are other checks' scratch copies (compare_selfhost_ir.py's .irv*), not tests
    progs = [p for p in progs if not p.name.startswith(".")]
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
