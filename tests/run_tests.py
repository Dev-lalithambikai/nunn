#!/usr/bin/env python3
"""Runs every Nunn program in examples/, tests/cases/, aios/*_test.nn, aios/ai/, aios/lotus/,
quantum/ and selfhost/*_test.nn and compares the output with tests/expected/. Run with --update
to record new expected output. With --nunnc every program runs compiled (`nunnc run`, no
interpreter): what .github/workflows/platforms.yml does on Windows and macOS."""
import difflib, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
EXPECTED = ROOT / "tests" / "expected"

NUNNC = ROOT / "compiler" / "target" / "release" / ("nunnc.exe" if sys.platform == "win32" else "nunnc")
# Public-key cryptography takes minutes in the interpreter: these run compiled (`nunnc
# run`, the same output) when nunnc is built; --interpret-all runs them interpreted too.
COMPILED = {"mlkem_test", "x25519_test", "mldsa_test", "signing_test", "duress_test", "recipe_test",
            "agent_test"}   # agent_test: its sealed memory (AES-GCM) is slow interpreted
# what cannot pass on a system yet, and why (docs/install.md tells the user); nothing is
# ever left out on Linux
SKIP = {}.get(sys.platform, {})

def run(prog):
    if "--nunnc" in sys.argv or prog.stem in COMPILED and NUNNC.exists() and "--interpret-all" not in sys.argv:
        cmd = [str(NUNNC), "run", str(prog)]
    else:
        cmd = [sys.executable, str(NUNN), str(prog)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=600)
    exp = EXPECTED / (prog.stem + ".out")
    if "--nunnc" in sys.argv and not r.stdout and r.stderr and exp.exists():
        # the checker found the mistake before the program printed anything: the same mistake
        if exp.read_text(encoding="utf-8").endswith(r.stderr):
            return exp.read_text(encoding="utf-8")
    return r.stdout + r.stderr

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    update = "--update" in sys.argv
    progs = (sorted((ROOT / "examples").glob("*.nn")) + sorted((ROOT / "tests" / "cases").glob("*.nn"))
             + sorted((ROOT / "aios").glob("*_test.nn")) + sorted((ROOT / "aios" / "ai").glob("*_test.nn")) + sorted((ROOT / "quantum").glob("*_test.nn")) + sorted((ROOT / "selfhost").glob("*_test.nn"))
             + sorted((ROOT / "aios" / "lotus").glob("*_test.nn")))
    # hidden files are other checks' scratch copies (compare_selfhost_ir.py's .irv*), not tests
    progs = [p for p in progs if not p.name.startswith(".")]
    for p in progs:
        if p.stem in SKIP:
            print(f"SKIPPED  {p.name}: {SKIP[p.stem]}")
    progs = [p for p in progs if p.stem not in SKIP]
    failed = 0
    for prog in progs:
        out, exp = run(prog), EXPECTED / (prog.stem + ".out")
        if update:
            exp.write_text(out, encoding="utf-8"); print(f"recorded {prog.name}"); continue
        if not exp.exists():
            print(f"MISSING  {prog.name} (run with --update)"); failed += 1
        elif exp.read_text(encoding="utf-8") != out:
            print(f"FAIL     {prog.name}"); failed += 1
            if "--nunnc" in sys.argv:
                sys.stdout.writelines(list(difflib.unified_diff(
                    exp.read_text(encoding="utf-8").splitlines(True), out.splitlines(True), "expected", "got", n=0))[:12])
        else:
            print(f"ok       {prog.name}")
    if not update:
        print(f"\n{len(progs) - failed}/{len(progs)} passed")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
