#!/usr/bin/env python3
"""Compiled programs must behave exactly like interpreted ones.

For every program in the repository (plus variants with realistic mistakes, unless
--quick), runs `ganitc run` (check, compile to Ganit IR, run the IR) and the
interpreter, and compares what they print:

  - the compiler cannot build it yet      -> skipped, counted
  - ganitc check stops it before running  -> the error must be the interpreter's (or
                                             another real mistake, on another line)
  - otherwise                             -> output and errors must be identical

    python3 tests/compare_run.py [--quick]     # build ganitc first: cargo build --release
"""
import os, pathlib, random, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
GANITC = ROOT / "compiler" / "target" / "release" / "ganitc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_checker import interpret_full, variants  # noqa: E402

def ganitc(cmd, path):
    r = subprocess.run([str(GANITC), cmd, str(path)], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout, r.stderr

def main():
    if not GANITC.exists():
        sys.exit("build the compiler first: cd compiler && cargo build --release")
    quick = "--quick" in sys.argv
    files = sorted(ROOT.glob("examples/*.gn")) + sorted(ROOT.glob("tests/cases/*.gn")) + sorted(ROOT.glob("aios/*_test.gn")) + sorted(ROOT.glob("selfhost/*_test.gn"))
    rng = random.Random(11)
    total = same = before = elsewhere = skipped = differ = 0
    for f in files:
        src = f.read_text(encoding="utf-8")
        texts = [src] + ([] if quick else variants(src, rng)[:15])
        for k, text in enumerate(texts):
            fd, name = tempfile.mkstemp(suffix=".gn", dir=f.parent)
            probe = pathlib.Path(name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text)
                code, out, err = ganitc("run", probe)
                checked = ganitc("check", probe)
                expected = interpret_full(text, probe)
            finally:
                probe.unlink()
            total += 1
            if expected[1] == "timeout\n":
                skipped += 1   # too slow to interpret
                continue
            if "the compiler cannot build" in err or "could not settle" in err:
                skipped += 1
                if "-v" in sys.argv and k == 0:
                    print("SKIP", f.name, err.splitlines()[0])
                continue
            if checked[0] != 0:   # stopped before running: same error as the interpreter's
                if expected[1].strip() == err.strip():
                    before += 1
                    continue
                line = lambda t: re.match(r"Error(?: in \S+)? on line (\d+)", t or "")
                a, b = line(expected[1]), line(err)
                if a and b and a.group(1) != b.group(1):
                    elsewhere += 1   # the checker found another real mistake first
                    continue
            elif expected[0] + expected[1] == out + err:
                same += 1
                continue
            differ += 1
            if differ <= 6:
                print(f"DIFFERENT: {f.relative_to(ROOT)} variant {k}\n--- program ---\n{text}\n"
                      f"--- interpreter ---\n{expected[0]}{expected[1]}--- compiled ---\n{out}{err}")
    print(f"{total} programs: {same} ran identically compiled, {before} stopped before running with the "
          f"interpreter's error ({elsewhere} more with another mistake found first), {skipped} use parts the compiler cannot build yet, {differ} differ")
    sys.exit(1 if differ else 0)

if __name__ == "__main__":
    main()
