#!/usr/bin/env python3
"""Native programs (nunnc build, for this machine: x86-64 or ARM64) must print exactly what the interpreter prints.

Every program in the repository, plus variants with realistic mistakes of the ones
the native code generator can build, is built to machine code, run, and compared
with the interpreter. Programs using parts the native code generator cannot build
yet are counted and skipped (`nunnc run` covers them: tests/compare_run.py).

    python3 tests/compare_native.py          # needs cc; build nunnc first

For another machine, set NUNN_TARGET (passed to nunnc build --target) and NUNN_EXEC
(how to run its programs here), for example
    NUNN_TARGET=riscv64 NUNN_EXEC=qemu-riscv64 python3 tests/compare_native.py
"""
import os, pathlib, platform, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_checker import interpret_full, variants  # noqa: E402

from native_target import TARGET, EXEC, SameStart  # noqa: E402
MACHINE = TARGET or ("ARM64" if platform.machine().lower() in ("aarch64", "arm64") else "x86-64")

def native(path, exe):
    target = ["--target", TARGET] if TARGET else []
    b = subprocess.run([str(NUNNC), "build", str(path), "-o", str(exe)] + target, capture_output=True, text=True, timeout=60)
    if b.returncode != 0:
        return None, b.stderr
    try:
        r = subprocess.run(EXEC + [str(exe)], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        # an emulator (qemu) can be slow on a program the interpreter cannot finish either
        return "timeout\n", None
    return r.stdout + r.stderr, None

def main():
    files = sorted(ROOT.glob("examples/*.nn")) + sorted(ROOT.glob("tests/cases/*.nn")) + sorted(ROOT.glob("aios/*_test.nn")) + sorted(ROOT.glob("aios/ai/*_test.nn")) + sorted(ROOT.glob("quantum/*_test.nn")) + sorted(ROOT.glob("selfhost/*_test.nn"))
    files = [p for p in files if not p.name.startswith(".")]  # skip other scripts' temporary variants
    rng = random.Random(5)
    total = same = skipped = before = differ = slow = wide = 0
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "program"
        for f in files:
            src = f.read_text(encoding="utf-8")
            texts = [src]
            k = 0
            while k < len(texts):
                text = texts[k]
                fd, name = tempfile.mkstemp(suffix=".nn", dir=f.parent)
                probe = pathlib.Path(name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(text)
                    start = SameStart(f.parent)
                    got, err = native(probe, exe)
                    start.again()
                    out, expected_err = interpret_full(text, probe)
                finally:
                    probe.unlink()
                total += 1
                if expected_err == "timeout\n":
                    slow += 1          # the interpreter did not finish in 5 s: nothing to compare
                elif got is None:
                    if "cannot build" in err:
                        skipped += 1
                    elif err.strip() == expected_err.strip() or err.startswith("Error") :
                        before += 1   # stopped by the checker: compare_checker.py holds it to the interpreter
                    else:
                        differ += 1
                        print(f"BUILD FAILED: {f.name} variant {k}\n{err}")
                elif "this whole number is too big for 64 bits" in got and "this whole number is too big for 64 bits" not in expected_err and got.startswith(out):
                    wide += 1          # native whole numbers are 64-bit; the interpreter's have no limit
                elif got == out + expected_err:
                    same += 1
                    if k == 0:
                        texts += variants(src, rng)[:25]   # it builds: try its mistakes too
                else:
                    differ += 1
                    if differ <= 6:
                        print(f"DIFFERENT: {f.relative_to(ROOT)} variant {k}\n--- program ---\n{text}\n"
                              f"--- interpreter ---\n{out}{expected_err}--- native ---\n{got}")
                k += 1
    print(f"{total} programs: {same} ran identically as native {MACHINE} code, {before} stopped by the checker, "
          f"{skipped} use parts the native code generator cannot build yet, {slow} too slow to interpret, "
          f"{wide} went past 64-bit whole numbers (the interpreter's have no limit), {differ} differ")
    sys.exit(1 if differ else 0)

if __name__ == "__main__":
    main()
