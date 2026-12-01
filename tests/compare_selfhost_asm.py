#!/usr/bin/env python3
"""The x86-64 code generator written in Nunn (selfhost/x86.nn, with selfhost/lower.nn)
must give exactly the assembly of the Rust compiler (`NUNN_NO_OPT=1 nunnc asm --target
x86-64`, compiler/src/x86.rs with the optimiser off), line for line, for every program in
the repository that the checker accepts and for changed versions of them, and the same
mistake where the Rust compiler stops.

    python3 tests/compare_selfhost_asm.py [--native] [--interpreter] [--opt] [--target arm64|riscv64|i686|armv7]

With --opt the optimiser is on in both: selfhost/opt.nn against `nunnc asm` without
NUNN_NO_OPT (compiler/src/opt.rs and ssa.rs).

Without an option the code generator runs compiled (`nunnc run`); --native builds it to
machine code first (fastest); --interpreter runs it in interpreter/nunn.py (slow).
SHOW=n sets how many differences are printed (3).
"""
import difflib, os, pathlib, random, signal, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402
from compare_checker import variants as mistake_variants  # noqa: E402

# changed versions of each program that the checker still accepts (a number replaced by
# text, a declared type changed, ...): other types, restarts, values kept as val
PER_PROGRAM = int(os.environ.get("PER_PROGRAM", "20"))

ROOT = pathlib.Path(__file__).resolve().parent.parent
# --opt: with the optimiser on, written in Nunn (selfhost/opt.nn) and in Rust (opt.rs, ssa.rs)
OPT = "--opt" in sys.argv
# --target arm64 / riscv64: selfhost/arm64.nn or riscv64.nn against `nunnc asm --target ...`
TARGET = sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "x86-64"
GEN = {"x86-64": "x86", "arm64": "arm64", "riscv64": "riscv64", "i686": "i386", "armv7": "armv7"}[TARGET]
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")


def rust_ir(path):
    env = dict(os.environ) if OPT else dict(os.environ, NUNN_NO_OPT="1")
    r = subprocess.run([NUNNC, "asm", str(path), "--target", TARGET], capture_output=True, text=True, env=env)
    if r.returncode:
        lines = r.stderr.splitlines()
        return "\n".join([lines[0]] + [x for x in lines[1:] if x.startswith("  Hint: ")])
    return r.stdout.rstrip("\n")


def checked(path):
    return subprocess.run([NUNNC, "check", str(path)], capture_output=True, text=True).returncode == 0


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    files = sorted(p for d in ("examples", "tests/cases", "aios", "aios/ai", "quantum", "selfhost") for p in (ROOT / d).glob("*.nn")
                   if not p.name.startswith(".") and not p.name.startswith("tmp"))
    tmp = pathlib.Path(tempfile.mkdtemp())
    driver = ROOT / "selfhost" / f".asm_driver_{os.getpid()}.nn"
    written = []
    try:
        # variants sit next to their program, so its imports still work
        for f in list(files):
            src = f.read_text(encoding="utf-8")
            for k, v in enumerate(mistake_variants(src, random.Random(str(f.name)))[:PER_PROGRAM]):
                p = f.parent / f".irv{os.getpid()}_{f.stem}_{k}.nn"
                p.write_text(v, encoding="utf-8")
                written.append(p)
                files.append(p)
        files = [f for f in files if checked(f)]
        listing = tmp / "files.txt"
        listing.write_text("\n".join(str(p) for p in files) + "\n", encoding="utf-8")
        driver.write_text(
            f"import {GEN} as xg\n"
            f"for path in lines(read(\"{listing}\")) {{\n"
            "    if path != \"\" {\n"
            "        print(\"#FILE \" + path)\n"
            "        print(xg.asm_path" + ("_opt" if OPT else "") + "(path))\n"
            "    }\n"
            "}\n", encoding="utf-8")
        if "--interpreter" in sys.argv:
            r = subprocess.run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(driver)],
                               capture_output=True, text=True)
        elif "--native" in sys.argv:
            exe = tmp / "x86"
            b = subprocess.run([NUNNC, "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode:
                print(b.stderr)
                sys.exit(1)
            r = subprocess.run(EXEC + [str(exe)], capture_output=True, text=True)
        else:
            r = subprocess.run([NUNNC, "run", str(driver)], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:], r.stderr)
            sys.exit(1)
        chunks = ("\n" + r.stdout).split("\n#FILE ")[1:]
        agree = refused = 0
        bad = []
        for p, chunk in zip(files, chunks):
            head, _, mine = chunk.partition("\n")
            assert head == str(p), (head, p)
            mine = mine.rstrip("\n")
            want = rust_ir(p)
            if mine == want:
                agree += 1
                if want.startswith("Error"):
                    refused += 1
            else:
                bad.append((p.relative_to(ROOT), mine, want))
                if os.environ.get("KEEP"):
                    (tmp / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        for name, mine, want in bad[:int(os.environ.get("SHOW", "3"))]:
            diff = list(difflib.unified_diff(want.splitlines(), mine.splitlines(), "nunnc asm", "x86.nn", lineterm="", n=2))
            print(f"DIFFERS: {name}\n" + "\n".join(diff[:40]))
        print(f"{len(files)} programs compiled by the {TARGET} code generator written in Nunn: {agree} identical to "
              f"`nunnc asm` ({refused} of them refused the same way), {len(bad)} differ")
        sys.exit(1 if bad else 0)
    finally:
        driver.unlink(missing_ok=True)
        for p in written:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
