#!/usr/bin/env python3
"""Checks that the Rust compiler front end (nunnc parse) and the Python
interpreter (nunn.py --check) accept exactly the same programs and report the
same syntax errors, on every program in the repository plus thousands of
deliberately broken variants of them.

    python3 tests/compare_frontends.py            # build nunnc first: cargo build --release
"""
import pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "interpreter"))
import nunn  # noqa: E402

def check_units_list():
    """compiler/src/units.rs copies the interpreter's tables; they must match."""
    from units import UNITS, KINDS
    rust = (ROOT / "compiler" / "src" / "units.rs").read_text(encoding="utf-8")
    def table(name):
        body = rust[rust.index(f"pub const {name}"):]
        return body[body.index("= &[") + 4:body.index("];")]
    names = table("UNIT_NAMES").replace('"', "").split(", ")
    dims = [tuple(int(x) for x in row.split(",")) for row in
            table("UNIT_DIMS").replace(" ", "").replace("\n", "").strip("[],").split("],[")]
    kinds = [(k, tuple(int(x) for x in d.split(","))) for k, d in
             __import__("re").findall(r'\("(\w+)", \[([-\d, ]+)\]\)', table("KINDS"))]
    builtins = __import__("re").findall(r'"([^"]+)"', table("BUILTIN_NAMES"))
    scales = [float(x) for x in table("UNIT_SCALES").split(", ")]
    from units import DISPLAY
    display = [(tuple(int(x) for x in d.split(",")), n) for d, n in
               __import__("re").findall(r'\(\[([-\d, ]+)\], "(\w+)"\)', table("DISPLAY"))]
    if (names != list(UNITS) or dims != [d for _, d in UNITS.values()] or kinds != list(KINDS.items())
            or builtins != list(nunn.Interpreter().base.vars)
            or scales != [float(sc) for sc, _ in UNITS.values()] or display != list(DISPLAY.items())):
        sys.exit("compiler/src/units.rs is out of date with interpreter/units.py or nunn.py")

def run(cmd, path):
    # read the bytes as they are: text=True would turn a carriage return into a newline
    r = subprocess.run(cmd + [str(path)], capture_output=True, timeout=30)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8")

def python_check(src):
    """nunn.py --check, run in this process (starting Python thousands of times is slow)."""
    try:
        nunn.Parser(nunn.lex(src)).program()
        return 0, "ok\n"
    except nunn.NunnError as e:
        return 1, e.pretty(src.splitlines()) + "\n"

def variants(src, rng):
    """Realistic mistakes: a file cut off part way, a character or a word deleted,
    a bracket or quote dropped."""
    lines = src.splitlines(keepends=True)
    for k in range(1, len(lines)):
        yield "".join(lines[:k])
    for _ in range(25):
        if not src: break
        i = rng.randrange(len(src))
        yield src[:i]
        yield src[:i] + src[i + 1:]
        j = min(len(src), i + rng.randint(2, 8))
        yield src[:i] + src[j:]
    for ch in "{}()[]\":,":
        positions = [i for i, c in enumerate(src) if c == ch]
        for i in rng.sample(positions, min(3, len(positions))):
            yield src[:i] + src[i + 1:]

def main():
    if not NUNNC.exists():
        sys.exit("build the compiler first: cd compiler && cargo build --release")
    check_units_list()
    files = sorted(ROOT.glob("examples/**/*.nn")) + sorted(ROOT.glob("tests/cases/**/*.nn")) + sorted(ROOT.glob("aios/*_test.nn")) + sorted(ROOT.glob("aios/ai/*_test.nn")) + sorted(ROOT.glob("quantum/*_test.nn")) + sorted(ROOT.glob("selfhost/*_test.nn")) + sorted(ROOT.glob("aios/lotus/*.nn"))
    files = [p for p in files if not p.name.startswith(".")]  # skip other scripts' temporary variants
    rng = random.Random(42)
    same = differ = 0
    with tempfile.TemporaryDirectory() as tmp:
        probe = pathlib.Path(tmp) / "probe.nn"
        for f in files:
            src = f.read_text(encoding="utf-8")
            for k, text in enumerate([src] + list(variants(src, rng))):
                probe.write_text(text, encoding="utf-8")
                a, b = python_check(text), run([str(NUNNC), "parse"], probe)
                if a == b:
                    same += 1
                    continue
                differ += 1
                if differ <= 5:
                    print(f"DIFFERENT: {f.relative_to(ROOT)} variant {k}\n--- program ---\n{text}\n"
                          f"--- python ---\n{a[1]}--- rust ---\n{b[1]}")
    print(f"{same} programs agree, {differ} differ ({len(files)} files and their broken variants)")
    sys.exit(1 if differ else 0)

if __name__ == "__main__":
    main()
