#!/usr/bin/env python3
"""The Nunn checker written in Nunn (selfhost/checker.nn) must report exactly what the
Rust checker (`nunnc check`) reports: the same first mistake, line, message and hint, or
"ok" for both. It runs on every program in the repository, on variants with name and
type mistakes (a misspelt name, a let that is changed, a name declared twice, push()
onto a let, a wrong declared type, ...), and on the realistic mistakes of
tests/compare_checker.py (wrong units, a number replaced by text, a declared type
changed, let instead of var, a misspelt name, an operator changed).

    python3 tests/compare_selfhost_check.py [--native] [--interpreter]

Without an option the checker runs compiled (`nunnc run`); --native builds it to machine
code first (fastest); --interpreter runs it in interpreter/nunn.py (slow). Parse errors
only need the same first line. PER_PROGRAM=n sets how many realistic mistakes each
program gets (15), SHOW=n how many differences are printed (5).
"""
import os, pathlib, random, re, signal, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402
from compare_checker import variants as mistake_variants  # noqa: E402

# realistic mistakes of every kind per program (wrong units, a number replaced by text,
# a declared type changed, let instead of var, a misspelt name, an operator changed)
PER_PROGRAM = int(os.environ.get("PER_PROGRAM", "15"))

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")

# the mistakes selfhost/checker.nn looks for
NAME_KINDS = re.compile(
    r"has not been declared$|is already declared here$|was declared with let, so it cannot change$"
    r"|needs a variable to change$|^push\(\) takes a list and a value$|^remove\(\) takes a map and a key$"
    r"|^add\(\) takes a store, a value and optional details$")


def rust_check(path):
    r = subprocess.run([NUNNC, "check", str(path)], capture_output=True, text=True)
    if r.returncode == 0:
        return "ok"
    lines = r.stderr.splitlines()
    return "\n".join([lines[0]] + [x for x in lines[1:] if x.startswith("  Hint: ")])


def message(report):
    m = re.match(r"Error on line \d+: (.*)", report.splitlines()[0])
    return m.group(1) if m else None


def line_of(report):
    m = re.match(r"Error on line (\d+): ", report.splitlines()[0])
    return int(m.group(1)) if m else None


def parse_error(path):
    return subprocess.run([NUNNC, "parse", str(path)], capture_output=True, text=True).returncode != 0


DECL = re.compile(r"^(let|var) (\w+)", re.M)
FN = re.compile(r"^fn \w+", re.M)


def variants(src):
    """(label, source) pairs with name mistakes added."""
    out = []
    tops = DECL.findall(src)
    lets = [n for kw, n in tops if kw == "let"]
    if tops:
        name = tops[0][1]
        out.append(("used before it exists", f"print({name})\n" + src))
        out.append(("declared twice", src + f"\nlet {name} = 0\n"))
    if lets:
        out.append(("let changed", src + f"\n{lets[-1]} = {lets[-1]}\n"))
        out.append(("push onto a let", src + f"\npush({lets[0]}, 1)\n"))
        out.append(("let item changed", src + f"\n{lets[0]}[0] = 1\n"))
    # a misspelt name: the last declared name that is used again, its last use
    for kw, name in reversed(tops):
        uses = [m.start() for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"(?!\w)", src)]
        if len(uses) > 1 and len(name) > 2:
            k = uses[-1]
            out.append(("misspelt", src[:k] + name[:-1] + src[k + len(name):]))
            out.append(("letters swapped", src[:k] + name[1] + name[0] + name[2:] + src[k + len(name):]))
            break
    if FN.search(src):
        # inside a function, names declared later around it count for "did you mean"
        name = tops[-1][1] if tops else "x"
        out.append(("misspelt in a function", src + f"\nfn zz_probe() {{\n    return {name}q + 1\n}}\n"))
        out.append(("assigned in a function", src + "\nfn zz_probe2() {\n    nothing_here = 1\n}\n"))
    out.append(("misspelt built-in", src + "\nprint(lenn([1]))\n"))
    out.append(("loop variable changed", src + "\nfor zz_i in 1..2 { zz_i = 3 }\n"))
    out.append(("record default", src + "\nrecord ZzR { a: int = zz_nope }\n"))
    # type mistakes with plain values
    out.append(("wrong declared type", src + "\nlet zz_t: int = \"seven\"\n"))
    out.append(("number as condition", src + "\nif len([1]) + 1 { print(1) }\nwhile 0 { }\n"))
    out.append(("text minus number", src + "\nlet zz_s = \"a\"\nprint(zz_s - 1)\n"))
    out.append(("division by zero", src + "\nlet zz_n = 4\nprint(zz_n % 0)\n"))
    out.append(("wrong list item", src + "\nlet zz_l: list<f64> = [1, 2.5, \"x\"]\n"))
    out.append(("wrong map value", src + "\nvar zz_m: map<text,int> = {\"a\": 1, \"b\": true}\n"))
    out.append(("wrong result", src + "\nfn zz_r(a: int) -> text {\n    return a * 2\n}\n"))
    out.append(("chained comparison", src + "\nprint(1 < 2 < 3)\n"))
    out.append(("loop over a number", src + "\nfor zz_k in 5 { }\n"))
    out.append(("typed var changed", src + "\nvar zz_v: bool = true\nzz_v = none\n"))
    if lets:
        out.append(("let as condition", src + f"\nif {lets[0]} {{ print(1) }}\n"))
    return out


def main():
    # a killed run still removes the variants it wrote next to the programs
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    files = sorted(p for d in ("examples", "tests/cases", "aios", "aios/ai", "quantum", "selfhost") for p in (ROOT / d).glob("*.nn")
                   if not p.name.startswith("."))
    sources = []
    for f in files:
        src = f.read_text(encoding="utf-8")
        rel = f.relative_to(ROOT)
        sources.append((f, str(rel), src))
        for label, v in variants(src):
            sources.append((f, f"{rel} ({label})", v))
        rng = random.Random(str(rel))
        for k, v in enumerate(mistake_variants(src, rng)[:PER_PROGRAM]):
            sources.append((f, f"{rel} (mistake {k})", v))
    # variants sit next to their program, so its imports still work
    paths = []
    tag = f".chk{os.getpid()}_"
    tmp = pathlib.Path(tempfile.mkdtemp())
    driver = ROOT / "selfhost" / f".check_driver_{os.getpid()}.nn"
    try:
        for k, (f, _, src) in enumerate(sources):
            p = f.parent / f"{tag}{k}.nn"
            p.write_text(src, encoding="utf-8")
            paths.append(p)
        listing = tmp / "files.txt"
        listing.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
        driver.write_text(
            "import checker as ck\n"
            f"for path in lines(read(\"{listing}\")) {{\n"
            "    if path != \"\" {\n"
            "        print(\"#FILE \" + path)\n"
            "        print(ck.check_file(path))\n"
            "    }\n"
            "}\n", encoding="utf-8")
        if "--interpreter" in sys.argv:
            r = subprocess.run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(driver)],
                               capture_output=True, text=True)
        elif "--native" in sys.argv:
            exe = tmp / "checker"
            b = subprocess.run([NUNNC, "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode:
                print(b.stderr)
                sys.exit(1)
            r = subprocess.run(EXEC + [str(exe)], capture_output=True, text=True)
        else:
            r = subprocess.run([NUNNC, "run", str(driver)], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr)
            sys.exit(1)
        chunks = ("\n" + r.stdout).split("\n#FILE ")[1:]
        agree = rust_found = nunn_found = 0
        bad = []
        for (_, name, _), p, chunk in zip(sources, paths, chunks):
            head, _, mine = chunk.partition("\n")
            assert head == str(p), (head, p)
            mine = mine.rstrip("\n")
            want = rust_check(p)
            if want != "ok" and not parse_error(p):
                rust_found += 1
            if mine == want:
                agree += 1
                if want != "ok" and not parse_error(p):
                    nunn_found += 1
                continue
            if parse_error(p):
                if mine.splitlines()[0] == want.splitlines()[0]:
                    agree += 1
                    continue
                bad.append((name, mine, want))
                continue
            bad.append((name, mine, want))
        for name, mine, want in bad[:int(os.environ.get("SHOW", "5"))]:
            print(f"DIFFERS: {name}\n  Nunn checker: {mine!r}\n  Rust checker:  {want!r}")
        print(f"{len(sources)} programs checked by the Nunn checker written in Nunn: {agree} agree with "
              f"`nunnc check`, {len(bad)} differ; it finds {nunn_found} of the Rust checker's {rust_found} mistakes")
        sys.exit(1 if bad else 0)
    finally:
        driver.unlink(missing_ok=True)
        for p in paths:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
