#!/usr/bin/env python3
"""The Nunn lexer and parser written in Nunn (selfhost/lexer.nn, selfhost/parser.nn)
must give the same tokens and syntax trees as the Rust ones (`nunnc tokens`,
`nunnc sexpr`) for every program in the repository, and for broken variants of them
(an unclosed text, a stray character, a missing brace, ...), mistakes included.

    python3 tests/compare_selfhost.py [--native] [--interpreter]

By default the Nunn lexer runs compiled (`nunnc run`); --native builds it as a native
program, --interpreter runs it in the Python interpreter (slower).
"""
import ast, os, pathlib, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")


def rust_tokens(path):
    r = subprocess.run([NUNNC, "tokens", str(path)], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        m = re.match(r"\s*(\d+)([* ]) (\w+)(?:\((.*)\))?$", line)
        kind, raw = m.group(3), m.group(4)
        if raw is None:
            value = ""
        elif raw.startswith('"'):
            # Rust's Debug form of a string: turn \u{...} into Python's escape, then read it
            value = ast.literal_eval(re.sub(r"\\u\{([0-9a-f]+)\}", lambda k: "\\U%08x" % int(k.group(1), 16), raw))
        else:
            value = raw
        out.append((int(m.group(1)), m.group(2) == "*", kind, value))
    if r.returncode:
        m = re.match(r"Error on line (\d+): (.*)", r.stderr)
        out.append((int(m.group(1)), None, "Error", m.group(2)))
    return out


def nunn_tokens(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"(\d+)([* ]) (\w+) ?(.*)$", line)
        value = m.group(4).replace("\\\\", "\0").replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r").replace("\0", "\\")
        out.append((int(m.group(1)), m.group(2) == "*", m.group(3), value))
    return out


def rust_sexpr(path):
    r = subprocess.run([NUNNC, "sexpr", str(path)], capture_output=True, text=True)
    if r.returncode:
        return r.stderr.splitlines()[0]
    return r.stdout.rstrip("\n")


FLOAT = re.compile(r"\(float (\d+) ([^ )]+)\)")


def norm_floats(text):
    return FLOAT.sub(lambda m: "(float %s %r)" % (m.group(1), float(m.group(2))), text)


def same(a, b):
    # a mistake stops the Rust lexer before it prints anything: compare the mistakes
    if b and b[-1][2] == "Error":
        return bool(a) and (a[-1][0], a[-1][2], a[-1][3]) == (b[-1][0], b[-1][2], b[-1][3])
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x[2] == "Error" or y[2] == "Error":
            if (x[0], x[2], x[3]) != (y[0], y[2], y[3]):
                return False
        elif x[2] == "Float":
            if (x[0], x[1], x[2]) != (y[0], y[1], y[2]) or float(x[3]) != float(y[3]):
                return False
        elif x != y:
            return False
    return True


def main():
    files = sorted(p for d in ("examples", "tests/cases", "aios", "aios/ai", "quantum", "selfhost") for p in (ROOT / d).glob("*.nn")
                   if not p.name.startswith("."))   # not other checks' scratch copies
    tmp = pathlib.Path(tempfile.mkdtemp())
    sources = []
    for f in files:
        src = f.read_text(encoding="utf-8")
        sources.append((f.relative_to(ROOT), src))
        # broken variants: an unclosed text, characters Nunn does not know
        sources.append((f"{f.relative_to(ROOT)} (unclosed text)", src + '\nprint("never closed\n'))
        sources.append((f"{f.relative_to(ROOT)} (stray @)", src.replace("=", "@", 1)))
        sources.append((f"{f.relative_to(ROOT)} (stray €)", src.replace("=", "€", 1)))
        # names outside ASCII follow Unicode: letters, numbers and marks, but not ² ³ or symbols
        sources.append((f"{f.relative_to(ROOT)} (Unicode names)",
                        src + "\nlet நன்றி१ = 1\nlet x½Ⅻ = 2\nlet ﬁ²·y = 3\n"))
        sources.append((f"{f.relative_to(ROOT)} (mark starts a name)", src + "\nlet ि = 3\n"))
        # broken for the parser
        k = src.rfind("}")
        if k >= 0:
            sources.append((f"{f.relative_to(ROOT)} (no last brace)", src[:k] + src[k + 1:]))
        sources.append((f"{f.relative_to(ROOT)} (bracket for paren)", src.replace("(", "[", 1)))
        sources.append((f"{f.relative_to(ROOT)} (let without a name)", src + "\nlet = 5\n"))
        sources.append((f"{f.relative_to(ROOT)} (return outside a function)", src + "\nreturn 1\n"))
        sources.append((f"{f.relative_to(ROOT)} (dangling operator)", src + "\nprint(1 +)\n"))
        sources.append((f"{f.relative_to(ROOT)} (bad type)", src.replace(": int", ": integer", 1)))
    paths = []
    for k, (_, src) in enumerate(sources):
        p = tmp / f"s{k}.nn"
        p.write_text(src, encoding="utf-8")
        paths.append(p)
    listing = tmp / "files.txt"
    listing.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    driver = ROOT / "selfhost" / f".compare_driver_{os.getpid()}.nn"
    driver.write_text(
        "import lexer as lx\nimport parser as ps\n"
        f"for path in lines(read(\"{listing}\")) {{\n"
        "    if path != \"\" {\n"
        "        print(\"#FILE \" + path)\n"
        "        for t in lx.lex(read(path)) { print(lx.show(t)) }\n"
        "        print(\"#PARSE\")\n"
        "        print(ps.show_program(read(path)))\n"
        "    }\n"
        "}\n", encoding="utf-8")
    try:
        if "--interpreter" in sys.argv:
            r = subprocess.run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(driver)],
                               capture_output=True, text=True)
        elif "--native" in sys.argv:
            exe = tmp / "lexer"
            b = subprocess.run([NUNNC, "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode:
                print(b.stderr)
                sys.exit(1)
            r = subprocess.run(EXEC + [str(exe)], capture_output=True, text=True)
        else:
            r = subprocess.run([NUNNC, "run", str(driver)], capture_output=True, text=True)
    finally:
        driver.unlink()
    if r.returncode:
        print(r.stdout[-2000:], r.stderr)
        sys.exit(1)
    chunks = ("\n" + r.stdout).split("\n#FILE ")[1:]
    bad = pbad = 0
    for (name, _), p, chunk in zip(sources, paths, chunks):
        head, _, body = chunk.partition("\n")
        assert head == str(p), (head, p)
        body, _, tree = body.partition("#PARSE\n")
        tree, want = norm_floats(tree.rstrip("\n")), norm_floats(rust_sexpr(p))
        if tree != want:
            pbad += 1
            if pbad <= 3:
                for k, (x, y) in enumerate(zip(tree.splitlines(), want.splitlines())):
                    if x != y:
                        print(f"PARSE DIFFERS: {name}, statement {k}:\n  Nunn parser: {x}\n  Rust parser:  {y}")
                        break
                else:
                    print(f"PARSE DIFFERS: {name}: {len(tree.splitlines())} statements from Nunn, {len(want.splitlines())} from Rust")
        mine, theirs = nunn_tokens(body), rust_tokens(p)
        if not same(mine, theirs):
            bad += 1
            if bad <= 3:
                for k, (x, y) in enumerate(zip(mine, theirs)):
                    if x != y:
                        print(f"DIFFERENT: {name}, token {k}: Nunn lexer {x}, Rust lexer {y}")
                        break
                else:
                    print(f"DIFFERENT: {name}: {len(mine)} tokens from the Nunn lexer, {len(theirs)} from Rust")
    ntok = sum(len(nunn_tokens(c.partition("\n")[2].partition("#PARSE\n")[0])) for c in chunks)
    print(f"{len(sources)} programs ({ntok} tokens) lexed by the Nunn lexer written in Nunn: {bad} differ from the Rust lexer")
    print(f"{len(sources)} programs parsed by the Nunn parser written in Nunn: {pbad} differ from the Rust parser")
    sys.exit(1 if bad or pbad else 0)


if __name__ == "__main__":
    main()
