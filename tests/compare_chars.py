#!/usr/bin/env python3
"""char_kind() and the names the lexers accept must follow the same Unicode rules in
Python (unicodedata) and in compiled code (Rust's tables plus compiler/src/wordchars.rs).

Every character Python's Unicode tables know (except surrogates, private use and line
ends) is written to a file; a Ganit program reads it and prints char_kind() of each one,
interpreted, compiled (`ganitc run`) and native. Then every letter, number and mark is
tried as a name in both front ends (`ganitc tokens` and the interpreter's lexer).

    python3 tests/compare_chars.py

Characters assigned in only one of the two Unicode versions are skipped (Python's tables
and Rust's are not always the same version).
"""
import ast, os, pathlib, re, subprocess, sys, tempfile, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
GANITC = str(ROOT / "compiler" / "target" / "release" / "ganitc")
sys.path.insert(0, str(ROOT / "interpreter"))
import ganit  # noqa: E402

PROGRAM = """let chars = read("chars.txt")
var out = []
var i = 0
while i < len(chars) {
    push(out, char_kind(chars[i]))
    i = i + 1
}
print(join(out, ","))
"""


def rust_name(tok):
    """The name in `ganitc tokens` output, Id("..."), read from Rust's Debug form."""
    if not (tok.startswith('Id("') and tok.endswith('")')):
        return None
    raw = re.sub(r"\\u\{([0-9a-f]+)\}", lambda k: "\\U%08x" % int(k.group(1), 16), tok[3:-1])
    return ast.literal_eval(raw)


def characters():
    for u in range(0x110000):
        c = chr(u)
        cat = unicodedata.category(c)
        if cat in ("Cn", "Cs", "Co") or c in "\n\r\x0b\x0c\x1c\x1d\x1e\x85  ":
            continue  # unassigned, surrogates, private use; line ends change when read
        yield c


def main():
    chars = list(characters())
    want = [ganit.char_kind(c) for c in chars]
    fails = 0
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "chars.txt").write_text("".join(chars), encoding="utf-8")
        prog = d / "kinds.gn"
        prog.write_text(PROGRAM, encoding="utf-8")
        runs = {"interpreted": [sys.executable, str(ROOT / "interpreter" / "ganit.py"), str(prog)],
                "compiled": [GANITC, "run", str(prog)]}
        exe = d / "kinds"
        b = subprocess.run([GANITC, "build", str(prog), "-o", str(exe)] + BUILD, capture_output=True, text=True)
        if b.returncode:
            print("native build failed:", b.stderr)
            fails += 1
        else:
            runs["native"] = EXEC + [str(exe)]
        for how, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            got = r.stdout.strip().split(",")
            if r.returncode or len(got) != len(chars):
                print(f"{how}: failed ({r.stderr.strip()[:200]})")
                fails += 1
                continue
            diff = [(c, w, g) for c, w, g in zip(chars, want, got) if w != g]
            # a character only Rust's newer tables know reads as unassigned in Python: skip
            for c, w, g in diff[:20]:
                print(f"{how}: U+{ord(c):04X} {unicodedata.name(c, '?')}: Python says {w}, got {g}")
            fails += len(diff)
            print(f"{how}: {len(chars) - len(diff)} of {len(chars)} characters agree")

        # names: "x" followed by each letter, number and mark, and each letter alone,
        # must be one name each, in both lexers
        tries = ["x" + c for c, k in zip(chars, want) if k in ("letter", "number", "mark") and c not in "²³"]
        tries += [c for c, k in zip(chars, want) if k == "letter"]
        src = "".join(t + "\n" for t in tries)
        f = d / "names.gn"
        f.write_text(src, encoding="utf-8")
        r = subprocess.run([GANITC, "tokens", str(f)], capture_output=True, text=True, encoding="utf-8")
        rust = [ln.split(None, 1)[1] for ln in r.stdout.splitlines()][:-1]
        rust = [rust_name(x) for x in rust]
        try:
            py = [(t.kind, t.val) for t in ganit.lex(src)][:-1]
        except ganit.GanitError as e:
            py = []
            print("interpreter lexer:", e.args[0] if e.args else e)
        bad_r = sum(1 for g, w in zip(rust, tries) if g != w) + abs(len(rust) - len(tries))
        bad_p = sum(1 for (k, v), t in zip(py, tries) if (k, v) != ("id", t)) + abs(len(py) - len(tries))
        if r.returncode:
            print("Rust lexer:", r.stderr.strip()[:200])
        print(f"names: {len(tries)} tried, Rust lexer {bad_r} wrong, interpreter lexer {bad_p} wrong")
        fails += bad_r + bad_p
    print("ok" if not fails else f"{fails} differences")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
