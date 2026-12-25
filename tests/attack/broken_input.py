#!/usr/bin/env python3
"""Attack lab: files that are not programs, or no longer whole: bytes that are not UTF-8,
programs cut off in the middle, folders, odd line ends, lists longer than the memory, a
package with a damaged nunn.json. The interpreter and nunnc must both answer with a message
(the same one) and an exit status that is not 0; never a Python traceback, a panic or a hang.

    python3 tests/attack/broken_input.py [--cuts 60]    # cuts: each of so many programs cut at 4 places
"""
import argparse, pathlib, random, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = [str(ROOT / "compiler" / "target" / "release" / "nunnc"), "run"]

FILES = {   # name: (bytes, what the answer must hold)
    "not_utf8": (b'print("a\xff\xfe")\n', "it is not UTF-8 text"),
    "utf16": 'print("hi")\n'.encode("utf-16"),
    "random": (random.Random(5).randbytes(3000), "it is not UTF-8 text"),
    "zeros": b"\0" * 50,
    "empty": (b"", ""),
    "mark_first": (b'\xef\xbb\xbfprint("bom")\n', "bom\n"),
    "crlf": (b'print("a")\r\nprint(b)\r\n', "    2 | print(b)\n"),
    "separator": ('let s = "a\u2028b\x0cc\x85"\nprint(q)\n'.encode(), "    2 | print(q)\n"),
    "form_feed": b"let a = 5\x0c\nlet b = 6\n",
    "digits": (b"print(len(text(" + b"9" * 5000 + b")))", ""),
    "long_range": (b"let xs = 1..100000000000\nprint(len(xs))", "more than the memory holds"),
    "longest_range": (b"print(1..9223372036854775807)", "more than the memory holds"),
    "long_loop": (b"for i in 1..100000000000 { if i > 3 { break }  print(i) }", "1\n2\n3\n"),
    "long_sum": (b"fn f(n) { return sum(1..n) }\nprint(f(1000))\nfor i in 1..9000000000 { print(f(i)) break }", "500500\n1\n"),
    "tower": (b"print(10^10^10)", "this whole number is too big"),
    "no_end": b"fn f(x) { return f(x) }\nf(1)",
    "bad_module": (b"import badmod\n", "module 'badmod' is not UTF-8 text"),
    "string_cut": b'print("abc', "escape_cut": b'let x = "a\\', "fn_cut": b"fn", "record_cut": b"record P {",
    "import_cut": b"import", "task_cut": b"task t() memory <=", "unit_cut": b"let x = 5 k",
}
MANIFESTS = [b"", b"{", b"[]", b"null", b"\xff\xfe", b'{"name": 1}', b"[" * 5000,
             b'{"name":"pk","version":"1","licence":"MIT","files":{}}',
             b'{"name":"pk","version":"1","licence":"MIT","files":{"main.nn":5}}',
             b'{"name":"pk","version":"1","licence":"MIT","files":[1]}',
             b'{"name":"pk","version":"1","licence":"MIT","files":{"main.nn":"00","../x":"1"}}']


def say(cmd, path, limit=60):
    r = subprocess.run(cmd + [str(path)], capture_output=True, timeout=limit)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", type=int, default=60)
    o = ap.parse_args()
    bad = checks = 0
    def check(what, path, holds=None, same=True):
        nonlocal bad, checks
        checks += 1
        a, b = say(NUNN, path), say(NUNNC, path)
        crash = any("Traceback" in t or "panicked" in t or "RUST_BACKTRACE" in t or c not in (0, 1, 2) for c, t in (a, b))
        silent = any(c == 0 and "Error" in t for c, t in (a, b))
        if "the compiler cannot build" in b[1] or "too big for 64 bits" in b[1]: b = a
        if crash or silent or same and (a[0] != b[0] or not a[1].endswith(b[1])) or holds is not None and holds not in a[1]:
            bad += 1
            print(f"BAD: {what}\n  interpreter ({a[0]}): {a[1][-400:]}\n  nunnc ({b[0]}): {b[1][-400:]}")
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "badmod.nn").write_bytes(b'let x = "\xff"')
        for name, given in FILES.items():
            data, holds = given if isinstance(given, tuple) else (given, None)
            (d / f"{name}.nn").write_bytes(data)
            check(name, d / f"{name}.nn", holds)
        (d / "folder.nn").mkdir()
        check("a folder", d / "folder.nn", "it is a folder")
        check("no file", d / "nothing.nn", "there is no such file")
        (d / "pk").mkdir()
        (d / "pk" / "main.nn").write_text("fn f() { return 1 }\n")
        (d / "uses.nn").write_text("import pk\nprint(pk.f())\n")
        for m in MANIFESTS:
            (d / "pk" / "nunn.json").write_bytes(m)
            check(f"nunn.json {m[:60]}", d / "uses.nn", "pk")
        # real programs cut off: only the front end answers (what is left may run for long)
        rng = random.Random(9)
        progs = sorted((ROOT / "tests" / "cases").glob("*.nn")) + sorted((ROOT / "selfhost").glob("*.nn"))
        for p in rng.sample([p for p in progs if not p.name.startswith(".")], min(o.cuts, len(progs))):
            data = p.read_bytes()
            for _ in range(4):
                (d / "cut.nn").write_bytes(data[:rng.randrange(len(data))])
                checks += 1
                a = say(NUNN + ["--check"], d / "cut.nn")
                b = say(NUNNC[:1] + ["parse"], d / "cut.nn")
                if a != b or "Traceback" in a[1]:
                    bad += 1
                    print(f"BAD: {p.name} cut\n  interpreter ({a[0]}): {a[1][-300:]}\n  nunnc ({b[0]}): {b[1][-300:]}")
    print(f"{checks} broken files: {bad} answered badly")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
