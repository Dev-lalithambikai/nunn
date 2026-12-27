#!/usr/bin/env python3
"""Attack lab: files that are not programs, or no longer whole: bytes that are not UTF-8,
programs cut off in the middle, folders, odd line ends, lists longer than the memory, a
package with a damaged nunn.json. The interpreter and nunnc must both answer with a message
(the same one) and an exit status that is not 0; never a Python traceback, a panic or a hang.

    python3 tests/attack/broken_input.py [--cuts 60]    # cuts: each of so many programs cut at 4 places
"""
import argparse, pathlib, random, signal, struct, subprocess, sys, tempfile, time, zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = [str(ROOT / "compiler" / "target" / "release" / "nunnc"), "run"]

FILES = {   # name: (bytes, what the answer must hold)
    "not_utf8": (b'print("a\xff\xfe")\n', "it is not UTF-8 text"),
    "utf16": 'print("hi")\n'.encode("utf-16"),
    "random": (random.Random(5).randbytes(3000), "it is not UTF-8 text"),
    "zeros": (b"\0" * 50, "the character with the number 0"),
    "zero_in_text": (b'print(1)\nprint("a\0b")\n', "Error on line 2: a program cannot hold the character with the number 0"),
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


SOUND = b"RIFF" + struct.pack("<I", 44) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 2, 8000, 32000, 4, 16) + b"data" + struct.pack("<I", 8) + b"12345678"


def picture(w, h):
    part = lambda kind, b: struct.pack(">I", len(b)) + kind + b + struct.pack(">I", zlib.crc32(kind + b))
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + part(b"IDAT", zlib.compress(b"\0" * 20000 if w > 99 else b"\0" * 99)) + part(b"IEND", b""))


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
        # an output nobody reads any more (`| head`) ends the program quietly; a full disk is told
        long = d / "long.nn"
        long.write_text('for i in 1..20000 { print("line", i) }\n')
        subprocess.run([NUNNC[0], "build", str(long), "-o", str(d / "long")], check=True)
        short = d / "short.nn"
        short.write_text('print("one line")\n')
        subprocess.run([NUNNC[0], "build", str(short), "-o", str(d / "short")], check=True)
        for what, cmd in ("interpreted", NUNN + [str(long)]), ("nunnc run", NUNNC + [str(long)]), ("native", [str(d / "long")]), \
                         ("nunnc asm", [NUNNC[0], "asm", str(ROOT / "selfhost" / "lexer.nn")]):
            checks += 1
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p.stdout.read(5); p.stdout.close()
            err, status = p.stderr.read(), p.wait()
            if err or status not in (141, -13):
                bad += 1
                print(f"BAD: {what}, its output closed: status {status}, {err[-300:]}")
        for what, cmd in [(w, c + [str(f)]) for w, c in (("interpreted", NUNN), ("nunnc run", NUNNC)) for f in (long, short)] \
                         + [("native", [str(d / "long")]), ("native", [str(d / "short")])]:
            if not pathlib.Path("/dev/full").is_char_device(): break    # only Linux has it
            checks += 1
            with open("/dev/full", "w") as full: r = subprocess.run(cmd, stdout=full, stderr=subprocess.PIPE)
            if r.returncode != 1 or r.stderr != b"Error: the output could not be written\n  Hint: is the disk full?\n":
                bad += 1
                print(f"BAD: {what}, onto a full disk: status {r.returncode}, {r.stderr[-300:]}")
        # Ctrl-C ends a program that runs for ever, at once and quietly
        loop = d / "loop.nn"
        loop.write_text('print("go")\nwhile true { sleep(10 ms) }\n')
        checks += 1
        p = subprocess.Popen(NUNN + [str(loop)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(2)
        p.send_signal(signal.SIGINT)
        try: out, err = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill(); out, err = p.communicate()
        if (p.returncode, out, err) != (130, b"go\n", b""):
            bad += 1
            print(f"BAD: interpreted, Ctrl-C: status {p.returncode}, {out}, {err[-300:]}")
        (d / "folder.nn").mkdir()
        check("a folder", d / "folder.nn", "it is a folder")
        check("no file", d / "nothing.nn", "there is no such file")
        (d / "pk").mkdir()
        (d / "pk" / "main.nn").write_text("fn f() { return 1 }\n")
        (d / "uses.nn").write_text("import pk\nprint(pk.f())\n")
        for m in MANIFESTS:
            (d / "pk" / "nunn.json").write_bytes(m)
            check(f"nunn.json {m[:60]}", d / "uses.nn", "pk")
        # pictures whose sizes, multiplied, no longer fit in 64 bits; sound cut in the middle of a value
        for name, data in {"huge.png": picture(4294867189, 1431689135), "flat.png": picture(5, 0), "small.png": picture(9, 9),
                           "huge.ppm": b"P6 4294967296 4294967296 255 abc", "wide.ppm": b"P6 6148914691236517206 1 255 abc",
                           "short.ppm": b"P6 2 2 255 abc", "short.wav": b"RIFFxx", "empty.wav": SOUND[:44], "half.wav": SOUND[:49],
                           "no_data.wav": SOUND[:36], "no_fmt.wav": SOUND[:12] + SOUND[36:]}.items():
            (d / name).write_bytes(data)
            (d / "reads.nn").write_text(f'print(read("{name}"))\n')
            check(name, d / "reads.nn")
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
