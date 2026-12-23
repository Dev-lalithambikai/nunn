#!/usr/bin/env python3
"""Packages (docs/README.md, decision 170): a folder packed by tools/package.nn can be
imported, and is refused once anything in it was changed. The interpreter, `nunnc run` and
`nunnc check` must say the same, and so must the checker written in Nunn (selfhost/).

    python3 tests/check_packages.py
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")
sys.path.insert(0, str(ROOT / "tests"))
from compare_selfhost_check import rust_check  # noqa: E402

FILES = {
    "main.nn": 'import area\nimport more.names as names\nfn about(r: f64) -> text { return names.title + " " + text(area.square(r)) }\n',
    "area.nn": "fn square(a: f64) -> f64 { return a * a }\n",
    "more/names.nn": 'let title = "a square of"\n',
    "notes \"1\".txt": "not code, but part of the package\n",
}
USE = "import shapes\nimport shapes.area as area\nprint(shapes.about(3), area.square(2))\n"
OK = "a square of 9 4\n"
AGAIN = "  Hint: get the package again; if you made the change yourself, pack it again with tools/package.nn\n"


def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=cwd)
    return r.stdout + r.stderr


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)

        def check(what, folder, prog, want):
            """want: what the program prints (a mistake: without the line of source)."""
            nonlocal bad
            p = d / folder / prog
            driver = ROOT / "selfhost" / f".packages_driver_{os.getpid()}.nn"
            driver.write_text(f'import checker as ck\nprint(ck.check_file("{p}"))\n', encoding="utf-8")
            try:
                mine = run([NUNNC, "run", str(driver)]).rstrip("\n")
            finally:
                driver.unlink()
            for who, got in (("interpreter", run(NUNN + [str(p)])), ("nunnc run", run([NUNNC, "run", str(p)]))):
                got = "".join(ln for ln in got.splitlines(keepends=True) if " | " not in ln)
                if got != want:
                    bad += 1
                    print(f"DIFFERS: {what} ({who}):\n{got}--- not:\n{want}")
            says = "ok" if want.startswith("a square") else want.rstrip("\n")
            for who, got in (("nunnc check", rust_check(p)), ("the checker in Nunn", mine)):
                if got != says:
                    bad += 1
                    print(f"DIFFERS: {what} ({who}):\n{got}\n--- not:\n{says}")

        pack = d / "app" / "shapes"
        for name, src in FILES.items():
            (pack / name).parent.mkdir(parents=True, exist_ok=True)
            (pack / name).write_text(src, encoding="utf-8")
        (d / "app" / "use.nn").write_text(USE, encoding="utf-8")
        tool = str(ROOT / "tools" / "package.nn")
        for cmd in (NUNN, [NUNNC, "run"]):   # a path from where it is run
            got = run(cmd + [tool, "shapes", "shapes", "1.0.0", "MIT"], cwd=d / "app")
            if got != "packed shapes 1.0.0: 4 files\n":
                bad += 1
                print(f"tools/package.nn says: {got}")
        m = json.loads((pack / "nunn.json").read_text(encoding="utf-8"))
        assert sorted(m["files"]) == sorted(FILES) and (m["version"], m["licence"]) == ("1.0.0", "MIT")
        check("packed", "app", "use.nn", OK)

        def changed(what, change, line, msg, prog="use.nn"):
            """The program against a copy of the package with one change."""
            shutil.copytree(d / "app", d / "copy")
            change(d / "copy" / "shapes")
            check(what, "copy", prog, f"Error on line {line}: {msg}")
            shutil.rmtree(d / "copy")

        def edit(name, text):
            return lambda p: (p / name).write_text(text, encoding="utf-8")
        was = "package 'shapes' was changed: {} is not the file that was packed\n" + AGAIN
        changed("a changed module", edit("area.nn", FILES["area.nn"] + " "), 1, was.format("area.nn"))
        changed("the imported file changed", edit("main.nn", FILES["main.nn"].replace("9", "8") + "\n"), 1, was.format("main.nn"))
        changed("a module in a folder changed", edit("more/names.nn", 'let title = "x"\n'), 1, was.format("more/names.nn"))
        changed("a file that is not code changed", edit('notes "1".txt', "other"), 1, was.format('notes "1".txt'))
        changed("a file missing", lambda p: (p / "area.nn").unlink(), 1,
                "package 'shapes' is not complete: area.nn is missing\n  Hint: get the package again\n")

        def added(p):
            (p / "extra.nn").write_text("let x = 1\n")
            (p.parent / "use.nn").write_text("import shapes.extra as e\nprint(e.x)\n")
        changed("a file added", added, 1,
                "extra.nn is not one of the files of package 'shapes'\n  Hint: its nunn.json does not list it\n")
        hint = ("the nunn.json of the package in folder 'shapes' is damaged\n  Hint: it needs a name, a version, "
                "a licence and the SHA-512 of each file; tools/package.nn writes it\n")
        for what, edited in (("no licence", {**m, "licence": ""}), ("no files", {**m, "files": [1]}), ("a list", [1]),
                             ("a file outside", {**m, "files": {**m["files"], "../use.nn": "0"}}),
                             ("a file from the root", {**m, "files": {**m["files"], "/etc/passwd": "0"}})):
            changed(f"nunn.json: {what}", edit("nunn.json", json.dumps(edited)), 1, hint)

        # the package's author, at work inside it, may change files before packing it again
        (pack / "try.nn").write_text("import area\nprint(\"a square of\", area.square(2))\n", encoding="utf-8")
        (pack / "area.nn").write_text("fn square(a: f64) -> f64 { return a ^ 2 }\n", encoding="utf-8")
        check("inside the package", "app/shapes", "try.nn", "a square of 4\n")
        got = run(NUNN + [tool, str(pack)])
        if got != "packed shapes 1.0.0: 5 files\n":
            bad += 1
            print(f"tools/package.nn says: {got}")
        check("packed again", "app", "use.nn", OK)
    print(f"packages: {bad} wrong")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
