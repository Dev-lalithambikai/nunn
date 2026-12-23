#!/usr/bin/env python3
"""Every example in docs/guide.md must print exactly what the guide says, in the
interpreter and compiled (nunnc run, when the compiler is built). A box marked `nunn a/b.nn`
is a file for the examples after it to import; `output --trace` is what --trace shows.

    python3 tests/check_guide.py [--show]     # --show prints what each example printed
"""
import pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"

def main():
    text = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    pairs = re.findall(r"```nunn\n(.*?)```\s*```output( --trace)?\n(.*?)```", text, re.S)
    extra = re.findall(r"```nunn (\S+)\n(.*?)```", text, re.S)
    show = "--show" in sys.argv
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        prog = pathlib.Path(d) / "example.nn"
        for name, code in extra:
            (prog.parent / name).parent.mkdir(parents=True, exist_ok=True)
            (prog.parent / name).write_text(code, encoding="utf-8")
        for n, (code, trace, expected) in enumerate(pairs, 1):
            prog.write_text(code, encoding="utf-8")
            runs = [("interpreter", [sys.executable, str(ROOT / "interpreter" / "nunn.py")] + trace.split() + [str(prog)])]
            if NUNNC.exists() and not trace:
                runs.append(("compiled", [str(NUNNC), "run", str(prog)]))
            for who, cmd in runs:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                got = r.stdout + r.stderr
                if show and who == "interpreter":
                    print(f"--- example {n}\n{got}", end="")
                if got != expected:
                    failed += 1
                    print(f"example {n} ({who}) prints:\n{got}--- but the guide says:\n{expected}")
    print(f"{len(pairs)} guide examples, {failed} wrong")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
