#!/usr/bin/env python3
"""The mistakes people used to Python, Rust or C make first (tests/habits.md): the
interpreter and `nunnc run` must print exactly what the file says, and the checker written
in Nunn (selfhost/) must report what `nunnc check` reports, hints included. Also checks
that selfhost/habits.nn is the same table as interpreter/habits.txt.

    python3 tests/check_habits.py
"""
import os, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")
sys.path.insert(0, str(ROOT / "interpreter"))
sys.path.insert(0, str(ROOT / "tests"))
import nunn  # noqa: E402
from compare_selfhost_check import rust_check  # noqa: E402


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr


def main():
    text = (ROOT / "tests" / "habits.md").read_text(encoding="utf-8")
    pairs = re.findall(r"```nunn\n(.*?)```\s*```output\n(.*?)```", text, re.S)
    bad = 0
    driver = ROOT / "selfhost" / f".habits_driver_{os.getpid()}.nn"
    with tempfile.TemporaryDirectory() as d:
        progs = [pathlib.Path(d) / f"h{n}.nn" for n in range(len(pairs))]
        for p, (code, _) in zip(progs, pairs):
            p.write_text(code, encoding="utf-8")
        driver.write_text("import checker as ck\nimport habits as hb\n"
                          + "".join(f'print("#FILE")\nprint(ck.check_file("{p}"))\n' for p in progs)
                          + 'print("#FILE")\nfor k in hb.HABITS { print(k + "\\t" + hb.HABITS[k]) }\n', encoding="utf-8")
        try:
            own = run([NUNNC, "run", str(driver)]).split("#FILE\n")[1:]
        finally:
            driver.unlink()
        for p, (code, want), mine in zip(progs, pairs, own):
            for who, got, exp in (("interpreter", run(NUNN + [str(p)]), want), ("nunnc run", run([NUNNC, "run", str(p)]), want),
                                  ("the checker in Nunn", mine.rstrip("\n"), rust_check(p))):
                if got != exp:
                    bad += 1
                    print(f"DIFFERS ({who}):\n{code}--- says:\n{got}\n--- not:\n{exp}")
        table = "".join(f"{k}\t{v}\n" for k, v in nunn.HABITS.items())
        if own[-1] != table:
            bad += 1
            print("selfhost/habits.nn is not the same table as interpreter/habits.txt")
    print(f"{len(pairs)} first mistakes, {len(nunn.HABITS)} hints: {bad} wrong")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
