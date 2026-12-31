#!/usr/bin/env python3
"""A while loop has no limit (decision 343): one of more than 10 million passes, where it was
stopped until 31 Dec 2026, gives the right answer from all three implementations, and a loop
without end still ends with Ctrl-C, at once and quietly.

    python3 tests/compare_loops.py        # NUNN_TARGET, NUNN_EXEC: another processor, as compare_native.py

The program selfhost/ compiles is the same assembly as nunnc's (compare_selfhost_asm.py)."""
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from native_target import BUILD, EXEC  # noqa: E402

NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")
INTERPRETER = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
PASSES = 10_000_019
LONG = f"""var i = 0
var s = 0
while i < {PASSES} {{
    i = i + 1
    if i % 7 == 0 {{ continue }}
    s = s + i % 7
}}
print(i, s)
"""
ENDLESS = {"working": 'print("go")\nvar i = 0\nwhile true { i = (i + 1) % 1000 }\n', "empty": 'print("go")\nwhile true { }\n',
           "asleep": 'print("go")\nwhile true { sleep(10 ms) }\n'}
bad = 0


def check(what, ok, got):
    global bad
    print(f"{'ok  ' if ok else 'BAD '} {what}" + ("" if ok else f": {got}"), flush=True)
    bad += not ok


with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)

    def ways(source):
        f = tmp / "loop.nn"
        f.write_text(source, encoding="utf-8")
        subprocess.run([NUNNC, "build", str(f), "-o", str(tmp / "loop")] + BUILD, check=True, stdout=subprocess.DEVNULL)
        return [("interpreted", INTERPRETER + [str(f)]), ("nunnc run", [NUNNC, "run", str(f)]), ("native", EXEC + [str(tmp / "loop")])]

    want = f"{PASSES} {sum(i % 7 for i in range(1, PASSES + 1))}\n"
    for what, cmd in ways(LONG):
        if what == "interpreted" and BUILD:
            continue             # (a minute, and the same for every processor)
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        check(f"{PASSES:,} passes, {what} ({time.time() - t:.1f} s)", (r.returncode, r.stdout, r.stderr) == (0, want, ""), r)
    for kind, source in ENDLESS.items():
        for what, cmd in ways(source):
            # (Python would keep the line until the program ends when nobody reads along)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            first = p.stdout.readline()       # printed before the loop, so it is there already
            time.sleep(0.3)
            p.send_signal(signal.SIGINT)
            try:
                out, err = p.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                out, err = p.communicate()
            check(f"Ctrl-C, a loop without end, {kind}, {what}", (first + out, err) == (b"go\n", b"") and p.returncode in (130, -signal.SIGINT),
                  (p.returncode, first + out, err[-300:]))
sys.exit(1 if bad else 0)
