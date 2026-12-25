#!/usr/bin/env python3
"""Seconds five ordinary programs take as native programs: the median of five runs.

    python3 tests/speed/run.py            # build nunnc first
    python3 tests/speed/run.py words      # only that one
"""
import pathlib, statistics, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
NUNNC = HERE.parent.parent / "compiler" / "target" / "release" / "nunnc"
with tempfile.TemporaryDirectory() as tmp:
    for f in sorted(HERE.glob("*.nn")):
        if sys.argv[1:] and f.stem not in sys.argv[1:]:
            continue
        exe = pathlib.Path(tmp) / f.stem
        subprocess.run([str(NUNNC), "build", str(f), "-o", str(exe)], check=True)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
            times.append(time.perf_counter() - start)
        print(f"{f.stem:10} {statistics.median(times):7.3f} s   {out.strip()}")
