#!/usr/bin/env python3
"""Attack lab: timing. Is the Lotus cryptography constant time when compiled?

For each operation, a native program runs it many times on inputs of one of two classes
(for example an all-zero key against an all-ones key, or a forged tag that is wrong in its
first byte against one that is right), and the two classes are timed in random order, as
dudect does (Reparaz, Balasch and Verbauwhede, "Dude, is my code constant time?", 2017).
Welch's t-test on the two sets of times: |t| above 5 means the time depends on the secret.

A deliberately leaky comparison (one that stops at the first different byte) is included
as a positive control: the test must find it, or the measurement is too noisy to trust.

The interpreter is not constant time (Python's small whole numbers are shared objects), so
only compiled programs are measured; constant time is a property of the native code.

    python3 tests/attack/timing.py            # about a minute
    python3 tests/attack/timing.py --runs 400 --reps 20
"""
import argparse, math, os, pathlib, random, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LOTUS = ROOT / "aios" / "lotus"

DRIVER = r"""
import bytes as by
import sha2
import chacha as cc
import aes
import owner
import duress

// the leaky comparison: stops at the first difference (the positive control)
fn leaky_same(a: list, b: list) -> bool {
    for i in 0..len(a) - 1 {
        if a[i] != b[i] { return false }
    }
    return true
}

fn filled(n: int, v: int) -> list {
    var out = []
    for i in 1..n { push(out, v) }
    return out
}

let a = args()
let op = a[0]
let cls = int(a[1])
let reps = int(a[2])
var v = 0
if cls == 1 { v = 255 }
var sink = 0
let base = filled(4096, 7)
var other = base
if cls == 0 { other[0] = 8 }
let msg = filled(64, 1)
// Owner Gate codes: wrong in the first digit or in the last (a right one is told apart
// anyway; what must not show is how much of a guess was right). PIN tags: wrong in the
// first place, or right
var code_given = "12345679"
if cls == 0 { code_given = "92345678" }
let tag = filled(32, 9)
var tag_given = filled(32, 9)
if cls == 0 { tag_given[0] = 10 }
for r in 1..reps {
    if op == "same" {
        if by.same(base, other) { sink = sink + 1 }
    } else if op == "code" {
        if owner.same_code(code_given, "12345678") { sink = sink + 1 }
    } else if op == "pin" {
        if duress.same(tag_given, tag) { sink = sink + 1 }
    } else if op == "leaky" {
        if leaky_same(base, other) { sink = sink + 1 }
    } else if op == "poly1305" {
        sink = sink + cc.poly1305(filled(32, v), msg)[0]
    } else if op == "chacha20" {
        sink = sink + cc.block(filled(32, v), 1, filled(12, 0))[0]
    } else if op == "aes" {
        sink = sink + aes.encrypt_block(filled(32, v), filled(16, 0))[0]
    } else if op == "ghash" {
        sink = sink + aes.gf128_mul(filled(16, v), filled(16, 3))[0]
    } else if op == "hmac" {
        sink = sink + sha2.hmac("sha512", filled(32, v), msg)[0]
    }
}
print(sink)
"""

OPS = {"same": 300, "code": 3000, "pin": 3000, "leaky": 300, "poly1305": 200, "chacha20": 100, "aes": 10, "ghash": 100, "hmac": 50}

def welch(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    vx = sum((a - mx) ** 2 for a in x) / (len(x) - 1)
    vy = sum((a - my) ** 2 for a in y) / (len(y) - 1)
    return (mx - my) / math.sqrt(vx / len(x) + vy / len(y) or 1e-30), mx, my

def trimmed(xs, keep=0.9):
    """Drop the slowest runs (other programs, page faults): dudect crops them too."""
    xs = sorted(xs)
    return xs[:max(2, int(len(xs) * keep))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100, help="timed runs of each class per operation")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the repetitions inside each run")
    ap.add_argument("--limit", type=float, default=5.0, help="|t| above this is a leak")
    a = ap.parse_args()
    driver = LOTUS / ".timing_driver.nn"
    driver.write_text(DRIVER, encoding="utf-8")
    exe = pathlib.Path(tempfile.mkdtemp()) / "timing"
    try:
        b = subprocess.run([str(NUNNC), "build", str(driver), "-o", str(exe)], capture_output=True, text=True)
        if b.returncode:
            sys.exit("could not build the timing driver:\n" + b.stderr)
    finally:
        driver.unlink()
    rng = random.Random(1)
    bad = 0
    def measure(op, reps, runs):
        times = {0: [], 1: []}
        order = [0, 1] * runs
        rng.shuffle(order)
        for cls in order:
            t0 = time.perf_counter_ns()
            subprocess.run([str(exe), op, str(cls), str(reps)], capture_output=True, check=True)
            times[cls].append(time.perf_counter_ns() - t0)
        return welch(trimmed(times[0]), trimmed(times[1]))
    for op, reps in OPS.items():
        reps = max(1, int(reps * a.scale))
        t, m0, m1 = measure(op, reps, a.runs)
        if abs(t) > a.limit and op != "leaky":
            # the two classes also start a little differently, once a run: a real leak is in
            # every repetition, so with ten times as many it shows more, and the start less
            t, m0, m1 = measure(op, 10 * reps, a.runs)
        leak = abs(t) > a.limit
        want_leak = op == "leaky"
        verdict = ("found (as it must)" if leak else "NOT FOUND: measurement too noisy") if want_leak else \
                  ("LEAKS" if leak else "constant time")
        if leak != want_leak:
            bad += 1
        print(f"{op:9} t = {t:7.2f}   class 0 {m0 / 1e6:8.3f} ms   class 1 {m1 / 1e6:8.3f} ms   {verdict}", flush=True)
    print(f"{len(OPS)} operations timed, {bad} problems")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
