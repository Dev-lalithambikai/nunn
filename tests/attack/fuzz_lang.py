#!/usr/bin/env python3
"""Attack lab: fuzzes Nunn's own front ends and runtimes, looking for crashes, not for
differences (the compare_*.py scripts look for those).

A finding is anything a user program should never be able to cause:
  - a Python traceback from interpreter/nunn.py (an internal error instead of a Nunn message)
  - a Rust panic from nunnc (parse, check, run), or nunnc dying from a signal
  - a hang of the front end (parse or check taking longer than the time limit)
Mutated programs that loop forever while *running* are not findings (a program may loop).

    python3 tests/attack/fuzz_lang.py                  # 1500 mutants, seed 1
    python3 tests/attack/fuzz_lang.py --count 20000 --seed 7 --run

The programs are mutated aggressively: random characters and bytes, tokens spliced in from
other programs, extreme numbers and texts, deep nesting, very long lines, lines duplicated
and swapped. Mutants are only *run* (--run) inside a scratch folder, and never when they name
paths outside it, write, delete, or open sockets, so the fuzzer cannot damage the checkout.
Findings are written to tests/attack/findings/ as small programs that reproduce them.
"""
import argparse, os, pathlib, random, re, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNN = ROOT / "interpreter" / "nunn.py"
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
FINDINGS = ROOT / "tests" / "attack" / "findings"
sys.path.insert(0, str(ROOT / "interpreter"))
import nunn  # noqa: E402

TOKEN_RE = re.compile(r'"[^"\n]*"|[A-Za-z_]\w*|\d+(?:\.\d+)?|\S')
EXTREME_NUMBERS = ["0", "1", "9223372036854775807", "9223372036854775808", "99999999999999999999999",
                   "1.7976931348623157e308", "0.0", "1_000_000_000_000", "4294967296", "18446744073709551615",
                   "1e400", "0.000000000000000000001"]
EXTREME_TEXTS = ['""', '"' + "a" * 5000 + '"', '"\\u0000"', '"\\"', '"நன்றி"', '"\U0001F600"', '"\\n\\t\\r"',
                 '"%s%s%n"', '"{}"', '"‮"', '"́"']
NESTING = ["(" * 300 + "1" + ")" * 300, "[" * 300 + "]" * 300, "{" * 200 + "}" * 200,
           "-" * 500 + "1", "not " * 500 + "true", "1" + " + 1" * 3000,
           "fn f() { " * 100 + "}" * 100]
UNSAFE_TO_RUN = re.compile(r'\.\./|"/|delete\s*\(|write\s*\(|listen\s*\(|connect\s*\(|sleep\s*\(|'
                           r'accept\s*\(|import|read\s*\(|vectors\s*\(|files\s*\(|folders\s*\(')

def programs():
    files = (sorted(ROOT.glob("examples/**/*.nn")) + sorted(ROOT.glob("tests/cases/*.nn"))
             + sorted(ROOT.glob("aios/*_test.nn")) + sorted(ROOT.glob("quantum/*_test.nn")))
    return [(p, p.read_text(encoding="utf-8")) for p in files if not p.name.startswith(".")]

def mutate(src, vocab, rng):
    """One to four mutations of one program."""
    for _ in range(rng.randint(1, 4)):
        if not src: src = "let x = 1\n"
        i = rng.randrange(len(src) + 1)
        kind = rng.randrange(11)
        if kind == 0:     # a random character, any plane
            c = rng.choice(["\x00", "\x7f", "﻿", "​", "\U0010FFFF", "²", "√", "∑", "·", "\r", "\\"]
                           + [chr(rng.randrange(32, 0x3000))])
            src = src[:i] + c + src[i:]
        elif kind == 1:   # delete a stretch
            src = src[:i] + src[i + rng.randint(1, 40):]
        elif kind == 2:   # splice in tokens from anywhere
            src = src[:i] + " " + " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 6))) + " " + src[i:]
        elif kind == 3:   # extreme number
            nums = [m for m in re.finditer(r"\b\d+(?:\.\d+)?\b", src)]
            if nums:
                m = rng.choice(nums)
                src = src[:m.start()] + rng.choice(EXTREME_NUMBERS) + src[m.end():]
        elif kind == 4:   # extreme text
            strs = list(re.finditer(r'"[^"\n]*"', src))
            if strs:
                m = rng.choice(strs)
                src = src[:m.start()] + rng.choice(EXTREME_TEXTS) + src[m.end():]
        elif kind == 5:   # deep nesting or long expression
            src = src[:i] + rng.choice(NESTING) + src[i:]
        elif kind == 6:   # duplicate a line
            lines = src.split("\n")
            k = rng.randrange(len(lines))
            lines.insert(k, lines[k])
            src = "\n".join(lines)
        elif kind == 7:   # swap two lines
            lines = src.split("\n")
            a, b = rng.randrange(len(lines)), rng.randrange(len(lines))
            lines[a], lines[b] = lines[b], lines[a]
            src = "\n".join(lines)
        elif kind == 8:   # a statement from another program
            src = src[:i] + "\n" + rng.choice(vocab_lines) + "\n" + src[i:]
        elif kind == 9:   # change an operator
            ops = list(re.finditer(r"[-+*/%<>=^·]", src))
            if ops:
                m = rng.choice(ops)
                src = src[:m.start()] + rng.choice(["+", "-", "*", "/", "%", "^", "·", "==", "<", "..", "**", "÷", "×"]) + src[m.end():]
        else:             # cut the file short
            src = src[:i]
    return src

def python_front(src):
    """Lex and parse in this process. None = fine (a program or a Nunn error)."""
    try:
        nunn.Parser(nunn.lex(src)).program()
    except nunn.NunnError:
        pass
    except RecursionError:
        return "RecursionError in the parser (no Nunn message)"
    except Exception as e:  # noqa: BLE001 - any other exception is the finding
        return f"{type(e).__name__}: {e}"
    return None

def sub(cmd, cwd, timeout):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")

def finding_in(code, out, who):
    if code is None:
        return None
    if "Traceback (most recent call last)" in out:
        return f"{who}: Python traceback: " + out.strip().splitlines()[-1][:200]
    if "panicked at" in out or code == 101:
        line = next((l for l in out.splitlines() if "panicked" in l), out.strip()[-200:])
        return f"{who}: Rust panic: {line[:200]}"
    if code < 0:
        return f"{who}: killed by signal {-code}"
    return None

def main():
    global vocab_lines
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", action="store_true", help="also run the mutants (interpreter and nunnc run)")
    ap.add_argument("--time", type=float, default=0, help="stop after this many seconds")
    a = ap.parse_args()
    if not NUNNC.exists():
        sys.exit("build the compiler first: cd compiler && cargo build --release")
    rng = random.Random(a.seed)
    progs = programs()
    vocab = sorted({t for _, s in progs for t in TOKEN_RE.findall(s)})
    vocab_lines = [l.strip() for _, s in progs for l in s.splitlines() if l.strip() and not l.strip().startswith("//")]
    found = {}
    start = time.time()
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        shutil.copytree(ROOT / "tests" / "cases" / "data", tmp / "data")
        probe = tmp / "probe.nn"
        for n in range(1, a.count + 1):
            if a.time and time.time() - start > a.time:
                break
            path, base = rng.choice(progs)
            src = mutate(base, vocab, rng)
            problems = []
            p = python_front(src)
            if p: problems.append("nunn.py parse: " + p)
            probe.write_text(src, encoding="utf-8")
            for mode in ("parse", "check"):
                t0 = time.time()
                code, out = sub([str(NUNNC), mode, str(probe)], tmp, 20)
                if code is None:
                    problems.append(f"nunnc {mode}: front end hung for 20 s")
                f = finding_in(code, out, f"nunnc {mode}")
                if f: problems.append(f)
            if a.run and not UNSAFE_TO_RUN.search(src):
                code, out = sub([sys.executable, str(NUNN), str(probe)], tmp, 10)
                f = finding_in(code, out, "nunn.py run")
                if f: problems.append(f)
                code, out = sub([str(NUNNC), "run", str(probe)], tmp, 10)
                f = finding_in(code, out, "nunnc run")
                if f: problems.append(f)
            for prob in problems:
                key = re.sub(r"\d+", "N", prob)[:120]
                if key not in found:
                    found[key] = (prob, src, path)
                    print(f"FINDING {len(found)}: {prob}  (from {path.relative_to(ROOT)})", flush=True)
    if found:
        FINDINGS.mkdir(parents=True, exist_ok=True)
        for k, (prob, src, path) in enumerate(found.values(), 1):
            (FINDINGS / f"lang_{a.seed}_{k}.nn").write_text(f"// {prob}\n// from {path.relative_to(ROOT)}\n{src}",
                                                         encoding="utf-8")
    print(f"{n} mutants, {len(found)} distinct findings, {time.time() - start:.0f} s")
    sys.exit(1 if found else 0)

vocab_lines = []
if __name__ == "__main__":
    # as interpreter/nunn.py does: room for code nested MAX_NEST levels deep
    import threading
    sys.setrecursionlimit(20000)
    threading.stack_size(512 * 1024 * 1024)
    status = [0]
    def _main():
        try:
            main()
        except SystemExit as e:
            status[0] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    t = threading.Thread(target=_main)
    t.start(); t.join()
    sys.exit(status[0])
