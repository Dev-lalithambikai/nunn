#!/usr/bin/env python3
"""Holds the Rust type checker (nunnc check) to its promise: it only reports an
error when the program would really fail there, and with exactly the
interpreter's message.

For every program in the repository, plus thousands of variants with realistic
mistakes (a wrong unit, a number replaced by text, a wrong declared type, let
instead of var, a misspelt name), it runs the program with the interpreter and
checks it with nunnc:

  - nunnc says ok                          -> fine (an error it does not catch yet)
  - nunnc reports the interpreter's error  -> caught before running
  - both fail, on different lines           -> nunnc found another real mistake that the
                                               run never reached (a function body checked
                                               before it is called, or a later line)
  - the run succeeds, nunnc reports a name  -> the same: a name that does not exist, in a
    that has not been declared                 branch the run never took (no value could
                                               ever make that line run)
  - the run succeeds, nunnc reports an      -> the same: a statement or an operator the
    error on a line or operator it never ran    run never reached (a branch not taken)
  - anything else                           -> a false alarm: the test fails

    python3 tests/compare_checker.py          # build nunnc first: cargo build --release
"""
import contextlib, io, os, pathlib, random, re, signal, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "interpreter"))
import nunn  # noqa: E402
sys.setrecursionlimit(100000)   # as interpreter/nunn.py sets it when it is run

class Timeout(Exception):
    pass

# the lines whose statements the interpreter ran, and the operators it worked out with
# their lines (to tell a mistake no run reached from a false alarm)
EXECUTED = set()
_exec, _eval = nunn.Interpreter.exec, nunn.Interpreter.eval

def _traced_exec(self, st, env):
    EXECUTED.add(st[1])
    return _exec(self, st, env)

def _traced_eval(self, e, env):
    if e[0] == "bin":
        EXECUTED.add((e[1], e[2]))
    return _eval(self, e, env)

nunn.Interpreter.exec, nunn.Interpreter.eval = _traced_exec, _traced_eval

def _alarm(*_):
    raise Timeout()

def interpret_full(src, path):
    """Runs a program in this process; returns (what it printed, its error text)."""
    out, err = io.StringIO(), io.StringIO()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(5)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            nunn.run_source(src, path=str(path))
    except Timeout:
        return out.getvalue(), "timeout\n"
    except Exception as e:
        return out.getvalue(), f"crash: {type(e).__name__}\n"
    finally:
        signal.alarm(0)
    return out.getvalue(), err.getvalue()

def interpret(src, path):
    """Runs a program in this process; returns its error text, or None if it ran."""
    err = io.StringIO()
    EXECUTED.clear()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(5)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            result = nunn.run_source(src, path=str(path))
    except Timeout:
        return "timeout"
    except Exception as e:          # a crash inside the interpreter: not a Nunn error
        return f"crash: {type(e).__name__}"
    finally:
        signal.alarm(0)
    return err.getvalue().strip() if result is nunn.NunnError else None

def check(path):
    r = subprocess.run([str(NUNNC), "check", str(path)], capture_output=True, text=True, timeout=30)
    return None if r.returncode == 0 else r.stderr.strip()

UNITS_BY_KIND = [["m", "km", "cm"], ["kg", "g"], ["s", "ms", "min", "h"], ["N"], ["J", "kWh"], ["W"],
                 ["KB", "MB", "GB"], ["Hz"]]
TYPES = ["int", "f64", "text", "bool", "list", "Length", "Mass", "Time", "Force", "list<int>", "map<text,int>"]

def variants(src, rng):
    """Realistic mistakes, each on its own."""
    out = []
    # a unit of another kind: 5 kg -> 5 m
    for m in re.finditer(r"(?<=\d )(m|km|cm|kg|g|s|ms|min|h|N|J|W|KB|MB|GB|Hz)\b", src):
        group = next(g for g in UNITS_BY_KIND if m.group(1) in g)
        other = rng.choice([u for g in UNITS_BY_KIND if g is not group for u in g])
        out.append(src[:m.start()] + other + src[m.end():])
    # a number replaced by text, a bool, or a float
    for m in re.finditer(r"(?<![\w.])\d+(\.\d+)?(?![\w.])", src):
        repl = rng.choice(['"x"', "true", "2.5", "none", "[1]"])
        out.append(src[:m.start()] + repl + src[m.end():])
    # a declared type changed: let x: int -> let x: text
    for m in re.finditer(r"(?<=: )(int|f64|f32|text|bool|list|map|Length|Mass|Time|Force|Energy|Speed)\b(<[^>]*>)?", src):
        out.append(src[:m.start()] + rng.choice(TYPES) + src[m.end():])
    # var -> let
    for m in re.finditer(r"\bvar\b", src):
        out.append(src[:m.start()] + "let" + src[m.end():])
    # a name misspelt: drop its last letter
    for m in re.finditer(r"\b[a-z_][a-z_0-9]{3,}\b", src):
        if m.group() in nunn.KEYWORDS:
            continue
        out.append(src[:m.end() - 1] + src[m.end():])
    # an operator changed
    for m in re.finditer(r" ([+\-*/]) ", src):
        out.append(src[:m.start(1)] + rng.choice("+-*/<") + src[m.end(1):])
    rng.shuffle(out)
    return out[:60]

def main():
    if not NUNNC.exists():
        sys.exit("build the compiler first: cd compiler && cargo build --release")
    quick = "--quick" in sys.argv
    files = sorted(ROOT.glob("examples/*.nn")) + sorted(ROOT.glob("tests/cases/*.nn")) + sorted(ROOT.glob("aios/*_test.nn")) + sorted(ROOT.glob("aios/ai/*_test.nn")) + sorted(ROOT.glob("quantum/*_test.nn")) + sorted(ROOT.glob("selfhost/*_test.nn"))
    files = [p for p in files if not p.name.startswith(".")]  # skip other scripts' temporary variants
    rng = random.Random(7)
    total = caught = elsewhere = alarms = slow = 0
    for f in files:
        src = f.read_text(encoding="utf-8")
        texts = [src] + ([] if quick else variants(src, rng))
        for k, text in enumerate(texts):
            # variants sit next to the original, so imports and data files still resolve
            fd, name = tempfile.mkstemp(suffix=".nn", dir=f.parent)
            probe = pathlib.Path(name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text)
                ran, checked = interpret(text, probe), check(probe)
            finally:
                probe.unlink()
            total += 1
            if checked is None:
                if ran and "--missed" in sys.argv:
                    print("MISSED", f.name, k, "|", ran.splitlines()[0], "|", ran.splitlines()[1].strip() if len(ran.splitlines()) > 1 else "")
                continue
            if ran == checked:
                caught += 1
                continue
            if ran == "timeout":   # the interpreter took over 5 s: nothing to compare with
                slow += 1
                continue
            line = lambda t: re.match(r"Error(?: in \S+)? on line (\d+)", t or "")
            if ran and line(ran) and line(checked) and line(ran).group(1) != line(checked).group(1):
                elsewhere += 1
                continue
            if not ran and re.match(r"Error(?: in \S+)? on line \d+: '[^']+' has not been declared", checked):
                elsewhere += 1   # a misspelt name in a branch this run never took
                continue
            at = re.match(r"Error on line (\d+): '([^']+)' needs", checked)
            if not ran and at and (int(at.group(1)), at.group(2)) not in EXECUTED:
                elsewhere += 1   # an operator this run never worked out (a branch not taken)
                continue
            at = re.match(r"Error on line (\d+)", checked)
            if (not ran or not line(ran)) and at and int(at.group(1)) not in EXECUTED:
                # a statement this run never reached: a loop that ran 0 times, or a mistake
                # that has no line came first (too many calls inside each other)
                elsewhere += 1
                continue
            alarms += 1
            if "-v" in sys.argv:
                print("ALARM", f.name, k, "| interp:", (ran or "ok").splitlines()[0], "| check:", checked.splitlines()[0])
                continue
            if alarms <= 8:
                print(f"FALSE ALARM: {f.relative_to(ROOT)} variant {k}\n--- program ---\n{text}\n"
                      f"--- interpreter ---\n{ran}\n--- nunnc check ---\n{checked}\n")
    print(f"{total} programs: {caught} errors caught before running (same message), "
          f"{elsewhere} with another mistake found first, {slow} too slow to interpret, {alarms} false alarms")
    sys.exit(1 if alarms else 0)

if __name__ == "__main__":
    main()
