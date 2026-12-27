#!/usr/bin/env python3
"""Plants mistakes (planted.py, planted_heap.py) in a copy of the kernel's code, one at a time, and sees that the
tests catch each of them: tests that never fail say nothing.

    python3 kernel/tests/mistakes.py          # all of them
    python3 kernel/tests/mistakes.py shared   # those with "shared" in their name

It fails when no test notices a mistake, and also when the text to change is no longer
there exactly once: whoever changes that code changes the mistake with it. A test has noticed it
when it says so or crashes by itself. One that was stopped from outside (no memory left, too much
time) says nothing about the mistake, so that is a failure too."""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from planted import MISTAKES, PAGES
from planted_heap import MORE

HERE = Path(__file__).resolve().parent.parent
NUNNC = os.environ.get("NUNNC", str(HERE.parent / "compiler" / "target" / "release" / "nunnc"))
# the longest first: nothing waits for it at the end
TESTS = [(name, ["sh", "tests/%s.sh" % script, name]) for script, names in (
    ("fast", "states asking steps petals secrets lives_on finding bytes cleaning limit search heap ticks promises damage above trap"),
    ("core", "loader_test core_test multiboot_test messages_test tasks_test ends_test gate_test")) for name in names.split()]
# what the shell answers when a program ended by its own fault
CRASHES = [128 + s for s in (signal.SIGILL, signal.SIGTRAP, signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGSEGV)]


def caught_by(mistake, tests):
    """What noticed it, or None; raises when it cannot be planted, or a test gave no answer."""
    _, name, file, old, new = mistake
    with tempfile.TemporaryDirectory() as there:
        copy = Path(there) / "kernel"
        shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("out"))
        text = (copy / file).read_text()
        if text.count(old) != 1:
            raise ValueError("its text is in %s %d times, not once" % (file, text.count(old)))
        (copy / file).write_text(text.replace(old, new))
        for test, command in tests:
            try:
                run = subprocess.run(command, cwd=copy, env={**os.environ, "NUNNC": NUNNC},
                                     capture_output=True, text=True, timeout=900)     # states: 3 to 5 minutes
            except subprocess.TimeoutExpired:
                raise ValueError(test + " was stopped after 15 minutes")
            if run.returncode != 0:
                said = re.findall(r"^FAILED.*|^stopped at line.*", run.stdout, re.M)
                if not (copy / "out" / test).exists():
                    raise ValueError("it does not build: " + (run.stdout + run.stderr)[-300:])
                if not said and run.returncode not in CRASHES:
                    raise ValueError("%s was stopped from outside: status %d" % (test, run.returncode))
                return "%s: %s" % (test, said[0] if said else "it crashed")
    return None


def attempt(job):
    try:
        who = caught_by(*job)
    except ValueError as problem:
        return False, str(problem)
    return who is not None, who or "no test noticed it"


def main():
    chosen = [m for m in MISTAKES + MORE if " ".join(sys.argv[1:]) in m[1]]
    # no mistake at all, each test by itself: every one must pass, or what follows means nothing
    jobs = [(("", "nothing is wrong", PAGES, "let FREE = 16", "let FREE = 16"), [test]) for test in TESTS]
    # a mistake: the test that is meant for it, and all the others only when that notices nothing
    jobs += [(m, sorted(TESTS, key=lambda test: test[0] != m[0])) for m in chosen]
    began, caught, elsewhere, clean = time.time(), 0, 0, True
    for (mistake, tests), (ok, text) in zip(jobs, ThreadPoolExecutor(os.cpu_count()).map(attempt, jobs)):
        if mistake[0] == "":
            good = text == "no test noticed it"
            clean = clean and good
            print("ok     without a mistake: " + tests[0][0] if good else "FAILED without a mistake: " + text, flush=True)
        else:
            caught += ok
            elsewhere += ok and not text.startswith(mistake[0] + ":")
            print("%s %s\n         %s" % ("caught" if ok else "FAILED", mistake[1], text), flush=True)
    print("mistakes: %d planted, %d caught, %d of them not by the test meant for it, %d seconds"
          % (len(chosen), caught, elsewhere, time.time() - began))
    return 0 if clean and chosen and caught == len(chosen) else 1


if __name__ == "__main__":
    sys.exit(main())
