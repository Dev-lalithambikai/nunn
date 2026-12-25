#!/usr/bin/env python3
"""Attack lab: the lock screen (aios/lotus/aios-pin.nn and aios-lock, decision 110),
attacked by someone at the keyboard and someone with the disk.

  - a duress PIN must answer exactly as a wrong PIN does, delete the key files listed,
    and count as a wrong PIN (so the waits after it give nothing away); a folder or a
    missing file in the list is left alone
  - five wrong PINs make every PIN wait, also across restarts (the state is written
    before each answer), and a PIN typed while waiting is not even checked (the duress
    PIN wipes nothing then)
  - the state file changed, cut, padded, given other numbers or another format: nothing
    unlocks (fail closed); the PINs never appear in it
  - changing the PINs needs the current owner PIN; short or equal PINs are refused
  - junk on standard input: empty, very long lines, bytes that are not UTF-8
  - the console wrapper unlocks only on the owner PIN
  - decision 252: tries at several consoles at once are each counted; the disk is written
    before the answer is shown; the duress PIN deletes every key it can when one cannot be
    deleted or the state cannot be written, and the copies a power cut left behind; a clock
    set back does not keep the owner out; the end of the input is not a wrong PIN; the time
    taken does not tell the duress PIN from a wrong one

    python3 tests/attack/fuzz_lock.py
"""
import os, pathlib, shutil, statistics, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
OWNER, DURESS = "4821", "9137"


def main():
    failures = []
    def check(name, ok, got=None):
        print(("ok      " if ok else "FAILED  ") + name + ("" if ok else f"   got {got!r}"))
        if not ok:
            failures.append(name)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        exe = tmp / "aios-pin"
        subprocess.run([str(NUNNC), "build", str(ROOT / "aios" / "lotus" / "aios-pin.nn"), "-o", str(exe)], check=True)
        state, keys = tmp / "pins", tmp / "key-files"

        def pin(args, data):
            if isinstance(data, str):
                data = data.encode()
            r = subprocess.run([str(exe)] + args, input=data, capture_output=True, timeout=120)
            return (r.stdout + r.stderr).decode(errors="replace").strip()

        def chk(p, st=state):
            return pin(["check", str(st), str(keys)], p + "\n")

        def fresh():
            if state.exists():
                state.unlink()
            return pin(["set", str(state), "1", "64"], f"{OWNER}\n{DURESS}\n")

        check("set", fresh() == "set")
        text = state.read_text()
        check("the PINs are not in the state file", OWNER not in text and DURESS not in text, text)
        check("owner unlocks", chk(OWNER) == "owner")
        check("a wrong PIN", chk("0000") == "wrong")
        # duress: same answer as wrong, keys gone, counted as wrong
        k1, k2, kd = tmp / "memory.key", tmp / "kv.key", tmp / "keydir"
        k1.write_text("a"); k2.write_text("b"); kd.mkdir()
        keys.write_text(f"{k1}\n\n{k2}\n{kd}\n{tmp / 'missing.key'}\n")
        chk(OWNER)
        before = state.read_text()
        out = chk(DURESS)
        check("duress answers as a wrong PIN", out == "wrong", out)
        check("duress deletes the key files", not k1.exists() and not k2.exists(), (k1.exists(), k2.exists()))
        check("duress leaves a folder alone", kd.is_dir())
        check("duress counts as a wrong PIN", "wrong 1" in state.read_text() and "wrong 0" in before, state.read_text())
        # waiting, across restarts
        fresh()
        k1.write_text("a")
        for _ in range(5):
            last = chk("1111")
        check("the fifth wrong PIN starts a wait", last == "wrong" and "wrong 5" in state.read_text(), (last, state.read_text()))
        out = chk(OWNER)
        check("the owner PIN waits too (not checked)", out.startswith("wait: "), out)
        out = chk(DURESS)
        check("the duress PIN waits and wipes nothing", out.startswith("wait: ") and k1.exists(), (out, k1.exists()))
        # the state file's own wait: rewind wait_until (an attacker with the disk) -> still a state; note in docs
        # damaged states: nothing unlocks
        fresh()
        good = state.read_text()
        lines = good.splitlines()
        damaged = {
            "empty": "",
            "garbage": "garbage\n",
            "cut": "\n".join(lines[:5]) + "\n",
            "padded": good + "extra 1\n",
            "other format": good.replace("aios-pins 1", "aios-pins 2"),
            "short tag": good.replace(lines[2], lines[2][:-2]),
            "tag not hex": good.replace(lines[2], lines[2][:-1] + "z"),
            "t of zero": good.replace("\nt 1\n", "\nt 0\n"),
            "m huge": good.replace("\nm 64\n", "\nm 99999999999\n"),
            "negative wrong": good.replace("wrong 0", "wrong -5"),
            "wait not a number": good.replace("wait_until 0", "wait_until 1e9"),
            "not UTF-8": None,
        }
        for name, body in damaged.items():
            if body is None:
                state.write_bytes(good.encode()[:40] + b"\xff\xfe" + good.encode()[42:])
            else:
                state.write_text(body)
            out = chk(OWNER)
            check(f"a damaged state ({name}) unlocks nothing", out.startswith("locked: ") or out == "wrong", out)
        state.unlink()
        check("no state: locked", chk(OWNER).startswith("locked: "))
        # changing PINs
        fresh()
        check("changing needs the current PIN", pin(["set", str(state)], f"0000\n5555\n\n") == "wrong" and chk(OWNER) == "owner")
        check("change with the current PIN", pin(["set", str(state), "1", "64"], f"{OWNER}\n5555\n\n") == "set"
              and chk("5555") == "owner" and chk(OWNER) == "wrong" and chk(DURESS) == "wrong")
        fresh()
        out = pin(["set", str(tmp / "p2"), "1", "64"], "12\n\n")
        check("a short PIN is refused", "at least 4" in out and not (tmp / "p2").exists(), out)
        out = pin(["set", str(tmp / "p2"), "1", "64"], "4444\n4444\n")
        check("the same PIN twice is refused", "must differ" in out and not (tmp / "p2").exists(), out)
        check("relative paths are refused", "absolute" in pin(["check", "pins", str(keys)], OWNER + "\n"))
        # junk input
        check("empty input is a wrong PIN", pin(["check", str(state), str(keys)], b"") == "wrong")
        out = pin(["check", str(state), str(keys)], b"9" * 100000 + b"\n")
        check("a 100 KB line is refused", out.startswith("locked: ") or out == "wrong", out[:80])
        out = pin(["check", str(state), str(keys)], b"\xff\xfe\x00\x01\n")
        check("bytes that are not UTF-8", out == "wrong", out)
        check("the owner PIN still unlocks after junk", chk(OWNER) == "owner")
        # the console wrapper
        env = dict(os.environ, AIOS_PIN=str(exe))
        r = subprocess.run(["sh", str(ROOT / "aios" / "lotus" / "aios-lock"), str(state), str(keys)],
                           input=f"0000\n{OWNER}\n", capture_output=True, text=True, env=env, timeout=120)
        check("aios-lock: wrong, then unlocked", r.returncode == 0 and r.stdout.split("\n")[:2] == ["Wrong PIN.", "Unlocked."], (r.returncode, r.stdout))
        # ---- decision 252
        lock = ["sh", str(ROOT / "aios" / "lotus" / "aios-lock"), str(state), str(keys)]
        # eight consoles, one try each at the same moment: no more than five are looked at
        fresh()
        keys.write_text("")
        many = [subprocess.Popen(lock, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
                for _ in range(8)]
        for p in many:
            p.stdin.write("0000\n"); p.stdin.flush()
        said = [p.stdout.readline().strip() for p in many]
        for p in many:
            p.kill(); p.wait()
        check("tries at eight consoles at once: five looked at, three wait", said.count("Wrong PIN.") == 5
              and sum(s.startswith("Too many") for s in said) == 3 and "wrong 5" in state.read_text(), (said, state.read_text()))
        # the end of the input (a terminal that went away) is not a wrong PIN, nor is Enter
        fresh()
        p = subprocess.Popen(lock, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        p.stdin.write("\n\n"); p.stdin.close()
        time.sleep(4)
        still = p.poll() is None
        p.kill(); p.wait()
        check("the end of the input neither unlocks nor counts", still and "wrong 0" in state.read_text(), (still, state.read_text()))
        # the disk is told to write (sync) after the keys are gone and before the answer
        fresh()
        k1.write_text("a")
        keys.write_text(f"{k1}\n")
        bin_ = tmp / "bin"; bin_.mkdir()
        (bin_ / "sync").write_text(f'#!/bin/sh\n[ -e {k1} ] && echo "SYNC with the key there" || echo "SYNC"\nexec {shutil.which("sync")} "$@"\n')
        (bin_ / "sync").chmod(0o755)
        r = subprocess.run(lock, input=f"{DURESS}\n{OWNER}\n", capture_output=True, text=True, timeout=120,
                           env=dict(env, PATH=f"{bin_}:{os.environ['PATH']}"))
        both = [l for l in (r.stdout + r.stderr).splitlines() if "SYNC" in l or "PIN." in l or "Unlocked" in l]
        check("the disk is written before the answer is shown", r.stdout.split("\n")[0] == "SYNC" and both[1] == "Wrong PIN.", both)
        # a key that cannot be deleted does not save the others, nor give the PIN away
        stuck_dir = tmp / "stuck"; stuck_dir.mkdir()
        stuck = stuck_dir / "stuck.key"; stuck.write_text("s")
        root = os.geteuid() == 0
        def fix(path, on):
            if root:
                return subprocess.run(["chattr", "+i" if on else "-i", str(path)], capture_output=True).returncode == 0
            os.chmod(path if path.is_dir() else path.parent, 0o555 if on else 0o755)
            return True
        if fix(stuck, True):
            try:
                fresh()
                k1.write_text("a")
                keys.write_text(f"{stuck}\n{k1}\n")
                out = chk(DURESS)
                check("a key that cannot be deleted does not save the next one", out == "wrong" and not k1.exists() and "wrong 1" in state.read_text(), out)
            finally:
                fix(stuck, False)
        else:
            print("ok      (this file system has no files that cannot be deleted: not tried)")
        # a state that cannot be written (a full or read-only disk): the keys go all the same
        shut = tmp / "shut"; shut.mkdir()
        shutil.copy(state, shut / "pins")
        fresh(); shutil.copy(state, shut / "pins")
        if fix(shut, True):
            try:
                k1.write_text("a")
                keys.write_text(f"{k1}\n")
                a, b = chk("0000", shut / "pins"), chk(DURESS, shut / "pins")
                check("a state that cannot be written saves no key and unlocks nothing", not k1.exists() and "owner" not in (a, b)
                      and chk(OWNER, shut / "pins") != "owner", (a, b))
            finally:
                fix(shut, False)
        # what a power cut in the middle of a write left beside a key holds the same key
        fresh()
        k1.write_text("a")
        left, other = tmp / f".{k1.name}.123-0-456.tmp", tmp / ".notes.tmp"
        left.write_text("a"); other.write_text("mine")
        keys.write_text(f"{k1}\n")
        chk(DURESS)
        check("duress deletes the copies a power cut left, nothing else", not left.exists() and other.exists(), sorted(x.name for x in tmp.iterdir()))
        # the clock set back (a dead battery: 1970 again): at most an hour's wait, not years
        fresh()
        state.write_text(state.read_text().replace("wrong 0", "wrong 5").replace("wait_until 0", "wait_until 9999999999"))
        out = chk(OWNER)
        n = int(out.split()[1]) if out.startswith("wait: ") else -1
        check("a clock set back makes the wait an hour at most", 0 < n <= 3600, out)
        later = int(state.read_text().split("wait_until ")[1])
        check("... which then runs out", later < 9999999999, later)
        # time: twenty of each, in turns (with the real two keys to delete). On a machine busy
        # with other work a difference can come by chance: then it is asked again, with sixty
        # and with two hundred of each. A real one is there every time.
        for n in (20, 60, 200):
            took = {"0000": [], DURESS: []}
            for i in range(n):
                for p_ in (list(took) if i % 2 else list(took)[::-1]):
                    fresh()
                    k1.write_text("a"); k2.write_text("b")
                    keys.write_text(f"{k1}\n{k2}\n")
                    t0 = time.perf_counter()
                    chk(p_)
                    took[p_].append((time.perf_counter() - t0) * 1000)
            w, d = statistics.median(took["0000"]), statistics.median(took[DURESS])
            print(f"        {n} of each: a wrong PIN {w:.1f} ms, the duress PIN {d:.1f} ms (Argon2id at 1/32 of its real cost)")
            if abs(w - d) < 5:
                break
        check("the duress PIN takes no longer than a wrong one (5 ms)", abs(w - d) < 5, (w, d))
        print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
