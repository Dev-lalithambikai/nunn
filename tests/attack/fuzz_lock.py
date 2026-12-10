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

    python3 tests/attack/fuzz_lock.py
"""
import os, pathlib, subprocess, sys, tempfile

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
        print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
