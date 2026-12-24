#!/usr/bin/env python3
"""Attack lab: the agents' memory key under the owner's PIN (aios/ai/aios-key.nn, aios-lock,
service.watch_pin; decision 222), attacked by someone with the disk and by bad luck.

  - the locked key opens with the PIN alone; it holds neither the PIN nor the key; every
    changed, cut or padded file opens nothing, and is never written over by a new key
  - the open key is only ever written into RAM
  - a changed PIN opens the same key, the old PIN no longer does
  - the lock screen: the owner's PIN opens the memory, a wrong one does not; the duress PIN,
    also typed as the "current PIN" of --set, deletes both files and says "wrong"
  - the AI service: shut before the PIN, open after it, shut again when the open key goes;
    after a restart with the same key an app's notes are read again; notes that another key
    sealed, and notes the disk damaged, do not stop it (before decision 222 one such note
    stopped it for every app, again after each restart)

    python3 tests/attack/fuzz_memory_key.py
"""
import hashlib, hmac, os, pathlib, random, shutil, signal, socket, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC, AI = ROOT / "compiler" / "target" / "release" / "nunnc", ROOT / "aios" / "ai"
OWNER, DURESS = "4821 long phrase", "9137"
failures, done = [], 0

# what the service does to an app's notes, without a model that has to think of it
NOTES = """
import memory
import lotus.bytes as by
let a = args()
let key = by.from_hex(trim(read(a[1])))
var m = memory.open_memory(a[0] + "/" + memory.key_name(key), key)
if len(a) > 3 { m = memory.put(m, a[2], "work.md", "# work\\n\\n- " + a[3] + "\\n") }
print(m.root)
print(replace(memory.note(m, a[2], "work.md"), "\\n", "|"))
"""


def check(what, ok, got=""):
    global done
    done += 1
    if not ok:
        failures.append(what)
        print(f"FINDING: {what}: {str(got)[:300]}")


def app_key(master, app):
    """memory.key_of() with Python's own HMAC: HKDF-SHA-512, 32 bytes."""
    prk = hmac.new(b"aios-memory", bytes.fromhex(master.strip()), "sha512").digest()
    return hmac.new(prk, b"aios-memory-v1|" + app.encode() + b"\1", "sha512").digest()[:32]


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="aios-key-"))
    ram = pathlib.Path(tempfile.mkdtemp(prefix="aios-key-", dir="/dev/shm"))
    os.umask(0o077)
    rng = random.Random(222)
    proc = None
    try:
        (tmp / "lotus").mkdir()
        for f in [*AI.glob("*.nn")]:
            shutil.copy(f, tmp)
        for f in [*(ROOT / "aios" / "lotus").glob("*.nn")]:
            shutil.copy(f, tmp / "lotus")
        (tmp / "notes_tool.nn").write_text(NOTES)
        for src, exe in ((AI / "aios-key.nn", "key"), (AI / "aios-ai.nn", "ai"), (ROOT / "aios" / "lotus" / "aios-pin.nn", "pin"),
                         (tmp / "notes_tool.nn", "notes")):
            subprocess.run([str(NUNNC), "build", str(src), "-o", str(tmp / exe)], check=True)
        locked, opened = tmp / "memory.locked", ram / "memory.key"

        def key(args, pins):
            r = subprocess.run([str(tmp / "key"), *map(str, args)], input=pins if isinstance(pins, bytes) else pins.encode(), capture_output=True, timeout=120)
            return (r.stdout + r.stderr).decode(errors="replace").strip()

        # ---- the file
        t = time.time()
        check("the first PIN makes a key", key(["open", locked, opened], OWNER + "\n") == "new")
        print(f"info: a new key {time.time() - t:.1f} s (two Argon2id runs, t = 2, 1 MiB)")
        master = opened.read_text().strip()
        check("a key of 32 bytes", len(bytes.fromhex(master)) == 32)
        good = locked.read_text()
        check("the PIN or the key is in the locked file", OWNER not in good and master not in good and master[:16] not in good)
        check("others may read the files", all((p.stat().st_mode & 0o077) == 0 for p in (locked, opened)))
        opened.unlink()
        check("the PIN opens it", key(["open", locked, opened], OWNER + "\n") == "open" and opened.read_text().strip() == master)
        opened.unlink()
        for pin in ("4821", OWNER + " ", OWNER.upper(), "", "x" * 300, b"\xff\xfe\n", b""):
            got = key(["open", locked, opened], pin if isinstance(pin, bytes) else pin + "\n")
            check(f"the PIN {pin!r:.20} opens it", not opened.exists() and got not in ("open", "new"), got)
        broken = [good[:n] for n in (0, 1, 18, 60, len(good) // 2, len(good) - 2)] + [good + "x\n", good.replace("\n", " "), "\0" * 200]
        for at in rng.sample(range(len(good)), 24):
            broken.append(good[:at] + ("0" if good[at] != "0" else "1") + good[at + 1:])
        broken += [good.replace("t 2", "t 999999"), good.replace("m 1024", "m 9999999"), good.replace("m 1024", "m 0"), good.replace("m 1024", "m 16384").replace("t 2", "t 16"), good.replace("t 2", "t -1")]
        for b in broken:
            locked.write_text(b)
            t = time.time()
            got = key(["open", locked, opened], OWNER + "\n")
            check("a changed file opened, was replaced, or took long",
                  not opened.exists() and got not in ("open", "new") and locked.read_text() == b and time.time() - t < 60, (got, b))
        locked.write_text(good)
        disk = tmp / "open-on-disk"
        on_disk = subprocess.run(["stat", "-f", "-c", "%T", str(tmp)], capture_output=True, text=True).stdout.strip() != "tmpfs"
        for out in ([disk, ram / ".." / ".." / str(disk)[1:]] if on_disk else []):
            got = key(["open", locked, out], OWNER + "\n")
            check("the open key went to the disk", not disk.exists() and got != "open", got)
        check("a wrong PIN changes the PIN", key(["change", locked], "0000\n5555\n") != "changed" and locked.read_text() == good)
        check("the PIN is changed", key(["change", locked], f"{OWNER}\nnew phrase\n") == "changed")
        check("the old PIN still opens it", key(["open", locked, opened], OWNER + "\n") != "open" and not opened.exists())
        check("the new PIN opens the same key", key(["open", locked, opened], "new phrase\n") == "open" and opened.read_text().strip() == master)
        for p in (locked, opened):
            p.unlink()

        # ---- the lock screen
        state, keys = tmp / "pins", tmp / "key-files"
        env = dict(os.environ, AIOS_PIN=str(tmp / "pin"), AIOS_KEY=str(tmp / "key"), AIOS_LOCKED=str(locked), AIOS_OPENED=str(opened))

        def screen(typed, *args):
            r = subprocess.run(["sh", str(ROOT / "aios" / "lotus" / "aios-lock"), *args, str(state), str(keys)], input=typed, capture_output=True,
                               text=True, env=env, timeout=120)
            return r.stdout.strip()
        keys.write_text(str(tmp / "disk.key"))       # (no end of line)
        (tmp / "disk.key").write_text("a key of the owner's")
        check("PINs are set", screen(f"{OWNER}\n{DURESS}\n", "--set") == "set")
        check("the lock screen opens the memory", screen(f"0000\n{OWNER}\n") == "Wrong PIN.\nUnlocked." and opened.exists() and locked.exists())
        master = opened.read_text().strip()
        check("the duress PIN knows both files", {str(locked), str(opened), str(tmp / "disk.key")} <= set(keys.read_text().split("\n")))
        check("changing the PIN", screen(f"{OWNER}\nsecond phrase\n{DURESS}\n", "--set") == "set")
        opened.unlink()
        screen("second phrase\n")
        check("the same key after the PIN changed", opened.exists() and opened.read_text().strip() == master)

        # ---- the service
        folder, mem, log = tmp / "run", tmp / "mem", tmp / "log"
        folder.mkdir()
        app = f"uid-{os.getuid()}"

        def start():
            (folder / "socket").unlink(missing_ok=True)
            p = subprocess.Popen([str(tmp / "ai"), str(folder), str(AI / "tiny.safetensors"), str(AI / "notes.txt"), "--memory", str(mem),
                                  "--memory-pin", f"{locked},{opened}", "--memory-key", str(tmp / "none")], stdout=open(log, "w"), stderr=subprocess.STDOUT)
            for _ in range(600):
                if (folder / "socket").exists() or p.poll() is not None:
                    return p
                time.sleep(0.05)
            return p

        def ask():
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(60)
            s.connect(str(folder / "socket"))
            s.sendall(b"agent: what do I like?\n")
            got = s.recv(65536)
            s.close()
            return got

        def notes(*said, k=opened):
            r = subprocess.run([str(tmp / "notes"), str(mem), str(k), app, *said], capture_output=True, text=True)
            return (r.stdout + r.stderr).splitlines()
        where = pathlib.Path(notes("I like tea")[0])
        kept = opened.read_text()

        def reopen():
            check("the PIN opens the memory again", key(["open", locked, opened], "second phrase\n") == "open" and opened.read_text() == kept)
        opened.unlink()
        proc = start()
        check("without the PIN the memory is shut", "agent memory: shut" in log.read_text() and ask() and proc.poll() is None, log.read_text())
        reopen()
        check("with it, it opens, and the notes do not stop it", ask() and ask() and "agent memory: opened" in log.read_text() and proc.poll() is None, log.read_text())
        opened.unlink()
        time.sleep(1)
        check("the open key gone: shut", log.read_text().rstrip().endswith("is typed"), log.read_text())
        proc.kill(), proc.wait()
        reopen()
        proc = start()
        check("after a restart the notes are there", ask() and proc.poll() is None and "I like tea" in notes()[1], notes())
        # a damaged note
        note = where / app / "work.md"
        whole = note.read_bytes()
        for cut in (whole[:-1], whole[:40], b"", whole[:50] + bytes([whole[50] ^ 1]) + whole[51:], b"plain text"):
            note.write_bytes(cut)
            check("a damaged note stops the service", ask() and proc.poll() is None, log.read_text()[-300:])
        check("a damaged note is left out and said", "a damaged note of" in log.read_text() and "tea" not in notes()[-1])
        # a note somebody put there, who has the disk and not the key
        sum_file = where / app / "work.md.sum"
        good_sum = sum_file.read_text()
        note.write_bytes(b"forged" * 50)
        for forged in (hashlib.sha512(b"forged" * 50).hexdigest(), "", None):
            sum_file.unlink(missing_ok=True) if forged is None else sum_file.write_text(forged)
            check("a forged note stops the service", ask() and proc.poll() is None, log.read_text()[-300:])
        # one half written: the note is new, its sum still says that it is being written
        note.write_bytes(whole)
        sum_file.write_text(hmac.new(app_key(kept, app), b"aios-memory-sum-v1|work.md|being written", "sha512").hexdigest())
        check("a note being written when the power failed is lost", "I like tea" in notes()[1], notes())
        sum_file.write_text(good_sum)
        # the duress PIN and then the owner's while the service is busy: it must not go on with the lost key
        os.kill(proc.pid, signal.SIGSTOP)
        old_locked = locked.read_text()
        said = screen(f"{DURESS}\nsecond phrase\n")
        os.kill(proc.pid, signal.SIGCONT)
        time.sleep(1)
        check("the lost key stays in use", said == "Wrong PIN.\nUnlocked." and ask() and proc.poll() is None
              and log.read_text().count("agent memory: shut") == 1 and log.read_text().count("agent memory: opened") == 2, (said, log.read_text()[-400:]))
        check("a key listed before is left by the duress PIN", not (tmp / "disk.key").exists())
        locked.write_text(old_locked)
        reopen()
        proc.kill(), proc.wait()
        # the duress PIN: as a wrong one, both files gone, the notes never opened again
        got = screen(f"{DURESS}\nx\nx\n", "--set")
        check("the duress PIN typed as the current PIN", got == "wrong" and not locked.exists() and not opened.exists(), got)
        check("after it, the owner's PIN makes a new key", screen("second phrase\n") == "Unlocked." and opened.read_text() != kept)
        proc = start()
        check("notes of the lost key stop the service", ask() and proc.poll() is None, log.read_text())
        check("notes of the lost key were touched", note.read_bytes() == whole and notes()[0] != str(where))
        proc.kill(), proc.wait()
        # no PIN and no key: a key in memory only; what an earlier such key left does not stop it and is deleted
        locked.unlink(), opened.unlink()
        old = mem / "once-0123456789abcdef" / app
        old.mkdir(parents=True)
        (old / "work.md").write_bytes(whole)
        proc = start()
        check("notes of a key that was in memory only", ask() and proc.poll() is None and not (old / "work.md").exists() and note.exists(), log.read_text())
    finally:
        if proc:
            proc.kill()
            proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(ram, ignore_errors=True)
    print(f"{done} checks of the memory key under the owner's PIN, {len(failures)} findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
