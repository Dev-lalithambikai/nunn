#!/usr/bin/env python3
"""Attack lab: the lock screen of the USB image (aios/image/aios-boot-lock), with a folder as
the stick and a stand-in for mount. The image itself is tried by tests/check_image.py lock.

  - no PIN until the owner chooses one, twice the same: nothing typed, Enter, Ctrl+C,
    Ctrl+Z, Ctrl+\\, the end of the input, a short PIN or one with unseen keys sets nothing
  - after that only the PIN unlocks, across restarts, and so do the waits after wrong ones
  - the stick holds the tag, never the PIN, and is writable only while it is written
  - a damaged or empty state on the stick unlocks nothing and offers no new PIN
  - the image's files: no PIN in them, no way round the lock in GRUB's menu or /init

    python3 tests/attack/fuzz_boot_lock.py
"""
import os, pathlib, pty, re, select, shutil, signal, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
BOOT = ROOT / "aios" / "image" / "aios-boot-lock"
PIN = "7391-owner"


def main():
    failures = []

    def check(name, ok, got=None):
        print(("ok      " if ok else "FAILED  ") + name + ("" if ok else f"   got {got!r}"))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        bin_, stick, ram = tmp / "bin", tmp / "stick", tmp / "ram"
        bin_.mkdir()
        subprocess.run([str(NUNNC), "build", str(ROOT / "aios/lotus/aios-pin.nn"), "-o", str(bin_ / "aios-pin")], check=True)
        # mount: writes down what it was asked; fails when the stick is "write protected"
        (bin_ / "mount").write_text(f'#!/bin/sh\necho "$2" >> {tmp}/mounts.log\ncase $2 in *rw) [ ! -e {tmp}/protected ] ;; esac\n')
        (bin_ / "aios-key").write_text(f"#!/bin/sh\necho called >> {tmp}/key.log\n")
        for f in ("mount", "aios-key"):
            (bin_ / f).chmod(0o755)
        shutil.copy(ROOT / "aios/lotus/aios-lock", bin_ / "aios-lock")
        shutil.copy(BOOT, bin_ / "aios-boot-lock")
        for f in ("aios-lock", "aios-boot-lock"):
            (bin_ / f).chmod(0o755)
        saved, state, unlocked, mounts = stick / "lock" / "pins", ram / "pins", ram / "unlocked", tmp / "proc-mounts"

        def restart(fresh_stick=False, there=True):
            """The computer switched off and on: the memory is gone, the stick stays."""
            shutil.rmtree(ram, ignore_errors=True)
            ram.mkdir()
            if fresh_stick:
                shutil.rmtree(stick, ignore_errors=True)
                stick.mkdir()
            mounts.write_text(f"/dev/sda1 {stick} vfat ro 0 0\n" if there else "")
            (tmp / "mounts.log").write_text("")

        env = {"PATH": f"{bin_}:{os.environ['PATH']}", "AIOS_STICK": str(stick), "AIOS_STATE": str(state),
               "AIOS_UNLOCKED": str(unlocked), "AIOS_MOUNTS": str(mounts)}

        def start(typed, wait=60):
            """aios-boot-lock on a console of its own. typed: lines, or bytes sent as they are,
            one at each prompt; the console is then left alone. (output, exit code or None)"""
            pid, fd = pty.fork()
            if pid == 0:
                os.execve(str(bin_ / "aios-boot-lock"), ["aios-boot-lock"], env)
            out, todo, seen, code, quiet, signalled = b"", list(typed), 0, None, time.time(), False
            end = time.time() + wait
            while time.time() < end:
                if select.select([fd], [], [], 0.1)[0]:
                    try:
                        got = os.read(fd, 4096)
                    except OSError:
                        got = b""
                    if not got:
                        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
                        break
                    out += got
                    quiet = time.time()
                prompts = out.count(b"PIN: ") + out.count(b"again: ")
                # (a signal's key brings no new prompt: the next is typed a second later)
                if todo and (prompts > seen or signalled and time.time() - quiet > 1):
                    seen = prompts
                    time.sleep(0.15)          # (after stty -echo)
                    x = todo.pop(0)
                    os.write(fd, x if isinstance(x, bytes) else (x + "\r").encode())
                    signalled = x in (b"\x03", b"\x1a", b"\x1c")
                    quiet = time.time()
                elif not todo and time.time() - quiet > 5:
                    break
            if code is None:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            os.close(fd)
            return out.decode(errors="replace"), code

        def refused(code):
            return code != 0 and not unlocked.exists()

        # ---- first start
        restart(fresh_stick=True)
        out, code = start([])
        check("a first start waits for a PIN: no default one", refused(code) and "First start" in out and not saved.exists(), (code, out))
        for name, typed in (("Enter", ["", ""]), ("Ctrl+C", [b"\x03", b"\x03"]), ("Ctrl+Z", [b"\x1a"]), ("Ctrl+\\", [b"\x1c"]),
                            ("the end of the input", [b"\x04", b"\x04"]), ("a short PIN", ["12", "12"]),
                            ("an arrow key", [b"ab\x1b[Acd\r"]), ("two different PINs", [PIN, PIN + "x"])):
            restart(fresh_stick=True)
            out, code = start(typed)
            check(f"first start, {name}: nothing set, nothing unlocked", refused(code) and not saved.exists() and not state.exists(), (code, out))
        restart(fresh_stick=True)
        out, code = start([PIN, "mistake", PIN, PIN])
        check("the same PIN twice sets it and goes on", code == 0 and unlocked.exists() and "The PIN is set." in out, (code, out))
        check("the PIN is not shown", PIN not in out, out)
        check("the stick holds the state, without the PIN", saved.exists() and PIN not in saved.read_text() and "duress -" in saved.read_text(),
              saved.exists() and saved.read_text())
        log = (tmp / "mounts.log").read_text().split()
        check("the stick ends read-only", log == ["remount,rw", "remount,ro"], log)
        # ---- later starts
        restart()
        out, code = start([PIN])
        check("the next start asks, and the PIN unlocks", code == 0 and unlocked.exists() and "First start" not in out and "Unlocked." in out, (code, out))
        restart()
        out, code = start(["", b"\x03", b"\x1a", b"\x1c", b"\x04", "0000"])
        check("signals, Enter and a wrong PIN do not unlock", refused(code) and "Wrong PIN." in out and "wrong 1\n" in saved.read_text(), (code, out, saved.read_text()))
        restart()
        out, code = start(["0000"] * 4)
        check("wrong PINs are counted across restarts", "wrong 5\n" in saved.read_text(), saved.read_text())
        restart()
        out, code = start([PIN])
        check("... and the wait holds after another: the right PIN is not looked at", refused(code) and "Too many wrong PINs" in out, (code, out))
        # ---- a state someone changed
        restart(fresh_stick=True)
        start([PIN, PIN])
        good = saved.read_text()
        for name, body in (("empty", ""), ("garbage", "unlocked\n"), ("cut", good[:60]), ("a folder", None)):
            saved.unlink() if saved.is_file() else None
            saved.mkdir() if body is None else saved.write_text(body)
            restart()
            out, code = start([PIN, PIN])
            check(f"a damaged state ({name}) unlocks nothing and offers no new PIN", refused(code) and "First start" not in out, (code, out))
        saved.rmdir()
        (stick / "lock" / "pins.new").write_text(good)
        restart()
        out, code = start([PIN])
        check("a power cut between the two names: the new copy is taken", code == 0, (code, out))
        # ---- a stick that cannot be written, or is not there
        restart(fresh_stick=True)
        (tmp / "protected").write_text("")
        out, code = start([PIN, PIN])
        check("a write-protected stick: said, and the PIN holds for this start", code == 0 and "NOT SAVED" in out and not saved.exists(), (code, out))
        (tmp / "protected").unlink()
        restart(there=False)
        out, code = start([PIN, PIN])
        check("no stick: said, nothing written", code == 0 and "stick was not found" in out and not saved.exists(), (code, out))
        check("the agents' memory key is not made", not (tmp / "key.log").exists())

    # ---- what the image is made of
    init = (ROOT / "aios/image/init").read_text()
    usb = (ROOT / "tools/make_usb_image.sh").read_text()
    lock_at = init.find("while [ ! -e /run/aios/unlocked ]")
    check("/init starts no shell and copies no file before the lock",
          0 < lock_at < init.find("console /dev/tty$t") and lock_at < init.find('console "$TTY"') and lock_at < init.find("cp -r /run/aios/stick/$k"))
    check("/init makes /dev/stdin, which aios-pin reads", "/proc/self/fd/${n%:*} /dev/${n#*:}" in init)
    check("/init turns Alt+SysRq off first", 0 < init.find("echo 0 > /proc/sys/kernel/sysrq") < lock_at)
    entries = re.findall(r"^menuentry .*$", usb, re.M)
    check("GRUB: no editing and no prompt, every line still starts", 'set superusers=""' in usb and len(entries) == 4
          and all("--unrestricted" in e for e in entries) and "password" not in "".join(entries), entries)
    check("the 32-bit UEFI loader's editor is off", "editor no" in usb)
    built = (ROOT / "tools/make_image.sh").read_text() + usb
    check("no PIN is made when the image is built", "aios-pin set" not in built and "aios/pins" not in built)
    print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
