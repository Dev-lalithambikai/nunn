#!/usr/bin/env python3
"""Attack lab: privileged actions behind the five Owner Gates (aios/lotus/aios-owner.nn,
decision 152), driven with codes made here by Python's own HMAC-SHA-512 (RFC 6238, 8
digits, 30 s).

The right five codes open the gates and the action runs (and only then). Tried against
it: the same codes again (each code works once), a wrong code at gate 3, the right
codes while locked, four codes, codes beyond the window of the lock written off, a
damaged state file, a second enrolment over the first; after each refusal the action
must not have run, and the owner's alerts must list it. Then `notify` (decision 155)
against a stand-in Data Gate: each alert is sent once, as a carried POST with no long
digit runs, and sending stops while the gate is still asking the owner.

    python3 tests/attack/fuzz_owner.py
"""
import base64, hashlib, hmac, os, pathlib, pty, re, select, socket, struct, subprocess, sys, tempfile, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"


def totp(secret, t):
    mac = hmac.new(secret, struct.pack(">Q", int(t) // 30), hashlib.sha512).digest()
    off = mac[-1] & 0x0F
    return "%08d" % ((int.from_bytes(mac[off:off + 4], "big") & 0x7FFFFFFF) % 10 ** 8)


def main():
    failures = []

    def check(name, ok, got=None):
        print(("ok      " if ok else "FAILED  ") + name + ("" if ok else f"   got {got!r}"))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        exe = tmp / "aios-owner"
        lotus = tmp / "lotus"
        lotus.mkdir()
        for f in (ROOT / "aios" / "lotus").glob("*.nn"):
            (lotus / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([str(NUNNC), "build", str(lotus / "aios-owner.nn"), "-o", str(exe)], check=True, capture_output=True)
        state = tmp / "gates"
        marker = tmp / "ran"

        def owner(args, codes=""):
            return subprocess.run([str(exe)] + args, input=codes, capture_output=True, text=True, timeout=120).stdout

        out = owner(["enroll", str(state)])
        secrets = [base64.b32decode(s + "=" * (-len(s) % 8)) for s in re.findall(r"secret=([A-Z2-7]+)", out)]
        check("enrolment gives five SHA-512 gates", len(secrets) == 5 and out.count("algorithm=SHA512&digits=8&period=30") == 5, out[:300])
        before = state.read_text()
        check("a second enrolment never writes over the first", owner(["enroll", str(state)]).startswith("refused")
              and state.read_text() == before)

        def consoles(n, lines):
            """The same five codes typed at n consoles (aios-gates) at the same moment."""
            terms = []
            for _ in range(n):
                pid, fd = pty.fork()
                if pid == 0:
                    os.environ["AIOS_OWNER"] = str(exe)
                    os.execvp("sh", ["sh", str(ROOT / "aios" / "lotus" / "aios-gates"), str(state), "--", "/bin/sh", "-c", f"echo x >> {marker}"])
                terms.append((pid, fd))
            out = {fd: b"" for _, fd in terms}
            def wait_for(what, count):
                t = time.time()
                while time.time() - t < 60 and any(o.count(what) < count for o in out.values()):
                    for fd in select.select(list(out), [], [], 0.5)[0]:
                        try:
                            out[fd] += os.read(fd, 4096)
                        except OSError:
                            out[fd] += what * count     # (the console ended)
            for i, line in enumerate(lines):
                wait_for(b"code: ", i + 1)
                time.sleep(0.1)                         # (the echo is off a moment after)
                for fd in out:
                    os.write(fd, line.split()[0].encode() + b"\n")
            for pid, _ in terms:
                os.waitpid(pid, 0)
            for fd in out:
                try:
                    while True:
                        got = os.read(fd, 4096)
                        if not got:
                            break
                        out[fd] += got
                except OSError:
                    pass
                os.close(fd)
            return [o.decode("utf-8", "replace") for o in out.values()]

        def codes(wrong_at=None, n=5, at=None):
            # each code with the second it was "typed", as aios-gates gives them
            now = int(time.time()) if at is None else at
            cs = [totp(s, now) for s in secrets]
            if wrong_at is not None:
                cs[wrong_at] = "%08d" % ((int(cs[wrong_at]) + 1) % 10 ** 8)
            return "".join(f"{c} {now}\n" for c in cs[:n]), now

        def unlock():
            # the lock's time is written off as if it had passed (the test is root and
            # the file is root's: no one else can do this)
            text = state.read_text()
            state.write_text(re.sub(r"locked_until \d+", "locked_until 0", text))

        def next_step():
            time.sleep(31 - int(time.time()) % 30)

        # typed over a minute: each code checked at its own second, in its own step
        start = int(time.time()) - 115
        c = "".join(f"{totp(s, start + 15 * i)} {start + 15 * i}\n" for i, s in enumerate(secrets))
        out = owner(["run", str(state), "--", "/bin/echo", "privileged"], c)
        check("codes typed over 60 s (each in its own step) open the gates", out.startswith("open") and "privileged" in out, out)
        next_step()
        c, _ = codes()
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("the right five codes open the gates and the action runs", out.startswith("open") and marker.exists(), out)
        marker.unlink(missing_ok=True)
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("the same codes again are refused (a code works once)", out.startswith("refused") and not marker.exists(), out)
        next_step()
        c, _ = codes()
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("while locked even the right codes open nothing", out.startswith("locked") and not marker.exists(), out)
        unlock()
        c, _ = codes(wrong_at=2)
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("a wrong code at gate 3 is refused", out.startswith("refused") and "gate 3" in out and not marker.exists(), out)
        unlock()
        next_step()
        c, _ = codes(n=4)
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("four codes open nothing", out.startswith("refused") and not marker.exists(), out)
        unlock()
        c, _ = codes(wrong_at=0)
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("a wrong code at gate 1 is refused", out.startswith("refused") and not marker.exists(), out)
        al = owner(["alerts", str(state)])
        check("the lock grows: 1 min, then 5 min, then 1 h", "locked for 60 s" in al and "locked for 300 s" in al
              and "locked for 3600 s" in al, al)
        unlock()
        good = state.read_text()
        state.write_text(good.replace("gate2 ", "gate2 0", 1))
        c, _ = codes()
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("a damaged state file opens nothing", out.startswith("locked") and "damaged" in out and not marker.exists(), out)
        state.write_text("\n".join(good.splitlines()[:5]) + "\n")
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("a cut state file opens nothing", out.startswith("locked") and not marker.exists(), out)
        state.write_text(good)
        next_step()
        for name, at in (("a time in the future", int(time.time()) + 60), ("a time older than 120 s", int(time.time()) - 200)):
            c, _ = codes(at=at)
            out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
            check(f"codes said to be typed at {name} are refused", out.startswith("refused") and not marker.exists(), out)
        now = int(time.time())
        c = "".join(f"{totp(s, now)} {now - (5 if i == 3 else 0)}\n" for i, s in enumerate(secrets))
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(marker)], c)
        check("times out of order are refused", out.startswith("refused") and not marker.exists(), out)
        next_step()   # (gates 1 and 2 took this step's codes in the gate-3 attempt)
        c, _ = codes()
        out = owner(["run", str(state), "--", "/bin/echo", "again"], c)
        check("after the locks, the right codes open again", out.startswith("open") and "again" in out, out)
        al = owner(["alerts", str(state)])
        check("the owner's alerts list each failure", al.count("alert:") == 3, al)
        check("a relative STATE is refused", owner(["run", "gates", "--", "/bin/true"], c).startswith("STATE is"))

        # notify: a stand-in gate that records the lines and answers as told
        sock = tmp / "gate.sock"
        heard, answers = [], ["ask r7"]
        ls = socket.socket(socket.AF_UNIX)
        ls.bind(str(sock))
        ls.listen(8)

        def serve():
            while True:
                try:
                    conn, _ = ls.accept()
                except OSError:
                    return
                data = b""
                while not data.endswith(b"\n"):
                    d = conn.recv(65536)
                    if not d:
                        break
                    data += d
                heard.append(data.decode())
                conn.sendall((answers[0] + "\n").encode())
                conn.close()
        threading.Thread(target=serve, daemon=True).start()
        args = ["notify", str(state), str(sock), "ntfy.example.org", "/aios-owner", "IN"]
        out = owner(args)
        check("notify stops while the gate asks the owner", "stopped" in out and "r7" in out and len(heard) == 1, out)
        line = heard[0] if heard else ""
        check("the alert goes as a carried POST to the owner's host",
              line.startswith("send to=ntfy.example.org country=IN kinds=none") and " path=/aios-owner method=POST data=AIOS: " in line, line)
        check("the alert holds no run of ten digits (the gate would take it for a phone number)",
              not re.search(r"\d{10}", line.split("data=", 1)[-1]), line)
        answers[0] = "reply 200 6f6b"
        out = owner(args)
        check("then every alert is sent once", out.strip() == "sent 3" and len(heard) == 4, out)
        out = owner(args)
        check("an alert is never sent twice", out.strip() == "sent 0" and len(heard) == 4, out)
        ls.close()
        # decision 252: the same codes at two consoles at the same moment (somebody watched
        # them being typed); and a clock set back to 1970 by a dead battery
        for i in range(4):
            state.write_text(good)
            unlock()
            next_step()
            marker.unlink(missing_ok=True)
            c, _ = codes()
            outs = consoles(3, c.splitlines())
            ran = len(marker.read_text().split()) if marker.exists() else 0
            if ran != 1:
                break
        check("the same codes at three consoles at once open the gates once", ran == 1, (ran, outs))
        state.write_text(re.sub(r"locked_until \d+", "locked_until 9999999999", good))
        out = owner(["run", str(state), "--", "/usr/bin/touch", str(tmp / "no")], c)
        n = re.match(r"locked: (\d+) s", out)
        check("a clock set back leaves a lock of an hour at most", n is not None and int(n.group(1)) <= 3600, out)
    print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
