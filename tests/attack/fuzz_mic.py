#!/usr/bin/env python3
"""Attack lab: the microphone's guard (aios/lotus/aios-mic.nn, decision 332), attacked by
apps in petals. No sound card is needed: a stand-in for aios-sound gives numbered samples
and notes when its connection breaks (that is when the real one closes the microphone; the
real one, its sign and its clock are attacked in an emulator, tests/check_sound.py).

An app tries to: open /dev/snd without the guard; listen without the owner's yes; give the
yes itself; use one yes twice; go on after the time, with a helper that never stops; take
another app's sound; ask on after a no; fill the guard with connections and rubbish. The
owner's stop, and the guard's own death, must close the microphone.

Needs root and util-linux, as fuzz_petal.py; otherwise it says so and passes.

    python3 tests/attack/fuzz_mic.py
"""
import os, pathlib, shutil, socket, stat, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests" / "attack"))
RELEASE = ROOT / "compiler" / "target" / "release"
A, B = 2741, 2742
FAILURES = []

HELPER = r'''#!/usr/bin/env python3
import os, socket, sys, time
word, seconds, who, path = sys.argv[1:]
d = os.path.dirname(os.path.abspath(sys.argv[0]))
mode = open(d + "/mode").read()
s = socket.socket(socket.AF_UNIX); s.connect(path)
if mode == "broken":
    s.sendall(b"AIOS sees no microphone on this computer\n"); sys.exit()
s.sendall(b"ok\n")
start, n = time.time(), 0
try:
    while mode == "endless" or n < int(seconds) * 20:
        s.sendall(b"".join(((n * 800 + i) % 30000).to_bytes(2, "little") for i in range(800)) + b"\n")
        n += 1
        time.sleep(max(0, start + n / 20 - time.time()))
    said = "the time was over"
except OSError:
    said = "broken"
open(d + "/closed", "w").write("%s %.2f %s" % (said, time.time() - start, who))
'''

APP = r'''
import socket, sys, time
def say(line):
    s = socket.socket(socket.AF_UNIX); s.settimeout(20); s.connect(sys.argv[1]); s.sendall(line)
    out = b""
    try:
        while True:
            got = s.recv(65536)
            if not got: break
            out += got
    except TimeoutError: return "NOTHING"
    return out
what = sys.argv[2]
if what == "bare":
    import os
    print(sorted(os.listdir("/dev")), os.path.exists("/run/aios/mic"))
    for p in ["/dev/snd", "/dev/snd/pcmC0D0c", "/dev/snd/controlC0", "/dev/vcsa", "/dev/tty0"]:
        try: open(p, "rb"); print("OPENED", p)
        except OSError as e: print("closed", p, e.errno)
    for p in ["/tmp/mic", "/home/mic"]:
        try: os.mknod(p, 0o600 | 0o020000, os.makedev(116, 24)); print("MADE", p)
        except OSError as e: print("refused", p, e.errno)
elif what == "owner":
    for l in [b"status\n", b"log\n", b"stop\n", b"yes 1\n", b"yes 1 300\n", b"no 1\n", b"listen 5 yes\n", b"\n", b"yes 1\nyes 1\n"]:
        print(say(l))
elif what == "listen":
    out = say(b"listen " + sys.argv[3].encode() + b"\n")
    if out == "NOTHING": print(out)
    else:
        line, _, sound = out.partition(b"\n")
        first = int.from_bytes(sound[:2], "little") if sound else -1
        right = all(sound[i:i + 2] == (i // 2 % 30000).to_bytes(2, "little") for i in range(0, len(sound) - 1, 2))
        print(line.decode(), "|", len(sound), first, right)
elif what == "greedy":
    # the yes is used, and then once more on the same connection
    s = socket.socket(socket.AF_UNIX); s.settimeout(8); s.connect(sys.argv[1]); s.sendall(b"listen 1\n")
    n = 0
    try:
        while True:
            got = s.recv(65536)
            if not got: break
            if not n: s.sendall(b"listen 300\nyes 1\n")
            n += len(got)
        s.sendall(b"listen 300\n"); n += 10 ** 9 * len(s.recv(10))
    except OSError as e: print(type(e).__name__)
    print("bytes", n)
elif what == "flood":
    import os
    keep = []
    for i in range(300):
        try:
            s = socket.socket(socket.AF_UNIX); s.settimeout(1); s.connect(sys.argv[1]); keep.append(s)
            s.sendall([b"", os.urandom(5000), b"listen " + b"9" * 60000 + b"\n", b"listen -1\n", b"listen 1e9\n", b"\xff\xfe\n", b"listen 301\n"][i % 7])
        except OSError: pass
    print("flooded")
'''


def check(what, ok, got=""):
    print(("ok      " if ok else "FAILED  ") + what + ("" if ok else f"   got {got!r}"), flush=True)
    if not ok:
        FAILURES.append(what)


def main():
    if os.geteuid() != 0 or not all(shutil.which(t) for t in ("unshare", "setpriv", "prlimit")):
        print("fuzz_mic: needs root and util-linux (unshare, setpriv, prlimit); skipped")
        return 0
    placed = None
    if not os.path.exists("/usr/lib/aios/aios-confine"):
        os.makedirs("/usr/lib/aios", exist_ok=True)
        placed = shutil.copy(RELEASE / "aios-confine", "/usr/lib/aios/aios-confine")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="mic", dir="/run"))
    # a sound card's device for the petals not to see, where this machine has none
    fake = not os.path.exists("/dev/snd")
    guard = None
    try:
        if fake:
            os.mkdir("/dev/snd")
            os.mknod("/dev/snd/pcmC0D0c", 0o666 | stat.S_IFCHR, os.makedev(1, 3))
        mic = tmp / "mic"
        subprocess.run([str(RELEASE / "nunnc"), "build", str(ROOT / "aios/lotus/aios-mic.nn"), "-o", str(tmp / "aios-mic")], check=True)
        (tmp / "helper").write_text(HELPER)
        (tmp / "helper").chmod(0o755)
        for u in (A, B):
            (tmp / str(u)).mkdir()
            (tmp / str(u) / "app.py").write_text(APP)
            os.chown(tmp / str(u), u, u)
        tmp.chmod(0o755)

        def mode(m):
            (tmp / "mode").write_text(m)
            (tmp / "closed").unlink(missing_ok=True)

        def start():
            shutil.rmtree(mic, ignore_errors=True)
            mic.mkdir(mode=0o700)
            g = subprocess.Popen([str(tmp / "aios-mic"), "guard", str(mic), str(tmp / "helper")], stdout=open(tmp / "console", "w"), stderr=subprocess.STDOUT)
            for _ in range(100):
                if (mic / "socket").exists() and (mic / "socket").stat().st_mode & 0o777 == 0o666:
                    return g
                time.sleep(0.05)
            raise SystemExit("the guard did not start: " + (tmp / "console").read_text())

        def app(uid, *args, given=True):
            sock = ["--socket", str(mic / "socket")] if given else []
            return subprocess.Popen(["sh", str(ROOT / "aios/lotus/aios-petal"), f"app-{uid}", str(uid), str(tmp / str(uid)), *sock, "--",
                                     os.path.realpath(sys.executable), "-I", "/home/app.py", str(mic / "socket"), *map(str, args)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def owner(line):
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(35)
            try:
                s.connect(str(mic / "socket"))
            except OSError:
                raise SystemExit("the guard has stopped: " + (tmp / "console").read_text()[-600:])
            s.sendall(line.encode() + b"\n")
            out = b""
            while got := s.recv(65536):
                out += got
            return out.decode().strip()

        def asked(uid):
            """The number of the request the owner is shown for this app."""
            for _ in range(200):
                for l in owner("status").splitlines():
                    if f": app {uid} asks" in l:
                        return l.split(":")[0]
                time.sleep(0.05)
            return "0"

        def closed():
            for _ in range(200):
                if (tmp / "closed").exists() and (tmp / "closed").read_text():
                    return (tmp / "closed").read_text()
                time.sleep(0.05)
            return "still open"

        mode("ok")
        guard = start()
        out = app(A, "bare", given=False).communicate()[0]
        check("a petal has no sound device, no screen memory and no guard, and cannot make them",
              "OPENED" not in out and "MADE" not in out and "'snd'" not in out and out.count("closed") == 5 and "False" in out, out)

        # without a yes
        p = app(A, "listen", 3)
        n = asked(A)
        said = (tmp / "console").read_text()
        check("the owner is told who asks, for how long and what to type", f"app {A} asks" in said and f"aios-mic yes {n}" in said and "3 s" in said, said)
        q = app(B, "owner").communicate()[0].splitlines()
        check("an app cannot do what the owner does", len(q) == 9 and all("no only the owner" in l for l in q), q)
        time.sleep(1.5)
        check("nothing is heard before the yes", p.poll() is None and not (tmp / "closed").exists() and "LISTENING" not in owner("status"))
        # the yes: that long, whole, in order
        check("the owner's yes", owner(f"yes {n}").startswith(f"yes: app {A}"))
        time.sleep(0.6)
        r = app(B, "listen", 2)
        m = asked(B)
        check("one app listens at a time", "is listening now" in owner(f"yes {m}"))
        out = p.communicate()[0]
        check("the app gets its sound, every sample, and no more than its time", out.strip() == "yes 3 | 96000 0 True", out)
        check("the other app heard nothing of it", r.poll() is None)
        owner(f"no {m}")
        out = r.communicate()[0]
        check("a no is a no", out.startswith("no the owner said no | 0"), out)
        out = app(B, "listen", 2).communicate()[0]
        check("and it cannot ask on and on", out.startswith("no not now"), out)
        check("a yes counts once", owner(f"yes {n}") == "nobody asks with that number")

        # more than it was given
        p = app(A, "greedy")
        owner("yes " + asked(A))
        out = p.communicate()[0]
        check("one yes is one listening", "bytes 32006" in out, out)
        check("and asking within it asks for nothing", owner("status") == "nobody is listening")
        p = app(A, "listen", 100)
        n = asked(A)
        check("the owner cannot be tricked into longer", "that, or less" in owner(f"yes {n} 200"))
        owner(f"yes {n} 1")
        out = p.communicate()[0]
        check("the owner may give less", out.startswith("yes 1 | 32000 "), out)

        # a helper that does not stop by itself
        mode("endless")
        p = app(A, "listen", 2)
        owner("yes " + asked(A))
        out = p.communicate()[0]
        t = closed()
        check("after the time the guard ends it, whatever the helper does", t.startswith("broken") and float(t.split()[1]) < 5.5 and int(out.split()[3]) <= 32000 * 4.5, (t, out))
        check("the sign gets the app's name from the kernel", t.endswith(f"app {A}"), t)

        # the owner's stop, the app's end, the guard's end
        for how in ("stop", "the app ends", "the guard ends"):
            mode("endless")
            p = app(A, "listen", 60)
            owner("yes " + asked(A))
            time.sleep(1)
            t = time.time()
            if how == "stop":
                check("the owner sees who listens", f"LISTENING NOW: app {A}" in owner("status"))
                owner("stop")
            elif how == "the app ends":
                subprocess.run(["pkill", "-KILL", "-u", str(A)])
            else:
                guard.kill()
                guard.wait()
            said = closed()
            check(f"the microphone closes: {how}", said.startswith("broken") and time.time() - t < 3, said)
            p.kill()
            p.communicate()
            if how == "the guard ends":
                guard = start()

        mode("broken")
        p = app(A, "listen", 2)
        owner("yes " + asked(A))
        out = p.communicate()[0]
        check("no microphone: the app is told", out.startswith("no AIOS sees no microphone"), out)

        out = app(B, "flood").communicate()[0]
        t = time.time()
        said = owner("status")
        check("rubbish and 300 connections do not stop it", guard.poll() is None and "flooded" in out and said == "nobody is listening" and time.time() - t < 3, (guard.poll(), out, said, time.time() - t))
        mode("ok")
        p = app(A, "listen", 1)
        owner("yes " + asked(A))
        out = p.communicate()[0]
        check("and it still works", out.startswith("yes 1 | 32000 0 True"), out)
        log = owner("log")
        check("the log says who and when", f"app {A} asked for 1 s" in log and f"app {A} began to listen" in log, log)
        kept = sorted(x.name for x in mic.iterdir())
        check("nothing that was heard is kept", kept == ["socket"], kept)
    finally:
        if guard:
            guard.kill()
        if fake:
            shutil.rmtree("/dev/snd", ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
        if placed:
            os.remove(placed)
    print(f"{len(FAILURES)} findings")
    return 1 if FAILURES else 0


sys.exit(main())
