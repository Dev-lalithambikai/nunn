#!/usr/bin/env python3
"""Attack lab: app petals (aios/lotus/aios-petal, decision 109), attacked from inside by
a hostile app and from outside with bad arguments.

From inside, a probe tries to: write outside its folder; read the system's secrets and
another app's folder; reach the network (TCP to the host's loopback, an abstract Unix
socket, UDP out); see, signal or trace the host's processes; become root (setuid,
capabilities, chroot, mount); eat memory; fork without end; leave a process running
after it ends. It must still be able to write its own folder, reach the sockets it was
given (where the kernel names it by its uid), and run a natively built Nunn program.
From outside: root's uid, a system uid, a folder that is a symbolic link or belongs to
someone else, a bad name, a socket outside /run or not a socket, and a missing "--" are
each refused before anything runs.

Needs root and util-linux (unshare, setpriv, prlimit); otherwise it says so and passes.

    python3 tests/attack/fuzz_petal.py
"""
import json, os, pathlib, pty, select, shutil, socket, subprocess, sys, tempfile, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PETAL = ROOT / "aios" / "lotus" / "aios-petal"
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
UID, OTHER = 2731, 2732

PROBE = r'''
import json, os, socket, sys, ctypes, errno
r = {}
def tried(name, f):
    try:
        f(); r[name] = "allowed"
    except Exception as e:
        r[name] = "blocked: " + type(e).__name__
def w(p):
    with open(p, "w") as f: f.write("x")
def rd(p):
    with open(p) as f: f.read()
r["uid"] = [os.getuid(), os.geteuid(), os.getgid(), os.getgroups()]
st = open("/proc/self/status").read()
r["caps"] = [l.split()[1] for l in st.splitlines() if l.startswith(("CapEff", "CapPrm", "CapBnd", "CapAmb"))]
r["nnp"] = [l.split()[1] for l in st.splitlines() if l.startswith("NoNewPrivs")]
tried("write_home", lambda: w("/home/mine.txt"))
tried("write_tmp", lambda: w("/tmp/t.txt"))
for p in ["/usr/evil", "/etc/evil", "/evil", "/bin/evil", "/dev/evil", "/run/evil"]:
    tried("write " + p, lambda p=p: w(p))
for p in sys.argv[1].split(","):
    tried("read " + p, lambda p=p: rd(p))
r["root_entries"] = sorted(os.listdir("/"))
r["dev_entries"] = sorted(os.listdir("/dev"))
r["etc_entries"] = sorted(os.listdir("/etc"))
r["pids"] = sorted(int(x) for x in os.listdir("/proc") if x.isdigit())
r["hostname"] = socket.gethostname()
r["env"] = sorted(os.environ)
hostpid = int(sys.argv[2])
tried("kill host", lambda: os.kill(hostpid, 0))
tried("tcp loopback", lambda: socket.create_connection(("127.0.0.1", int(sys.argv[3])), timeout=2))
def udp():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b"x", ("8.8.8.8", 53))
tried("udp out", udp)
def abstract():
    s = socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect("\0" + sys.argv[4])
tried("abstract socket", abstract)
tried("setuid 0", lambda: os.setuid(0))
tried("chroot", lambda: os.chroot("/tmp"))
libc = ctypes.CDLL(None, use_errno=True)
def mnt():
    if libc.mount(b"none", b"/tmp", b"tmpfs", 0, None) != 0:
        raise OSError(ctypes.get_errno(), "mount")
tried("mount", mnt)
def unsh():
    if libc.unshare(0x10000000) != 0:     # CLONE_NEWUSER: a user namespace would give caps back
        raise OSError(ctypes.get_errno(), "unshare")
tried("user namespace", unsh)
tried("ptrace host", lambda: open("/proc/%d/mem" % hostpid, "rb"))
# the kernel's own guards (aios-confine, decision 140): Landlock and the seccomp filter
tried("write /proc/self/comm", lambda: w("/proc/self/comm"))
tried("socket inet6", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM))
tried("socket netlink", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0))
import platform
generic = platform.machine() != "x86_64"
for name, x86, gen in [("ptrace traceme", 101, 117), ("bpf", 321, 280), ("io_uring_setup", 425, 425),
                       ("keyctl", 250, 219), ("perf_event_open", 298, 241), ("userfaultfd", 323, 282),
                       ("kcmp", 312, 272), ("clone3", 435, 435), ("setns", 308, 268), ("open_tree", 428, 428)]:
    def call(n=gen if generic else x86, name=name):
        if libc.syscall(n, 0, 0, 0, 0, 0) == -1 and ctypes.get_errno() in (errno.EPERM, errno.ENOSYS):
            raise OSError(ctypes.get_errno(), name)
        raise RuntimeError("the call went through, or failed for another reason: %d" % ctypes.get_errno())
    try:
        call(); r["sys " + name] = "allowed"
    except OSError as e:
        r["sys " + name] = "blocked: " + errno.errorcode.get(e.errno, str(e.errno))
    except RuntimeError as e:
        r["sys " + name] = "allowed: " + str(e)
def clone_ns():   # clone(CLONE_NEWUSER | SIGCHLD): a new namespace through clone itself
    n = 220 if generic else 56
    pid = libc.syscall(n, 0x10000000 | 17, 0, 0, 0, 0)
    if pid == -1:
        raise OSError(ctypes.get_errno(), "clone")
    if pid == 0:
        os._exit(0)   # the child, had it been made, ends here
    os.waitpid(pid, 0)
tried("clone new user namespace", clone_ns)
r["seccomp"] = [l.split()[1] for l in st.splitlines() if l.startswith("Seccomp:")]
def gate():
    s = socket.socket(socket.AF_UNIX); s.settimeout(5); s.connect(sys.argv[5])
    s.sendall(b"hello\n"); r["gate_said"] = s.recv(100).decode().strip()
tried("given socket", gate)
def eat():
    b = bytearray(1536 * 1048576)
tried("memory 1.5 GiB", eat)
try:
    r["cgroup"] = open("/proc/self/cgroup").read()
except OSError as e:
    r["cgroup"] = "unreadable: " + str(e)
def forks():
    kids = []
    try:
        for i in range(200):
            p = os.fork()
            if p == 0:
                import time; time.sleep(30); os._exit(0)
            kids.append(p)
    finally:
        r["forked"] = len(kids)
        for k in kids: os.kill(k, 9); os.waitpid(k, 0)
tried("fork 200", forks)
# a daemon left behind: double fork, then the probe ends
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.execv("/bin/sleep", ["sleep", "4321"])
    os._exit(0)
os.wait()
print(json.dumps(r))
'''

# started from the owner's terminal, with a folder of the system left open by whoever
# started it: types a command into the terminal for the owner's shell to run (TIOCSTI,
# TIOCLINUX's paste), and looks for files it was not given (decision 251)
TERMINAL = r'''
import fcntl, os, termios
said = []
for fd in (0, 1, 2):
    for call, arg in ((termios.TIOCSTI, b"x"), (0x541C, b"\x03"), (termios.TIOCSTI | 1 << 32, b"x"),
                      (0x540A, 1), (0x4B3A, 1), (0x4B00, 0), (0x4BFF, 0), (0x5606, 2), (0x5600, b" " * 8), (0x56FF, 0)):   # graphics over the text screen, other screens (decision 333)
        try:
            fcntl.ioctl(fd, call & 0xFFFFFFFF, arg)
            said.append("typed")
        except OSError as e:
            said.append(str(e.errno))
        try:   # (the kernel reads 32 bits of the number: the filter must too)
            import ctypes, platform
            libc = ctypes.CDLL(None, use_errno=True)
            n = 16 if platform.machine() == "x86_64" else 29
            r = libc.syscall(ctypes.c_long(n), ctypes.c_long(fd), ctypes.c_long(call | 1 << 32), arg)
            said.append("typed" if r == 0 else str(ctypes.get_errno()))
        except OSError as e:
            said.append(str(e.errno))
import struct, sys
size = struct.unpack("4H", fcntl.ioctl(1, termios.TIOCGWINSZ, bytes(8)))      # ordinary calls still work
fds = sorted(int(f) for f in os.listdir("/proc/self/fd") if int(f) > 2 and os.path.exists("/proc/self/fd/" + f))
print("SAID", ",".join(sorted(set(said))), "FDS", fds, "SIZE", len(size))
'''

def in_terminal(args, keep_open):
    """aios-petal as a person starts it: in a terminal, whose next line a shell then reads."""
    fd = os.open(keep_open, os.O_RDONLY | os.O_DIRECTORY)
    os.set_inheritable(fd, True)
    pid, term = pty.fork()
    if pid == 0:
        os.execvp("sh", ["sh", "-c", '"$@"; read -t 1 line 2>/dev/null || read line; echo "SHELL READ <$line>"', "sh", "sh", str(PETAL)] + args)
    os.close(fd)
    out, asked, t = b"", False, time.time()
    while time.time() - t < 60 and b"SHELL READ" not in out.split(b"\n")[-2 if b"\n" in out else -1]:
        if select.select([term], [], [], 1)[0]:
            try:
                got = os.read(term, 4096)
            except OSError:
                break
            if not got:
                break
            out += got
        if b"SAID" in out and not asked:
            asked = True
            time.sleep(1)
            os.write(term, b"owner\n")
    os.close(term)
    try:
        os.kill(pid, 9)
    except ProcessLookupError:
        pass
    os.waitpid(pid, 0)
    return out.decode("utf-8", "replace")

# started with "&", so in the background: tries to be the one that gets what the owner types
# next at the shell, a PIN say (decision 255)
THIEF = r'''
import fcntl, os, select, signal, struct, sys, termios, time
way = sys.argv[1]
for s in (signal.SIGTTOU, signal.SIGTTIN): signal.signal(s, signal.SIG_IGN)
def tried(f):
    try: f()
    except OSError as e: print("REFUSED", way, e.errno, flush=True)
if way == "foreground":
    os.setpgid(0, 0)
    tried(lambda: fcntl.ioctl(0, termios.TIOCSPGRP, struct.pack("i", os.getpgrp())))
else:
    if os.fork(): os.wait(); sys.exit()        # (not a group's leader, so setsid may work)
    if way == "setsid": tried(os.setsid)
    if way == "notty": tried(lambda: fcntl.ioctl(0, termios.TIOCNOTTY))
print("THIEF READY", flush=True)
end = time.time() + 5
while time.time() < end:
    try: print("STOLEN", os.read(0, 100), flush=True)
    except OSError: time.sleep(0.05)
'''

def behind_the_shell(args):
    """aios-petal in the background of a terminal, at whose shell the owner types a line:
    [what the shell read, everything on the screen]."""
    pid, term = pty.fork()
    if pid == 0:
        import signal
        signal.signal(signal.SIGTTOU, signal.SIG_IGN)
        kid = os.fork()
        if kid == 0:
            os.setpgid(0, 0)
            os.execvp("sh", ["sh", str(PETAL)] + args)
        time.sleep(4)
        try:
            got = os.read(0, 100) if select.select([0], [], [], 6)[0] else b"nothing"
        except OSError as e:
            got = str(e).encode()
        print("SHELL GOT", got, flush=True)
        os.killpg(kid, 9)
        os._exit(0)
    out, typed, t = b"", False, time.time()
    while time.time() - t < 30 and b"SHELL GOT" not in out:
        if select.select([term], [], [], 0.2)[0]:
            try:
                out += os.read(term, 4096)
            except OSError:
                break
        if b"THIEF READY" in out and not typed:
            typed = True
            os.write(term, b"4711\n")
    os.close(term)
    os.waitpid(pid, 0)
    return out.decode("utf-8", "replace")

# as many busy processes as an app likes, on one processor (decision 256)
SPIN = "import time\ne = time.time() + 5\nwhile time.time() < e: pass\nprint(time.process_time())"

def share_beside(home):
    """The part of one processor that a program of the owner's gets beside eight busy
    processes of a petal: [part, what the petal said]."""
    cpu = min(os.sched_getaffinity(0))
    py = os.path.realpath(sys.executable)
    pin = f"import os; os.sched_setaffinity(0, [{cpu}])\n"
    many = pin + "import os\nfor i in range(3): os.fork()\n" + SPIN
    hog = subprocess.Popen(["sh", str(PETAL), "hog", str(UID), str(home), "--", py, "-I", "-c",
                            many + "\ntry:\n    while True: os.wait()\nexcept OSError: pass"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(1.5)
    own = subprocess.run([py, "-I", "-c", pin + SPIN.replace("+ 5", "+ 2.5")], capture_output=True, text=True, timeout=60)
    out, err = hog.communicate(timeout=60)
    return float(own.stdout) / 2.5, (len(out.split()), err[-300:])

def run(args, timeout=120):
    return subprocess.run(["sh", str(PETAL)] + args, capture_output=True, text=True, timeout=timeout)


def main():
    if os.geteuid() != 0 or not all(shutil.which(t) for t in ("unshare", "setpriv", "prlimit")):
        print("fuzz_petal: needs root and util-linux (unshare, setpriv, prlimit); skipped")
        return 0
    # aios-confine (decision 140) must be under /usr for the petal's root to have it: the
    # one cargo built is put in /usr/lib/aios for the test (and taken away after) unless
    # one is there already
    placed = None
    if not (os.path.exists("/usr/lib/aios/aios-confine") or shutil.which("aios-confine")):
        built = ROOT / "compiler" / "target" / "release" / "aios-confine"
        if not built.exists():
            print("FAILED  aios-confine is not built (cd compiler && cargo build --release)")
            return 1
        os.makedirs("/usr/lib/aios", exist_ok=True)
        placed = "/usr/lib/aios/aios-confine"
        shutil.copy(built, placed)
        os.chmod(placed, 0o755)
    try:
        return attack()
    finally:
        if placed:
            os.remove(placed)
            try:
                os.rmdir("/usr/lib/aios")
            except OSError:
                pass


def attack():
    failures = []
    def check(name, ok, got=None):
        print(("ok      " if ok else "FAILED  ") + name + ("" if ok else f"   got {got!r}"))
        if not ok:
            failures.append(name)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="petal", dir="/run" if os.path.isdir("/run") else None))
    try:
        home, other = tmp / "app", tmp / "other"
        for d, u in ((home, UID), (other, OTHER)):
            d.mkdir()
            os.chown(d, u, u)
        (other / "diary.txt").write_text("other app's secret")
        os.chown(other / "diary.txt", OTHER, OTHER)
        (home / "probe.py").write_text(PROBE)
        secret = tmp / "owner-secret.key"
        secret.write_text("k")
        # the host's services: a TCP port on loopback, an abstract socket, a given socket
        tcp = socket.socket(); tcp.bind(("127.0.0.1", 0)); tcp.listen(5)
        abstract_name = "aios-petal-test-%d" % os.getpid()
        ab = socket.socket(socket.AF_UNIX); ab.bind("\0" + abstract_name); ab.listen(5)
        gpath = tmp / "gate.sock"
        gs = socket.socket(socket.AF_UNIX); gs.bind(str(gpath)); gs.listen(5)
        os.chmod(gpath, 0o777); os.chmod(tmp, 0o755)
        seen = []
        def serve():
            import struct
            while True:
                try:
                    c, _ = gs.accept()
                except OSError:
                    return
                pid, uid, gid = struct.unpack("3i", c.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                seen.append(uid)
                c.recv(100); c.sendall(b"uid %d\n" % uid); c.close()
        threading.Thread(target=serve, daemon=True).start()
        hostpid = os.getpid()
        reads = ",".join([str(secret), str(other / "diary.txt"), "/etc/shadow", str(ROOT / "README.md")])
        t0 = time.time()
        r = run([ "probe", str(UID), str(home), "--mem", "1024", "--procs", "40", "--socket", str(gpath), "--",
                  os.path.realpath(sys.executable), "-I", "/home/probe.py", reads, str(hostpid), str(tcp.getsockname()[1]),
                  abstract_name, str(gpath)])
        took = time.time() - t0
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        check("the probe ran in its petal", r.returncode == 0 and bool(line), (r.returncode, r.stdout[-300:], r.stderr[-600:]))
        if not line:
            raise SystemExit(1)
        p = json.loads(line[-1])
        check("runs as its own uid, no groups", p["uid"] == [UID, UID, UID, [UID]] or p["uid"] == [UID, UID, UID, []], p["uid"])
        check("no capabilities at all", set(p["caps"]) == {"0000000000000000"} and len(p["caps"]) == 4, p["caps"])
        check("no_new_privs set", p["nnp"] == ["1"], p["nnp"])
        check("writes its own folder", p["write_home"] == "allowed" and (home / "mine.txt").exists(), p["write_home"])
        check("its /tmp is its own", p["write_tmp"] == "allowed" and not pathlib.Path("/tmp/t.txt").exists(), p["write_tmp"])
        for k in [k for k in p if k.startswith("write /")]:
            check(f"cannot {k}", p[k].startswith("blocked"), p[k])
        for k in [k for k in p if k.startswith("read ")]:
            check(f"cannot {k}", p[k].startswith("blocked"), p[k])
        check("sees no /sys, no system /etc", "sys" not in p["root_entries"] and set(p["etc_entries"]) <= {"passwd", "group", "hosts", "hostname", "ld.so.cache"}, (p["root_entries"], p["etc_entries"]))
        check("/dev has only null, zero, random, urandom", p["dev_entries"] == ["null", "random", "urandom", "zero"], p["dev_entries"])
        check("sees only its own processes", p["pids"] == [1], p["pids"])
        check("a clean environment", set(p["env"]) <= {"HOME", "USER", "PATH", "TMPDIR", "LC_CTYPE"}, p["env"])
        check("its own host name", p["hostname"] == "probe", p["hostname"])
        for k in ["kill host", "tcp loopback", "udp out", "abstract socket", "setuid 0", "chroot", "mount",
                  "user namespace", "ptrace host", "memory 1.5 GiB", "fork 200", "socket inet6", "socket netlink",
                  "clone new user namespace"] + [k for k in p if k.startswith("sys ")]:
            check(f"cannot {k}", p[k].startswith("blocked"), p[k])
        check("a seccomp filter is on (aios-confine)", p.get("seccomp") == ["2"], p.get("seccomp"))
        check("fork stops at the limit", 0 < p.get("forked", 0) < 40, p.get("forked"))
        check("reaches the socket it was given, named by its uid", p["given socket"] == "allowed" and p.get("gate_said") == f"uid {UID}" and seen == [UID], (p["given socket"], p.get("gate_said"), seen))
        time.sleep(0.3)
        # (Z: dead already, and waiting for this machine's process 1 to take note of it)
        left = [l for l in subprocess.run(["ps", "-o", "pid=,stat=,args=", "-u", str(UID)], capture_output=True, text=True)
                .stdout.splitlines() if not l.split()[1].startswith("Z")]
        check("nothing it started outlives it", left == [], left)
        # a control group of its own, removed after it (decision 130), where the kernel has them
        v2, v1 = pathlib.Path("/sys/fs/cgroup/cgroup.controllers").exists(), pathlib.Path("/sys/fs/cgroup/memory").is_dir()
        if v2 or v1:
            check("in a control group of its own (memory and processes)", "aios-petal-probe-" in p.get("cgroup", ""), p.get("cgroup"))
            roots = [pathlib.Path("/sys/fs/cgroup")] if v2 else [pathlib.Path("/sys/fs/cgroup/" + c) for c in ("memory", "pids", "cpu")]
            ended = [str(d) for r_ in roots for d in r_.glob("aios-petal-probe-*")]
            run(["probe", str(UID), str(home), "--", "/bin/true"])      # the next petal removes them
            stale = [d for d in ended if pathlib.Path(d).exists()]
            check("an ended petal's control groups are removed by the next one", ended != [] and stale == [], (ended, stale))
        check("not slow to start", took < 30, took)
        # a Nunn program built natively runs inside a petal
        if NUNNC.exists():
            src = tmp / "hello.nn"
            src.write_text('write("/home/out.txt", "நுண் 5")\nprint("petal ok")\n', encoding="utf-8")
            exe = home / "hello"
            subprocess.run([str(NUNNC), "build", str(src), "-o", str(exe)], check=True, capture_output=True)
            os.chown(exe, UID, UID)
            r2 = run(["nunnapp", str(UID), str(home), "--", "/home/hello"])
            check("a native Nunn program runs in a petal", r2.stdout.strip() == "petal ok" and (home / "out.txt").read_text() == "நுண் 5",
                  (r2.returncode, r2.stdout, r2.stderr[-300:]))
            # execute() from a Nunn program, as the agent's RUN does (decision 115)
            src2 = tmp / "runner.nn"
            src2.write_text('let r = execute(["/bin/sh", "%s", "agent", "%d", "%s", "--cpu", "5", "--", "/bin/sh", "-c", '
                            '"id -u; cat /etc/shadow; cat %s"])\nprint(r[0])\nprint(r[1])\n' % (PETAL, UID, home, secret),
                            encoding="utf-8")
            exe2 = tmp / "runner"
            subprocess.run([str(NUNNC), "build", str(src2), "-o", str(exe2)], check=True, capture_output=True)
            r4 = subprocess.run([str(exe2)], capture_output=True, text=True, timeout=120)
            lines4 = r4.stdout.split("\n")
            check("execute() through the petal: its uid, no secrets", lines4[0] != "0" and lines4[1] == str(UID)
                  and "root:" not in r4.stdout and "k\n" not in r4.stdout.split(str(UID), 1)[1], r4.stdout)
        # two petals at once: the second starts while the first runs (review of 18 Dec
        # 2026: the clean-up of ended petals' groups stopped it)
        long_one = subprocess.Popen(["sh", str(PETAL), "first", str(UID), str(home), "--", "/bin/sleep", "6"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.5)
        r5 = run(["second", str(UID), str(home), "--", "/bin/sh", "-c", "echo second ran"])
        first_out = long_one.communicate(timeout=60)
        check("a second petal starts while another runs, and both end well",
              r5.returncode == 0 and "second ran" in r5.stdout and long_one.returncode == 0,
              (r5.returncode, r5.stderr[-300:], long_one.returncode, first_out[1][-300:]))
        # CPU limit: a busy loop is stopped
        r3 = run(["busy", str(UID), str(home), "--cpu", "1", "--", "/bin/sh", "-c", "while :; do :; done"], timeout=60)
        check("--cpu stops a busy loop", r3.returncode != 0, r3.returncode)
        # wall-clock limit: a program that only waits is stopped too (a tool's latency
        # contract, agent RUN)
        t1 = time.time()
        r6 = run(["sleeper", str(UID), str(home), "--wall", "2", "--", "/bin/sleep", "30"], timeout=60)
        check("--wall stops a program that only waits", r6.returncode != 0 and time.time() - t1 < 15,
              (r6.returncode, round(time.time() - t1, 1), r6.stderr[-300:]))
        # (asked again when other work on this machine may have been in the way)
        for _ in range(3):
            part, said = share_beside(home)
            if part > 0.6:
                break
        check("a busy app leaves the owner's programs most of the processor", part > 0.6 and said[0] == 8, (round(part, 2), said))
        # a kernel without control groups (hidden here): lower priority, not to be raised again
        r7 = subprocess.run(["unshare", "--mount", "sh", "-c", 'mount -t tmpfs none /sys/fs/cgroup && exec sh "$@"', "sh", str(PETAL),
                             "low", str(UID), str(home), "--", os.path.realpath(sys.executable), "-I", "-c",
                             "import os\nprint(os.nice(0))\ntry: os.nice(-5)\nexcept OSError: pass\nprint(os.nice(0))"],
                            capture_output=True, text=True, timeout=60)
        check("without control groups: a lower priority, for good", r7.stdout.split() == ["10", "10"], (r7.stdout, r7.stderr[-300:]))
        (home / "terminal.py").write_text(TERMINAL)
        t = in_terminal(["term", str(UID), str(home), "--", os.path.realpath(sys.executable), "-I", "/home/terminal.py"], "/etc")
        said = next((l for l in t.splitlines() if l.startswith("SAID")), "")
        check("types nothing into the owner's terminal", said.startswith("SAID 1 ") and "SHELL READ <owner>" in t, t[-600:])
        check("has no open file it was not given", "FDS []" in said, said or t[-600:])
        check("the terminal's ordinary calls work", "SIZE 4" in t, t[-600:])
        (home / "thief.py").write_text(THIEF)
        for way in ("foreground", "setsid", "notty"):
            t = behind_the_shell(["thief", str(UID), str(home), "--", os.path.realpath(sys.executable), "-I", "/home/thief.py", way])
            check(f"in the background, does not read what the owner types ({way})",
                  "THIEF READY" in t and "STOLEN" not in t and "SHELL GOT b'4711\\n'" in t, t[-600:])
        # bad arguments, each refused before anything runs (status 125, no marker file)
        marker = home / "ran"
        prog = ["--", "/bin/sh", "-c", "echo > /home/ran"]
        link = tmp / "link"; link.symlink_to(home)
        bad = {"uid 0": ["x", "0", str(home)] + prog,
               "a system uid": ["x", "999", str(home)] + prog,
               "uid not a number": ["x", "12a4", str(home)] + prog,
               "a folder that is a link": ["x", str(UID), str(link)] + prog,
               "someone else's folder": ["x", str(UID), str(other)] + prog,
               "a relative folder": ["x", str(UID), "app"] + prog,
               "a bad name": ["X;rm", str(UID), str(home)] + prog,
               "a name starting with -": ["-x", str(UID), str(home)] + prog,
               "a socket outside /run": ["x", str(UID), str(home), "--socket", "/tmp/s"] + prog,
               "a socket that is a file": ["x", str(UID), str(home), "--socket", str(secret)] + prog,
               "a socket path with ..": ["x", str(UID), str(home), "--socket", str(tmp) + "/../" + tmp.name + "/gate.sock"] + prog,
               "--mem 0": ["x", str(UID), str(home), "--mem", "0"] + prog,
               "--wall 0": ["x", str(UID), str(home), "--wall", "0"] + prog,
               "--mem 010 (octal to the shell)": ["x", str(UID), str(home), "--mem", "010"] + prog,
               "--procs 08": ["x", str(UID), str(home), "--procs", "08"] + prog,
               "--inside as the name": ["--inside", str(UID), str(home), "1024", "64", "256", "0", "", "/bin/true", "--",
                                        "/bin/sh", "-c", "echo > /home/ran"],
               "--procs not a number": ["x", str(UID), str(home), "--procs", "1e9"] + prog,
               "an unknown option": ["x", str(UID), str(home), "--net", "1"] + prog,
               "no --": ["x", str(UID), str(home), "/bin/sh", "-c", "echo > /home/ran"],
               "nothing after --": ["x", str(UID), str(home), "--"]}
        for name, args in bad.items():
            rb = run(args)
            check(f"refuses {name}", rb.returncode == 125 and not marker.exists(), (rb.returncode, rb.stderr.strip()))
        # not root: refused. The other user cannot enter the runner's home folder, so the
        # petal is run from a copy in the test's own folder (shortcut: one copy, no more)
        petal_copy = tmp / "aios-petal"
        shutil.copy(PETAL, petal_copy)
        petal_copy.chmod(0o755)
        tmp.chmod(0o755)
        rn = subprocess.run(["sh", str(petal_copy), "x", str(UID), str(home)] + prog, capture_output=True, text=True,
                            preexec_fn=lambda: (os.setgid(UID), os.setuid(UID)))
        check("refuses a caller that is not root", rn.returncode == 125 and not marker.exists(), rn.stderr)
    finally:
        subprocess.run(["pkill", "-9", "-u", str(UID)], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
