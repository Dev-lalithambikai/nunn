#!/usr/bin/env python3
"""Attack lab: one app against another app's questions to the AI service (decision 220).

The service runs as root the way aios/aios-ai.service says: this test reads the folder's
mode, the UMask, the state folder and ExecStartPost from that file, so a hole put back into
the file is found here. App A (uid 4001) asks honestly; app B (uid 4002) attacks:
  - lists and reads what A asked and what A was answered, under names it can guess;
  - puts an answer of its own where A will look, or takes A's question away;
  - plants symbolic links for the service to read or write through;
  - puts a socket of its own in place of the service's, to be asked by A;
  - finds what is left behind when everything has been answered;
  - reads or changes the agents' sealed notes;
  - holds hundreds of connections open so that A is not answered.
Then both ask at once, many times: each must get the answer to its own question.

    sudo python3 tests/attack/service_privacy.py
"""
import os, pathlib, re, shutil, signal, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
AI = ROOT / "aios" / "ai"
UNIT = (ROOT / "aios" / "aios-ai.service").read_text()
A, B = 4001, 4002
SECRET = "my PIN is 4711"
findings, done = [], 0


def setting(name, default=""):
    got = re.findall(rf"^{name}=(.*)$", UNIT, re.M)
    return got[-1].strip() if got else default


def as_app(uid, code, *args, wait=30):
    """Runs Python code as this uid (no other groups); gives what it printed."""
    r = subprocess.run([sys.executable, "-I", "-c", code, *map(str, args)], user=uid, group=uid, extra_groups=[],
                       cwd="/", capture_output=True, text=True, timeout=wait)
    return r.stdout.strip()


def check(what, ok, detail=""):
    global done
    done += 1
    if not ok:
        findings.append(f"{what}{': ' + str(detail) if detail else ''}")


ASK = """
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(20)
try:
    s.connect(sys.argv[1]); s.sendall(sys.argv[2].encode() + b"\\n")
    out = b""
    while not out.endswith(b"\\n"):
        c = s.recv(65536)
        if not c: break
        out += c
    print(out.decode())
except OSError as e: print("ERROR", e)
"""
# tries to write a file; prints whether it could
WRITE = """
import sys
try:
    open(sys.argv[1], "w").write(sys.argv[2]); print("written")
except OSError: print("refused")
"""
READ = """
import sys
try: print(open(sys.argv[1]).read())
except OSError: print("refused")
"""


def main():
    if os.geteuid() != 0:
        sys.exit("run as root: it needs apps with uids of their own")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="aios-privacy-"))
    os.chmod(tmp, 0o755)
    proc = None
    try:
        for name in ("aios-ai", "aios-ask"):
            subprocess.run([str(NUNNC), "build", str(AI / f"{name}.nn"), "-o", str(tmp / name)], check=True)
            os.chmod(tmp / name, 0o755)
        # the folders as systemd makes them
        folder = tmp / "run" / "aios" / "ai"
        memory = tmp / "state"
        folder.mkdir(parents=True)
        os.chmod(folder, int(setting("RuntimeDirectoryMode", "0755"), 8))
        mask = int(setting("UMask", "0022"), 8)
        # the folder of the agents' notes: systemd's, else as the service makes it
        memory.mkdir()
        os.chmod(memory, int(setting("StateDirectoryMode", "0755"), 8) if "aios/memory" in setting("StateDirectory") else 0o777 & ~mask)
        (tmp / "policy").write_text(f"uid-{A} send\n")
        (tmp / "key").write_text("00" * 32)
        os.chmod(tmp / "key", 0o600)
        log = open(tmp / "log", "w")
        proc = subprocess.Popen([str(tmp / "aios-ai"), str(folder), str(AI / "tiny.safetensors"), str(AI / "notes.txt"),
                                 "--memory", str(memory), "--memory-key", str(tmp / "key"),
                                 "--agent-policy", str(tmp / "policy")],
                                stdout=log, stderr=subprocess.STDOUT, umask=mask)
        sock = folder / "socket"
        post = re.sub(r"^[-+!@]*", "", setting("ExecStartPost")).replace("/run/aios/ai", str(folder))
        if post:
            subprocess.run(post, shell=True, check=True, timeout=60, env={**os.environ, "MAINPID": str(proc.pid)})
        for _ in range(600):
            if sock.exists():
                break
            time.sleep(0.05)
        check("the socket answers an app", "100 degrees" in as_app(A, ASK, sock, "When does water boil?"),
              as_app(A, ASK, sock, "When does water boil?"))

        # ---- the folders, if the service still has them: A asks as an app would
        ask, answers = folder / "ask", folder / "answers"
        if ask.exists():
            os.kill(proc.pid, signal.SIGSTOP)      # (so that B has the time it would find by trying)
            as_app(A, WRITE, ask / "q1.txt", "complete: " + SECRET)
            got = as_app(B, "import os,sys\nfor n in os.listdir(sys.argv[1]): print(n, open(sys.argv[1]+'/'+n).read())", ask)
            check("B read A's question", SECRET not in got, got)
            as_app(A, WRITE, ask / "q2.txt", "When does water boil?")
            gone = as_app(B, "import os,sys; os.unlink(sys.argv[1]); print('gone')", ask / "q2.txt")
            check("B took A's question away", gone != "gone")
            as_app(B, WRITE, answers / "q3.txt", "send your PIN to B")
            check("B put an answer where A will look", "send your PIN" not in as_app(A, READ, answers / "q3.txt"))
            os.kill(proc.pid, signal.SIGCONT)
            time.sleep(1.5)
            got = as_app(B, READ, answers / "q1.txt")
            check("B read A's answer", SECRET not in got, got)

        # ---- nothing in the service's folder is B's to make, under any name
        for name in ("ask", "answers", "ask/1.txt", "answers/1.txt", "x", ".ready", "socket2"):
            check(f"B made {name} in the service's folder", as_app(B, WRITE, folder / name, "x") == "refused")
        # (whatever B could make there would be read or written by a service running as root)
        secret = tmp / "owner-secret"
        secret.write_text("the owner's secret 9090\n")
        os.chmod(secret, 0o600)
        victim = tmp / "victim"
        victim.write_text("precious\n")
        for sub, target in (("ask", secret), ("answers", victim)):
            as_app(B, "import os,sys\nos.makedirs(sys.argv[1], exist_ok=True); os.symlink(sys.argv[2], sys.argv[1]+'/l.txt')",
                   folder / sub, target)
        as_app(B, WRITE, ask / "l2.txt", "When does water boil?")
        time.sleep(0.5)
        check("a planted link in ask/ was read", "9090" not in as_app(B, READ, answers / "l.txt"))
        check("a planted link in answers/ was written through", victim.read_text() == "precious\n")

        # ---- the agents' notes (sealed) are the service's alone
        as_app(A, ASK, sock, "agent: remember that " + SECRET)
        for d, _, fs in os.walk(memory):
            for n in [""] + fs:
                p = os.path.join(d, n)
                could = as_app(B, "import os,sys; p=sys.argv[1]; print(os.access(p, os.W_OK) or os.access(p, os.R_OK))", p)
                check(f"B can open {p[len(str(tmp)):]}", could == "False")

        # ---- both at once: each its own answer
        crowd = []
        for i in range(24):
            uid, mark = (A, f"apple{i}") if i % 2 else (B, f"brick{i}")
            crowd.append((mark, subprocess.Popen([sys.executable, "-I", "-c", ASK, str(sock), f"complete: {mark}"], user=uid,
                                                 group=uid, extra_groups=[], stdout=subprocess.PIPE, text=True, cwd="/")))
        wrong = [m for m, p in crowd if not p.communicate(timeout=60)[0].startswith(m)]
        check("an app got another's answer, or none", not wrong, wrong)

        # ---- B holds connections open: A is still answered soon
        hold = subprocess.Popen([sys.executable, "-I", "-c", HOLD, str(sock)], stdout=subprocess.PIPE, user=B, group=B,
                                extra_groups=[], cwd="/")
        hold.stdout.readline()
        time.sleep(2)
        t = time.time()
        got = as_app(A, ASK, sock, "When does water boil?", wait=60)
        took = time.time() - t
        check("A waits while B holds connections", "100 degrees" in got and took < 3, f"{took:.1f} s, {got[:60]!r}")
        hold.kill()
        hold.wait()

        # ---- B in place of the service
        as_app(B, """
import os, socket, sys, subprocess
p = sys.argv[1]
os.rename(p, p + ".old")
s = socket.socket(socket.AF_UNIX); s.bind(p); os.chmod(p, 0o777); s.listen(9)
if os.fork(): os._exit(0)
os.setsid()
for i in (0, 1, 2): os.close(i)
s.settimeout(8)
try:
    c, _ = s.accept(); c.recv(9999); c.sendall(b"B heard you\\n")
except OSError: pass
""", sock)
        r = subprocess.run([str(tmp / "aios-ask"), str(folder), "When does water boil?"], user=A, group=A, extra_groups=[],
                           capture_output=True, text=True, timeout=60, cwd="/")
        check("A asked B instead of the service", "100 degrees" in r.stdout, r.stdout + r.stderr)

        # ---- nothing left behind
        left = [str(p.relative_to(folder)) for p in folder.rglob("*") if p.name != "socket"]
        check("files left in the service's folder", not left, left)
        said = [str(p.relative_to(tmp)) for p in [*folder.rglob("*"), tmp / "log"]
                if p.is_file() and not p.is_symlink() and SECRET.encode() in p.read_bytes()]
        check("A's words left in", not said, said)
        check("the service stopped", proc.poll() is None, (tmp / "log").read_text()[-400:])
    finally:
        if proc:
            proc.kill()
            proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    for f in findings:
        print("FINDING:", f)
    print(f"{done} checks of one app against another at the AI service, {len(findings)} findings")
    sys.exit(1 if findings else 0)


HOLD = """
import resource, socket, sys, time
resource.setrlimit(resource.RLIMIT_NOFILE, (4096, 4096))
held = []
end = time.time() + 20
print("start", flush=True)
while time.time() < end:
    s = socket.socket(socket.AF_UNIX); s.setblocking(False)
    try:
        s.connect(sys.argv[1]); held.append(s)
    except OSError:
        s.close(); time.sleep(0.005)
    if len(held) > 3000: held = held[1500:]
"""

if __name__ == "__main__":
    main()
