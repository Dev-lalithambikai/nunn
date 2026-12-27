#!/usr/bin/env python3
"""Attack lab: the Data Gate service (aios/lotus/aios-gate.nn, decision 85), attacked the
way an app on the same machine, or someone with the disk, could.

  - an app asks to send: the owner is asked first; nothing is allowed before
  - an app tries to decide for itself, to read the rules or the waiting requests
  - an app names another app in its request text (the gate names apps by kernel uid)
  - an app hides personal data (a phone number, an e-mail address, coordinates, a card
    number) in a request that declares none
  - "once" is used twice
  - malformed and very long lines, a connection that sends nothing, bytes that are not
    UTF-8: the gate must keep answering
  - the audit log on disk is changed, has a line taken out, or gets a forged rule: the
    gate refuses to start (nothing may leave)
  - carried requests (path=, decision 154; needs the openssl command): the gate fetches
    over TLS 1.3 only what the owner allowed, from a server whose certificate is for
    the name asked; a GET with data, another method, a path with spaces, a server with
    an untrusted certificate are refused; every carried request is in the audit log
  - behind the owner's back (decision 190; a server of our own that lies, hostile_tls.py):
    personal data in the path, another kind of data or another port under a grant given
    for one kind; a server whose certificate used to stop the gate; a gate killed in the
    middle of a request must not give "once" again; a server that sends a byte now and
    then and an app that never reads its answer must not keep the owner waiting; failed
    connections must not use up the gate's open files
  - one app against all (decision 254): characters whose small letter is two characters,
    refused requests by the hundred, the same question again and again, a long audit log
Apps run as other users when this runs as root; otherwise those checks are skipped.

    python3 tests/attack/fuzz_gate.py
"""
import hashlib, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostile_tls as ht  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"

def talk(path, data, uid=None, timeout=20.0):
    code = ("import socket,sys\n"
            "s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.settimeout(%r);s.connect(%r)\n"
            "s.sendall(sys.stdin.buffer.read())\nout=b''\n"
            "try:\n while not out.endswith(b'\\n'):\n  c=s.recv(65536)\n  if not c: break\n  out+=c\n"
            "except Exception: pass\nsys.stdout.buffer.write(out)\n") % (timeout, str(path))
    pre = (lambda: (os.setgid(uid), os.setuid(uid))) if uid is not None else None
    r = subprocess.run([sys.executable, "-c", code], input=data, capture_output=True, preexec_fn=pre,
                       timeout=timeout + 5)
    return r.stdout.decode(errors="replace").strip()

class Gate:
    def __init__(self, exe, folder, extra=()):
        self.exe, self.folder = exe, folder
        self.log = open(folder.parent / "gate.log", "a")
        # a socket file left by the last run (a stopped gate leaves its socket behind)
        if (folder / "socket").exists():
            os.remove(folder / "socket")
        self.started = time.time() - 1
        self.proc = subprocess.Popen([str(exe), str(folder), "--owner", str(os.getuid())] + list(extra),
                                     stdout=self.log, stderr=subprocess.STDOUT)
        self.sock = folder / "socket"
        for _ in range(200):
            if self.proc.poll() is not None or (self.sock.exists() and self.sock.stat().st_mtime >= self.started):
                break
            time.sleep(0.05)
        for _ in range(100):
            if self.sock.exists() or self.proc.poll() is not None:
                break
            time.sleep(0.05)
        if self.sock.exists():
            os.chmod(folder, 0o755)
            os.chmod(self.sock, 0o777)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.log.close()

def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    os.chmod(tmp, 0o755)
    exe = tmp / "aios-gate"
    b = subprocess.run([str(NUNNC), "build", str(ROOT / "aios" / "lotus" / "aios-gate.nn"), "-o", str(exe)],
                       capture_output=True, text=True)
    if b.returncode:
        sys.exit("could not build aios-gate:\n" + b.stderr)
    folder = tmp / "gate"
    findings, checks = [], 0

    def expect(what, ok):
        nonlocal checks
        checks += 1
        if not ok:
            findings.append(what)

    root = os.geteuid() == 0
    A, B = (1000, 1001) if root else (None, None)
    g = Gate(exe, folder)
    req = b"send to=api.weather.example ip=93.184.216.34 country=US kinds=location bytes=64 every=hour data=12.9716, 77.5946\n"
    r1 = talk(g.sock, req, A)
    expect(f"the first request asks the owner ({r1})", r1.startswith("ask "))
    rid = r1.split()[1] if r1.startswith("ask ") else "r1"
    if root:
        expect("an app cannot decide", talk(g.sock, f"decide {rid} always\n".encode(), A).startswith("deny"))
        expect("an app cannot read the rules", talk(g.sock, b"rules\n", B).startswith("deny"))
        expect("an app cannot read the waiting requests", talk(g.sock, b"pending\n", B).startswith("deny"))
        expect("still waiting after the app's tries", talk(g.sock, req, A).startswith("ask "))
    pending = talk(g.sock, b"pending\n")
    expect(f"the owner sees the request ({pending})", "to=api.weather.example" in pending and "country=US" in pending)
    expect("the owner decides once", talk(g.sock, f"decide {rid} once\n".encode()).startswith("ok"))
    expect("once allows one request", talk(g.sock, req, A) == "allow")
    expect("once is not twice", talk(g.sock, req, A).startswith("ask "))
    if root:
        # B names A in its request: the gate goes by the kernel's uid
        r = talk(g.sock, b"send to=api.weather.example country=US kinds=location bytes=80 every=hour data=app=uid-1000\n", B)
        expect(f"another app is not covered by A's grant ({r})", r.startswith("ask "))
    hidden = [b"ring +44 20 7946 0958", b"mail anna.k@example.org", b"at 51.5007, -0.1246", b"pay 4111 1111 1111 1111",
              b"mac 3c:22:fb:91:0a:7e"]
    for h in hidden:
        r = talk(g.sock, b"send to=cdn.example.com country=DE kinds=none bytes=100 every=once data=" + h + b"\n", A)
        expect(f"hidden data refused: {h!r} ({r})", r.startswith("deny the data holds kinds it did not declare"))
    for junk in [b"\xff\xfe\xc3(\n", b"send\n", b"send to=\n", b"send " + b"x" * 20000 + b"\n", b"no newline",
                 b"send to=a.com country=IN kinds=none bytes=99999999999999999 every=once\n", b"\n"]:
        try:
            talk(g.sock, junk, A, timeout=5)
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_UNIX)
        s.connect(str(g.sock))   # sends nothing
        time.sleep(0.2)
    except OSError:
        pass
    expect("the gate answers after junk", talk(g.sock, b"verify\n") == "ok" and g.proc.poll() is None)
    g.stop()

    # the audit log on disk
    log = folder / "log.txt"
    good = log.read_text()
    lines = good.splitlines()
    expect(f"requests were logged ({len(lines)} lines)", len(lines) >= 8)
    g = Gate(exe, folder)
    expect("the gate restarts on its own log", g.sock.exists() and talk(g.sock, b"verify\n") == "ok")
    expect("the owner's once-grant was used up before the restart", talk(g.sock, req, A).startswith("ask "))
    g.stop()
    good = log.read_text()
    lines = good.splitlines()
    rule_at = next(i for i, l in enumerate(lines) if " rule " in l)
    tampered = {
        "a changed line": lines[:2] + [lines[2] + " rule=always"] + lines[3:],
        "a line taken out": lines[:rule_at] + lines[rule_at + 1:],
        "a forged rule at the end": lines + [f"{len(lines) + 1} {lines[-1].split()[1]} rule uid-1001|api.weather.example always"],
        "two lines swapped": [lines[1], lines[0]] + lines[2:],
    }
    for name, ls in tampered.items():
        log.write_text("\n".join(ls) + "\n")
        g = Gate(exe, folder)
        time.sleep(0.3)
        out = (folder.parent / "gate.log").read_text()
        expect(f"{name}: the gate refuses to start", not g.sock.exists() and "was changed" in out.splitlines()[-1])
        g.stop()
    log.write_text(good)
    if shutil.which("openssl"):
        carried(exe, tmp, A, expect)
    else:
        print("note: no openssl command, so carried requests were not checked")
    hostile(exe, tmp, A, expect)
    one_against_all(exe, tmp, A, B, expect)
    for f in findings:
        print("FINDING:", f)
    if not root:
        print("note: not root, so apps could not run as other users; those checks were skipped")
    print(f"{checks} checks on the Data Gate, {len(findings)} findings")
    sys.exit(1 if findings else 0)

def one_against_all(exe, tmp, A, B, expect):
    """One app that tries to stop the gate for the others, or to fill the disk with its log
    (decision 254)."""
    folder = tmp / "gate-all"
    g = Gate(exe, folder)
    size = lambda: sum(f.stat().st_size for f in folder.glob("log*.txt"))
    head = "send to=a.example %scountry=%s kinds=none bytes=900 every=once data="
    for what, line in [("in the country", head % ("", "İX") + "x"), ("in the address", head % ("ip=::İ ", "IN") + "x"),
                       ("before an @", head % ("", "IN") + "İ@b.example"), ("in the data", head % ("", "IN") + "İ" * 40),
                       ("in the name", (head % ("", "IN")).replace("a.ex", "İ.ex") + "x")]:
        talk(g.sock, line.encode() + b"\n", A)
        expect(f"the gate still answers after an İ {what}", talk(g.sock, b"verify\n") == "ok")
        if g.proc.poll() is not None:
            g.stop()
            g = Gate(exe, folder)
    # every character there is, before an "@" and in pairs like a network card's address
    every = [c for c in map(chr, range(0x80, 0x110000)) if not 0xD800 <= ord(c) < 0xE000 and (c.lower() != c or c.upper() != c)]
    for i in range(0, len(every), 400):
        talk(g.sock, (head % ("", "IN")).replace("900", "8000").encode() + "@".join(every[i:i + 400]).encode() + b"@\n", A)
    expect("the gate still answers after every letter with a small or capital form", talk(g.sock, b"verify\n") == "ok")
    if A is not None:
        ask = b"send to=b.example country=IN kinds=none bytes=9 every=once data=x\n"
        expect("a question", talk(g.sock, ask, B).startswith("ask "))
        before = size()
        for _ in range(30):
            talk(g.sock, ask, B)
        expect("the same question thirty times more adds nothing to the log", size() == before)
        for _ in range(300):
            talk(g.sock, b"send " + b"x" * 8000 + b"\n", A)
        expect(f"300 refused requests of 8 KB add at most 40 KB to the log ({(size() - before) >> 10} KB)", size() - before < 40960)
        said = talk(g.sock, b"send to=b.example country=IN kinds=none bytes=9 every=once data=+44 20 7946 0958\n", A)
        expect(f"... and are still refused ({said})", said.startswith("deny the data"))
        expect("... and the app may still ask", talk(g.sock, ask, A).startswith("ask "))
        expect("... and another app is still written down", "uid-%d bad-request" % B not in (folder / "log.txt").read_text()
               and talk(g.sock, b"send x\n", B).startswith("deny") and "uid-%d bad-request" % B in (folder / "log.txt").read_text())
        expect("... and the log still verifies", talk(g.sock, b"verify\n") == "ok")
    g.stop()
    # a long log goes on in new files, and the old ones are not written again
    folder = tmp / "gate-long"
    folder.mkdir()
    prev, lines = hashlib.sha512(b"aios-gate-v1").hexdigest(), []
    for i in range(2000):
        t = "deny uid-1 bad-request made-by-the-test"
        prev = hashlib.sha512((prev + " " + t).encode()).hexdigest()
        lines.append(f"{i + 1} {prev} {t}")
    (folder / "log.txt").write_text("\n".join(lines) + "\n")
    old = (folder / "log.txt").stat()
    g = Gate(exe, folder)
    r = talk(g.sock, b"send to=c.example country=IN kinds=none bytes=9 every=once data=x\n", A)
    talk(g.sock, f"decide {(r.split() + ['', ''])[1]} never\n".encode())
    g.stop()
    second = folder / "log-2.txt"
    expect("a full log file is left alone and the next one begun", second.exists() and len(second.read_text().splitlines()) == 2
           and (folder / "log.txt").stat().st_mtime_ns == old.st_mtime_ns)
    g = Gate(exe, folder)
    r = talk(g.sock, b"send to=c.example country=IN kinds=none bytes=9 every=once data=x\n", A)
    expect(f"rules in the second file hold after a restart ({r})", r == "deny the owner never allows this")
    g.stop()
    if second.exists():
        second.rename(folder / "log-3.txt")
        g = Gate(exe, folder)
        time.sleep(0.3)
        expect("a log with a file missing: the gate refuses to start", not g.sock.exists())
        g.stop()

def carried(exe, tmp, A, expect):
    """The gate carrying requests (path=) to a local `openssl s_server` for gate.test."""
    d = tmp / "pki"
    d.mkdir()

    def sh(*cmd):
        subprocess.run(cmd, check=True, capture_output=True)

    def cert(name, cn, ext, issuer=None):
        sh("openssl", "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", str(d / f"{name}.key"))
        (d / f"{name}.cnf").write_text("[v3]\n" + ext + "\n")
        sh("openssl", "req", "-new", "-key", str(d / f"{name}.key"), "-subj", f"/CN={cn}", "-out", str(d / f"{name}.csr"))
        signer = ["-key", str(d / f"{name}.key")] if issuer is None else ["-CA", str(d / f"{issuer}.pem"), "-CAkey", str(d / f"{issuer}.key")]
        sh("openssl", "x509", "-req", "-in", str(d / f"{name}.csr"), "-days", "5", "-extfile", str(d / f"{name}.cnf"),
           "-extensions", "v3", "-out", str(d / f"{name}.pem"), *signer)
    ca = "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign"
    leaf = "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:gate.test"
    cert("root", "Gate Test Root", ca)
    cert("other", "Other Root", ca)
    cert("leaf", "gate.test", leaf, "root")
    cert("bad", "gate.test", leaf, "other")
    # the gate's clock counts whole seconds since the boot, so it may be up to two behind:
    # these brand-new certificates must be valid by it too
    time.sleep(2)
    hosts = d / "hosts"
    hosts.write_text("127.0.0.1 gate.test\n127.0.0.1 untrusted.test\n")

    def server(name):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        p = subprocess.Popen(["openssl", "s_server", "-accept", str(port), "-cert", str(d / f"{name}.pem"), "-key", str(d / f"{name}.key"),
                              "-tls1_3", "-www", "-quiet"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        want = ":%04X" % port
        for _ in range(200):
            with open("/proc/net/tcp") as f:
                if any(want in l.split()[1] and l.split()[3] == "0A" for l in f.readlines()[1:]):
                    break
            time.sleep(0.02)
        return p, port
    good, gport = server("leaf")
    bad, bport = server("bad")
    folder = tmp / "gate2"
    g = Gate(exe, folder, ["--roots", str(d / "root.pem"), "--hosts", str(hosts)])
    try:
        req = f"send to=gate.test country=IN kinds=none bytes=0 every=once path=/ port={gport}\n".encode()
        r = talk(g.sock, req, A, timeout=90)
        expect(f"a carried request asks the owner first ({r[:60]})", r.startswith("ask "))
        rid = r.split()[1] if r.startswith("ask ") else "r1"
        expect("the owner allows it once", talk(g.sock, f"decide {rid} once\n".encode()).startswith("ok"))
        r = talk(g.sock, req, A, timeout=120)
        body = b""
        if r.startswith("reply 200 "):
            try:
                body = bytes.fromhex(r.split()[2]) if len(r.split()) > 2 else b""
            except ValueError:
                body = b""
        expect(f"the gate carries it and gives the server's answer ({r[:80]})", r.startswith("reply 200 ") and b"<HTML>" in body.upper())
        r = talk(g.sock, req, A, timeout=90)
        expect(f"once is not twice for carried requests ({r[:40]})", r.startswith("ask "))
        for line, what in [(f"send to=gate.test country=IN kinds=none bytes=4 every=once path=/ data=abcd port={gport}", "a GET with data"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=/ method=DELETE port={gport}", "another method"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=x port={gport}", "a path without /"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=/ port=99999", "a port too large")]:
            r = talk(g.sock, line.encode() + b"\n", A)
            expect(f"refused: {what} ({r[:60]})", r.startswith("deny"))
        # a server whose certificate the roots do not vouch for
        req = f"send to=untrusted.test country=IN kinds=none bytes=0 every=once path=/ port={bport}\n".encode()
        r = talk(g.sock, req, A, timeout=90)
        rid = r.split()[1] if r.startswith("ask ") else "r1"
        talk(g.sock, f"decide {rid} always\n".encode())
        r = talk(g.sock, req, A, timeout=120)
        expect(f"an untrusted server is refused ({r[:90]})", r.startswith("deny could not reach untrusted.test"))
        log = (folder / "log.txt").read_text() if (folder / "log.txt").exists() else ""
        g.stop()
        log = (folder / "log.txt").read_text()
        expect("the carried requests are in the audit log", " carried " in log and "status=200" in log and "failed=" in log)
    finally:
        g.stop()
        for p in (good, bad):
            p.kill()
            p.wait()

def hostile(exe, tmp, A, expect):
    """Apps and servers working together against the gate and the owner."""
    d = tmp / "hostile"
    d.mkdir()
    pki = ht.PKI("gate.test")
    (d / "root.pem").write_text(ht.pem(pki.root))
    (d / "hosts").write_text("127.0.0.1 gate.test\n")

    def honest(c, body=b"hello"):
        c.handshake()
        c.get_request()
        c.answer(body)
        c.bye()

    def big(c):
        c.handshake()
        c.get_request()
        c.record(23, b"HTTP/1.0 200 ok\r\n\r\n")
        for _ in range(16):
            c.record(23, b"x" * 16000)
        c.bye()

    def slow(c):
        c.handshake()
        c.get_request()
        for b in c.sealed(bytes(60)):
            c.raw(bytes([b]))
            time.sleep(1)

    def crash(c):
        # keyUsage of 40 bytes: once too big a number for the reader, which stopped the gate
        usage = ht.ext("2.5.29.15", ht.tlv(3, b"\0" + b"\xff" * 40))
        c.handshake([pki.make_leaf(exts=[ht.BC_LEAF, usage, ht.eku(ht.SERVER_AUTH), ht.san("gate.test")])])
        c.get_request()

    def thief(c):
        # a certificate for gate.test under a root of its own
        k = ht.Key()
        c.handshake([pki.make_leaf(signer=k)])
        c.get_request()

    servers = {f.__name__: ht.Server(pki, f) for f in (honest, big, slow, crash, thief)}
    hang_up = ht.Server(pki, lambda c: c.read_record() and c.s.close())
    folder = tmp / "gate3"
    options = ["--roots", str(d / "root.pem"), "--hosts", str(d / "hosts"), "--patience", "15"]
    g = Gate(exe, folder, options)

    def request(server, kinds="none", path="/", size=None, rest=""):
        size = len(path) - 1 if size is None else size
        return f"send to=gate.test country=IN kinds={kinds} bytes={size} every=once path={path} port={server.port}{rest}\n".encode()

    def allow(req, answer):
        r = talk(g.sock, req, A, timeout=90)
        if r.startswith("ask "):
            talk(g.sock, f"decide {r.split()[1]} {answer}\n".encode())
        else:
            expect(f"the owner is asked first ({r[:80]})", False)
    try:
        s = servers["honest"]
        allow(request(s), "always")
        r = talk(g.sock, request(s), A, timeout=90)
        expect(f"an honest server is reached ({r[:80]})", r == "reply 200 " + b"hello".hex())
        for path in ["/?mail=anna.k@example.org", "/?mail=anna.k%40example.org", "/w?lat=12.9716&lon=77.5946", "/?tel=%2B44+20+7946+0958"]:
            r = talk(g.sock, request(s, path=path), A, timeout=90)
            expect(f"personal data in the path is refused: {path} ({r[:60]})", r.startswith("deny the data holds"))
        r = talk(g.sock, request(s, path="/" + "a" * 50, size=0), A)
        expect(f"a path longer than bytes= says is refused ({r[:60]})", r.startswith("deny the data is longer"))
        r = talk(g.sock, request(s, kinds="health", rest=" method=POST data="), A)
        expect(f"another kind of data under 'always' asks again ({r[:60]})", r.startswith("ask "))
        r = talk(g.sock, request(servers["thief"]), A)
        expect(f"another port under 'always' asks again ({r[:60]})", r.startswith("ask "))
        expect("nothing of these reached the server", len(s.got) == 1 and not servers["thief"].got)

        allow(request(servers["thief"], size=1), "always")
        r = talk(g.sock, request(servers["thief"]), A, timeout=90)
        expect(f"a false certificate is refused ({r[:90]})", r.startswith("deny could not reach"))
        time.sleep(0.5)
        expect("and that server never saw the request", servers["thief"].got and not any(c.request for c in servers["thief"].got))

        allow(request(servers["crash"]), "always")
        r = talk(g.sock, request(servers["crash"]), A, timeout=90)
        expect(f"a certificate made to stop the gate is refused ({r[:90]})", r.startswith("deny could not reach") and g.proc.poll() is None)
        if g.proc.poll() is not None:
            g.stop()
            g = Gate(exe, folder, options)

        allow(request(hang_up), "always")
        fds = lambda: len(os.listdir(f"/proc/{g.proc.pid}/fd"))
        talk(g.sock, request(hang_up), A, timeout=90)
        before = fds()
        for _ in range(12):
            talk(g.sock, request(hang_up), A, timeout=90)
        expect(f"failed connections leave no open files ({before} -> {fds()})", fds() <= before)

        # answers that are not HTTP, or hardly: refused or passed on, but the gate goes on
        for answer in [b"", b"HTTP/1.0", b"HTTP/1.0 200 ok\r\n", b"\r\n\r\n", b"HTTP/1.0 2\r\n\r\n", b"HTTP/1.0 2x0 ok\r\n\r\nhi", b"HTTP/1.0 999 ok\r\n\r\nhi",
                       b"\0" * 40 + b"\r\n\r\n", b"HTTP/1.0 200 ok\r\n" + b"x" * 5000 + b"\r\n\r\n", b"HTTP/1.0 200 ok\r\n\r\n" + b"x" * 280000]:
            def odd(c, answer=answer):
                c.handshake()
                c.get_request()
                for i in range(0, len(answer), 16000):
                    c.record(23, answer[i:i + 16000])
                c.bye()
            srv = ht.Server(pki, odd)
            allow(request(srv), "always")
            r = talk(g.sock, request(srv), A, timeout=90)
            srv.stop()
            whole = len(answer) > 5000 and len(answer) < 10000
            expect(f"an odd answer {answer[:24]!r} ({len(answer)} bytes): {r[:50]}",
                   (r == "reply 200" if whole else r.startswith("deny the answer")) and g.proc.poll() is None)

        def owner_waits(what, start):
            """start() keeps the gate busy; how long until the owner gets an answer?"""
            t = threading.Thread(target=start, daemon=True)
            t.start()
            time.sleep(4)
            t0 = time.time()
            ok = talk(g.sock, b"verify\n", timeout=80) == "ok"
            expect(f"{what}: the owner is answered ({time.time() - t0:.0f} s)", ok and time.time() - t0 < 70)
        allow(request(servers["slow"]), "always")
        owner_waits("a server that sends a byte a second", lambda: talk(g.sock, request(servers["slow"]), A, timeout=100))

        allow(request(servers["big"]), "always")

        def never_reads():
            c = socket.socket(socket.AF_UNIX)
            c.connect(str(g.sock))
            c.sendall(request(servers["big"]))
            time.sleep(90)
            c.close()
        # (this app runs as the owner's user here, so the owner allows that one too)
        r = talk(g.sock, request(servers["big"]))
        if r.startswith("ask "):
            talk(g.sock, f"decide {r.split()[1]} always\n".encode())
        owner_waits("an app that never reads its answer", never_reads)

        # many at once: silent connections, and slow requests waiting in a row
        many = ("import socket, time\n"
                "def one(line):\n"
                " c = socket.socket(socket.AF_UNIX)\n"
                " try:\n  c.connect(%r)\n  c.sendall(line)\n except OSError: pass\n return c\n"
                "held = [one(b'') for _ in range(60)] + [one(%r) for _ in range(6)]\n"
                "time.sleep(100)\n") % (str(g.sock), request(servers["slow"]))
        if A is not None:       # (the connections of the owner's own programs are not held back)
            crowd = subprocess.Popen([sys.executable, "-c", many], preexec_fn=lambda: (os.setgid(A), os.setuid(A)))
            time.sleep(3)
            waits = []
            for _ in range(3):
                t1 = time.time()
                ok = talk(g.sock, b"verify\n", timeout=80) == "ok"
                waits.append(time.time() - t1 if ok else 999)
            expect(f"60 silent connections and 6 slow requests: the owner is answered {[round(w) for w in waits]} s", max(waits) < 60)
            crowd.kill()
            crowd.wait()

        # "once", with the gate killed while it carries the request
        req = request(servers["slow"], kinds="files")
        allow(req, "once")
        t = threading.Thread(target=lambda: talk(g.sock, req, A, timeout=90), daemon=True)
        t.start()
        seen = len(servers["slow"].got)
        for _ in range(100):
            if any(c.request for c in servers["slow"].got[seen:]) or len(servers["slow"].got) > seen and servers["slow"].got[-1].request:
                break
            time.sleep(0.1)
        g.proc.kill()
        g.proc.wait()
        t.join(10)
        g.stop()
        g = Gate(exe, folder, options)
        r = talk(g.sock, req, A, timeout=90)
        expect(f"'once' stays used up when the gate is killed half way ({r[:60]})", r.startswith("ask "))
        expect("the log still verifies", talk(g.sock, b"verify\n") == "ok")
        for f, s in servers.items():
            expect(f"the {f} server itself made no mistake {s.errors[:1]}", not s.errors)
    finally:
        g.stop()
        for s in list(servers.values()) + [hang_up]:
            s.stop()


if __name__ == "__main__":
    main()
