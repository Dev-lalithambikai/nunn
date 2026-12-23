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
Apps run as other users when this runs as root; otherwise those checks are skipped.

    python3 tests/attack/fuzz_gate.py
"""
import os, pathlib, shutil, socket, subprocess, sys, tempfile, time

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
    for f in findings:
        print("FINDING:", f)
    if not root:
        print("note: not root, so apps could not run as other users; those checks were skipped")
    print(f"{checks} checks on the Data Gate, {len(findings)} findings")
    sys.exit(1 if findings else 0)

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
        r = talk(g.sock, req, A, timeout=60)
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
        r = talk(g.sock, req, A, timeout=60)
        expect(f"once is not twice for carried requests ({r[:40]})", r.startswith("ask "))
        for line, what in [(f"send to=gate.test country=IN kinds=none bytes=4 every=once path=/ data=abcd port={gport}", "a GET with data"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=/ method=DELETE port={gport}", "another method"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=x port={gport}", "a path without /"),
                           (f"send to=gate.test country=IN kinds=none bytes=0 every=once path=/ port=99999", "a port too large")]:
            r = talk(g.sock, line.encode() + b"\n", A)
            expect(f"refused: {what} ({r[:60]})", r.startswith("deny"))
        # a server whose certificate the roots do not vouch for
        req = f"send to=untrusted.test country=IN kinds=none bytes=0 every=once path=/ port={bport}\n".encode()
        r = talk(g.sock, req, A, timeout=60)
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


if __name__ == "__main__":
    main()
