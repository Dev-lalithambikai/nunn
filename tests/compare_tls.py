#!/usr/bin/env python3
"""The network edge's TLS 1.3 client (aios/lotus/tls.nn; decision 153) against OpenSSL's
`openssl s_server`.

1. Handshakes: every cipher suite the client offers (TLS_AES_256_GCM_SHA384,
   TLS_CHACHA20_POLY1305_SHA256) with ECDSA P-256, P-521, ECDSA P-384 (behind an intermediate)
   and RSA (RSA-PSS handshake signatures) server certificates; the client sends a
   request and must get the server's whole answer (`-www`'s status page) and a proper
   close_notify.
2. Refusals: a server offering only TLS 1.2, only TLS_AES_128_GCM_SHA256, only the
   P-256 group, asking for a client certificate, a certificate for another name, a
   certificate under a root not trusted: no connection.
3. A man in the middle: a proxy changes one bit of what the server sends, at random
   places of the handshake and the answer; the client must end with an error every
   time (except a change to the version byte of a record header, which TLS 1.3 says to
   ignore), and never give bytes that were not the server's.
4. With --internet (CI): real servers, checked against the system's roots
   (/etc/ssl/certs/ca-certificates.crt), must answer an HTTP request.

    python3 tests/compare_tls.py [--mutations 40] [--seed 1] [--internet]

Needs the `openssl` command; Nunn runs as a native program.
"""
import argparse, os, pathlib, random, shutil, socket, subprocess, sys, tempfile, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LOTUS = ROOT / "aios" / "lotus"

CLIENT = r"""
import tls
import x509
import owner as og
import bytes as by
// client <host> <port> <roots.pem> <connect-to host> : prints the outcome and the answer
let a = args()
let roots = x509.roots(read(a[2]))
var s = tls.connect_to(a[0], int(a[1]), roots, x509.stamp(og.unix_now()))
if s["error"] != "" {
    print("error:", s["error"])
} else {
    s = tls.send(s, by.utf8("GET / HTTP/1.0\r\nHost: " + a[0] + "\r\nConnection: close\r\n\r\n"))
    var all = []
    var r = tls.receive(s)
    while len(r[1]) > 0 {
        for x in r[1] { push(all, x) }
        r = tls.receive(r[0])
    }
    s = r[0]
    if s["error"] != "" {
        print("error after", len(all), "bytes:", s["error"])
    } else {
        print("answer", len(all), by.hex(by.part(all, 0, 64)))
    }
}
"""


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stderr.decode()}")
    return r.stdout


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    """openssl s_server on a free port for one connection."""
    def __init__(self, d, cert, key, *opts, chain=None):
        self.port = free_port()
        cmd = ["openssl", "s_server", "-accept", str(self.port), "-cert", str(cert), "-key", str(key),
               "-www", "-naccept", "1", "-quiet"] + list(opts)
        if chain:
            cmd += ["-cert_chain", str(chain)]
        self.p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        # wait until it listens (without connecting: -naccept 1 allows one connection)
        want = ":%04X" % self.port
        for _ in range(200):
            with open("/proc/net/tcp") as f:
                if any(want in l.split()[1] and l.split()[3] == "0A" for l in f.readlines()[1:]):
                    break
            time.sleep(0.02)

    def stop(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()


class Proxy(threading.Thread):
    """Passes bytes between the client and a server, changing one bit of the server's
    bytes at position `at`. Records where record headers' version bytes were."""
    def __init__(self, target_port, at, bit):
        super().__init__(daemon=True)
        self.target, self.at, self.bit = target_port, at, bit
        self.ls = socket.socket()
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(1)
        self.port = self.ls.getsockname()[1]
        self.header_version_bytes = set()
        self.changed = False

    def run(self):
        c, _ = self.ls.accept()
        s = socket.create_connection(("127.0.0.1", self.target))

        def up():
            try:
                while True:
                    d = c.recv(65536)
                    if not d:
                        break
                    s.sendall(d)
            except OSError:
                pass
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        threading.Thread(target=up, daemon=True).start()
        seen, next_header, stream = 0, 0, b""
        try:
            while True:
                d = s.recv(65536)
                if not d:
                    break
                stream += d
                while next_header + 5 <= len(stream):
                    self.header_version_bytes.add(next_header + 2)
                    next_header += 5 + int.from_bytes(stream[next_header + 3:next_header + 5], "big")
                if seen <= self.at < seen + len(d):
                    b = bytearray(d)
                    b[self.at - seen] ^= 1 << self.bit
                    d = bytes(b)
                    self.changed = True
                seen += len(d)
                c.sendall(d)
        except OSError:
            pass
        for x in (c, s):
            try:
                x.close()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--internet", action="store_true")
    a = ap.parse_args()
    if not shutil.which("openssl"):
        print("compare_tls: openssl not found, skipped")
        return
    rng = random.Random(a.seed)
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)

        def key(kind, name):
            p = d / f"{name}.key"
            if kind == "rsa":
                sh("openssl", "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(p))
            else:
                sh("openssl", "genpkey", "-algorithm", "EC", "-pkeyopt", f"ec_paramgen_curve:{kind}", "-out", str(p))
            return p

        def cert(name, k, ext, issuer=None, issuer_key=None, cn="x"):
            (d / f"{name}.cnf").write_text("[v3]\n" + ext + "\n")
            sh("openssl", "req", "-new", "-key", str(k), "-subj", f"/CN={cn}", "-out", str(d / f"{name}.csr"))
            cmd = ["openssl", "x509", "-req", "-in", str(d / f"{name}.csr"), "-days", "10", "-sha384",
                   "-extfile", str(d / f"{name}.cnf"), "-extensions", "v3", "-out", str(d / f"{name}.pem")]
            cmd += ["-key", str(k)] if issuer is None else ["-CA", str(issuer), "-CAkey", str(issuer_key)]
            sh(*cmd)
            return d / f"{name}.pem"
        ca = "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign"
        leaf = "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost"
        rk = key("P-384", "root")
        root = cert("root", rk, ca, cn="Test Root")
        ok_ = key("P-256", "other")
        other_root = cert("otherroot", ok_, ca, cn="Other Root")
        ik = key("P-256", "inter")
        inter = cert("inter", ik, ca, root, rk, cn="Test Inter")
        leaves = {}
        for kind in ["P-256", "rsa", "P-521"]:
            k = key(kind, f"leaf{kind}")
            leaves[kind] = (cert(f"leaf{kind}", k, leaf, root, rk), k, None)
        k = key("P-384", "leaf384")
        leaves["P-384 under an intermediate"] = (cert("leaf384", k, leaf, inter, ik), k, inter)
        k = key("P-256", "wrongname")
        wrong = cert("wrongname", k, leaf.replace("DNS:localhost", "DNS:example.org"), root, rk)
        k2 = key("P-256", "untrusted")
        untrusted = cert("untrusted", k2, leaf, other_root, ok_)

        driver = LOTUS / f".compare_tls_{os.getpid()}.nn"
        driver.write_text(CLIENT)
        exe = d / "client"
        try:
            b = subprocess.run([str(NUNNC), "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode:
                sys.exit(b.stderr)
        finally:
            driver.unlink()

        def client(host, port, roots=root):
            r = subprocess.run(EXEC + [str(exe), host, str(port), str(roots)], capture_output=True, text=True, timeout=300)
            return (r.stdout.strip() or r.stderr.strip()[-300:]).splitlines()[-1] if (r.stdout.strip() or r.stderr.strip()) else "nothing"

        # 1. handshakes
        good = 0
        for name, (c, k, chain) in leaves.items():
            for suite in ["TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256"]:
                srv = Server(d, c, k, "-tls1_3", "-ciphersuites", suite, chain=chain)
                out = client("localhost", srv.port)
                srv.stop()
                ok = out.startswith("answer") and out.split(" ")[2].startswith(b"HTTP/1.0 200 ok".hex())
                print(("ok  " if ok else "FAIL"), name, suite, "-", out[:100])
                good += ok
                problems += not ok
        # 2. refusals
        c, k, _ = leaves["P-256"]
        refusals = [
            ("TLS 1.2 only", Server(d, c, k, "-tls1_2"), root),
            ("TLS_AES_128_GCM_SHA256 only", Server(d, c, k, "-tls1_3", "-ciphersuites", "TLS_AES_128_GCM_SHA256"), root),
            ("the P-256 group only", Server(d, c, k, "-tls1_3", "-groups", "P-256"), root),
            ("a client certificate asked for", Server(d, c, k, "-tls1_3", "-Verify", "1"), root),
            ("a certificate for another name", Server(d, wrong, d / "wrongname.key", "-tls1_3"), root),
            ("a root not trusted", Server(d, untrusted, d / "untrusted.key", "-tls1_3"), root),
            ("the intermediate left out", Server(d, leaves["P-384 under an intermediate"][0], leaves["P-384 under an intermediate"][1], "-tls1_3"), root),
        ]
        for name, srv, roots in refusals:
            out = client("localhost", srv.port, roots)
            srv.stop()
            ok = out.startswith("error:")
            print(("ok  " if ok else "FAIL"), "refused:", name, "-", out[:100])
            problems += not ok
        # 3. a man in the middle
        found = 0
        for i in range(a.mutations):
            name = rng.choice(list(leaves))
            c, k, chain = leaves[name]
            suite = rng.choice(["TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256"])
            srv = Server(d, c, k, "-tls1_3", "-ciphersuites", suite, chain=chain)
            at = rng.randrange(0, 4000 if i % 2 else 1500)
            px = Proxy(srv.port, at, rng.randrange(8))
            px.start()
            out = client("localhost", px.port)
            srv.stop()
            px.join(5)
            if not px.changed:
                continue     # the server sent fewer bytes than that
            if out.startswith("error") or out == "nothing":
                continue
            if at in px.header_version_bytes:
                continue     # TLS 1.3: the record version is to be ignored
            found += 1
            print("FINDING: a changed byte", at, "was not noticed:", name, suite, out[:100])
        problems += found
        print(f"man in the middle: {a.mutations} changed bits, {found} not noticed")
        # 4. the internet
        if a.internet:
            sysroots = "/etc/ssl/certs/ca-certificates.crt"
            for host in ["github.com", "huggingface.co", "www.wikipedia.org"]:
                out = client(host, 443, sysroots)
                ok = out.startswith("answer") and out.split(" ")[2].startswith(b"HTTP/1.".hex())
                print(("ok  " if ok else "FAIL"), "internet:", host, "-", out[:100])
                problems += not ok
    print(f"{problems} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
