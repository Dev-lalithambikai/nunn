#!/usr/bin/env python3
"""The network edge's certificate checks (aios/lotus/x509.nn, rsa.nn, ecdsa.nn,
bignum.nn; decision 153) against OpenSSL's command-line tool.

1. Signatures: OpenSSL signs random messages with RSA (2048, 3072 and 4096 bits;
   PKCS #1 v1.5 and PSS with SHA-256/384/512) and ECDSA (P-256, P-384); Nunn must accept
   each and refuse it with one bit of the message or the signature changed.
2. Chains: a small test PKI made with `openssl req` / `openssl x509` (RSA and EC roots,
   intermediates and leaves, PSS signatures, wildcards, path lengths, expiry, a critical
   extension no one knows, a client-only certificate, a missing intermediate, a forged
   signature, an untrusted root); for each case Nunn's answer (accept / refuse) must be
   `openssl verify -x509_strict -purpose sslserver -verify_hostname`'s.
3. Broken chains: bytes of good chains changed at random; Nunn must never stop with an
   error and never accept a chain OpenSSL refuses.
4. The system's root bundle (/etc/ssl/certs/ca-certificates.crt) is read: every root
   must parse (a few are allowed to fail, for keys no TLS server uses).

    python3 tests/compare_pki.py [--mutations 300] [--seed 1]

Needs the `openssl` command (no Python package). Nunn runs as a native program.
"""
import argparse, os, pathlib, random, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LOTUS = ROOT / "aios" / "lotus"

DRIVER = r"""
import bytes as by
import bignum as bn
import rsa
import ecdsa as ec
import x509
import sha2
let given = args()
let roots = x509.roots(read(given[1]))
for line in lines(read(given[0])) {
    if line != "" {
        let f = split(line, " ")
        if f[0] == "rsa" {
            // rsa <pkcs1|pss> <hash> <n> <e> <sig> <msg>
            let h = sha2.hash(f[2], by.from_hex(f[6]))
            var ok = false
            if f[1] == "pkcs1" { ok = rsa.verify_pkcs1(bn.from_hex(f[3]), bn.from_hex(f[4]), by.from_hex(f[5]), f[2], h) }
            else { ok = rsa.verify_pss(bn.from_hex(f[3]), bn.from_hex(f[4]), by.from_hex(f[5]), f[2], h, sha2.hash_size(f[2])) }
            print(ok)
        } else if f[0] == "ecdsa" {
            // ecdsa <curve> <hash> <point> <der sig> <msg>
            let c = ec.curve(f[1])
            let rs = x509.ecdsa_sig(by.from_hex(f[4]))
            if rs == none { print(false) }
            else { print(ec.verify(c, ec.public_key(c, by.from_hex(f[3])), sha2.hash(f[2], by.from_hex(f[5])), rs[0], rs[1])) }
        } else if f[0] == "chain" {
            // chain <host> <now YYYYMMDDHHMMSS> <der,der,...>
            var ders = []
            for h in split(f[3], ",") { push(ders, by.from_hex(h)) }
            let why = x509.check_chain(ders, f[1], roots, int(f[2]))
            if why == "" { print("accept") } else { print("refuse " + why) }
        } else if f[0] == "stamp" {
            print(x509.stamp(int(f[1])))
        }
    }
}
"""


def sh(*cmd, input=None):
    r = subprocess.run(cmd, capture_output=True, input=input)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stderr.decode()}")
    return r.stdout


class PKI:
    def __init__(self, d):
        self.d = pathlib.Path(d)
        self.n = 0

    def key(self, kind):
        self.n += 1
        p = self.d / f"k{self.n}.pem"
        if kind.startswith("rsa"):
            sh("openssl", "genpkey", "-algorithm", "RSA", "-pkeyopt", f"rsa_keygen_bits:{kind[3:]}", "-out", str(p))
        else:
            sh("openssl", "genpkey", "-algorithm", "EC", "-pkeyopt", f"ec_paramgen_curve:{kind}", "-out", str(p))
        return p

    def cert(self, name, key, issuer=None, issuer_key=None, ext="", days=30, digest="sha256", pss=False):
        """A certificate for key named CN=name, signed by issuer (self-signed if None)."""
        self.n += 1
        csr = self.d / f"c{self.n}.csr"
        out = self.d / f"c{self.n}.pem"
        cnf = self.d / f"c{self.n}.cnf"
        cnf.write_text("[v3]\n" + ext + "\n")
        sh("openssl", "req", "-new", "-key", str(key), "-subj", f"/CN={name}", "-out", str(csr))
        cmd = ["openssl", "x509", "-req", "-in", str(csr), "-days", str(days), f"-{digest}",
               "-extfile", str(cnf), "-extensions", "v3", "-out", str(out), "-set_serial", str(1000 + self.n)]
        if issuer is None:
            cmd += ["-key", str(key)]
        else:
            cmd += ["-CA", str(issuer), "-CAkey", str(issuer_key)]
        if pss:
            cmd += ["-sigopt", "rsa_padding_mode:pss", "-sigopt", "rsa_pss_saltlen:digest"]
        sh(*cmd)
        return out


def der_hex(pem):
    return sh("openssl", "x509", "-in", str(pem), "-outform", "DER").hex()


CA = "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign"
LEAF = "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not shutil.which("openssl"):
        print("compare_pki: openssl not found, skipped")
        return
    rng = random.Random(a.seed)
    cases, want = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        pki = PKI(tmp)
        # 1. signatures
        for kind in ["rsa2048", "rsa2049", "rsa2055", "rsa3072", "rsa4096", "P-256", "P-384", "P-521"]:
            k = pki.key(kind)
            pub = sh("openssl", "pkey", "-in", str(k), "-pubout", "-outform", "DER")
            for h in ["sha256", "sha384", "sha512"]:
                for pad in (["pkcs1", "pss"] if kind.startswith("rsa") else ["ec"]):
                    msg = rng.randbytes(rng.randrange(1, 200))
                    mf = tmp / "m.bin"
                    mf.write_bytes(msg)
                    opts = ["-sigopt", "rsa_padding_mode:pss", "-sigopt", "rsa_pss_saltlen:digest"] if pad == "pss" else []
                    sig = sh("openssl", "dgst", f"-{h}", "-sign", str(k), *opts, str(mf))
                    variants = [(msg, sig, "true")]
                    m2 = bytearray(msg + b"x")
                    m2[rng.randrange(len(m2))] ^= 1 << rng.randrange(8)
                    s2 = bytearray(sig)
                    s2[rng.randrange(len(s2))] ^= 1 << rng.randrange(8)
                    variants += [(bytes(m2), sig, "false"), (msg, bytes(s2), "false")]
                    for m, s, w in variants:
                        if kind.startswith("rsa"):
                            mod = sh("openssl", "rsa", "-in", str(k), "-noout", "-modulus").decode().strip().split("=")[1]
                            cases.append(f"rsa {pad} {h} {mod} 010001 {s.hex()} {m.hex()}")
                        else:
                            point = pub[-{"P-256": 65, "P-384": 97, "P-521": 133}[kind]:].hex()
                            cases.append(f"ecdsa {kind} {h} {point} {s.hex()} {m.hex()}")
                        want.append(w)

        # 2. chains
        ka, kb, kc = pki.key("rsa3072"), pki.key("P-384"), pki.key("P-256")
        root_a = pki.cert("Test Root A", ka, ext=CA, days=3650)
        root_b = pki.cert("Test Root B", kb, ext=CA, days=3650, digest="sha384")
        root_c = pki.cert("Untrusted Root", kc, ext=CA, days=3650)
        kd = pki.key("P-521")
        root_d = pki.cert("Test Root D", kd, ext=CA, days=3650, digest="sha512")
        ki1, ki2, ki3, ki4 = pki.key("P-256"), pki.key("rsa2048"), pki.key("P-256"), pki.key("P-256")
        int1 = pki.cert("Inter 1", ki1, root_a, ka, ext=CA, days=365)
        int2 = pki.cert("Inter 2", ki2, root_b, kb, ext=CA + "\n", days=365, digest="sha384")
        int0 = pki.cert("Inter Zero", ki3, root_a, ka, ext="basicConstraints=critical,CA:TRUE,pathlen:0\nkeyUsage=critical,keyCertSign", days=365)
        int_sub = pki.cert("Inter Sub", ki4, int0, ki3, ext=CA, days=365)
        kl = [pki.key(x) for x in ["P-256", "rsa2048", "P-384", "P-256", "P-256", "P-256", "P-256", "rsa2048", "P-256"]]
        san = "\nsubjectAltName=DNS:test.example,DNS:*.wild.example"
        leaf1 = pki.cert("leaf1", kl[0], int1, ki1, ext=LEAF + san)
        leaf2 = pki.cert("leaf2", kl[1], int2, ki2, ext=LEAF + san, digest="sha512")
        leaf3 = pki.cert("leaf3", kl[2], root_a, ka, ext=LEAF + san, pss=True, digest="sha384")
        leaf_sub = pki.cert("leafsub", kl[3], int_sub, ki4, ext=LEAF + san)
        leaf_crit = pki.cert("leafcrit", kl[4], int1, ki1, ext=LEAF + san + "\n1.2.3.4=critical,DER:0500")
        leaf_client = pki.cert("leafclient", kl[5], int1, ki1,
                               ext="basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=clientAuth" + san)
        leaf_rsa_inter = pki.cert("leaf4", kl[7], int1, ki1, ext=LEAF + san)
        leaf_untrusted = pki.cert("leaf5", kl[8], root_c, kc, ext=LEAF + san)
        leaf_p521 = pki.cert("leaf8", pki.key("P-521"), root_d, kd, ext=LEAF + san, digest="sha512")
        # a leaf under "Not A CA", really signed by its key
        kn = pki.key("P-256")
        notca2 = pki.cert("Not A CA 2", kn, root_a, ka, ext="basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyCertSign", days=365)
        leaf_under_notca = pki.cert("leaf6", pki.key("P-256"), notca2, kn, ext=LEAF + san)
        # a forged leaf: issuer name "Inter 1" but signed by another key
        kf = pki.key("P-256")
        fake_int = pki.cert("Inter 1", kf, root_c, kc, ext=CA, days=365)
        leaf_forged = pki.cert("leaf7", pki.key("P-256"), fake_int, kf, ext=LEAF + san)
        roots = tmp / "roots.pem"
        roots.write_bytes(root_a.read_bytes() + root_b.read_bytes() + root_d.read_bytes())
        now_unix = int(sh("date", "-u", "+%s").decode())
        later = now_unix + 90 * 86400         # after the leaves end, before the roots do
        chain_cases = [
            ([leaf1, int1], "test.example", now_unix),
            ([leaf1, int1], "a.wild.example", now_unix),
            ([leaf1, int1], "b.a.wild.example", now_unix),
            ([leaf1, int1], "wild.example", now_unix),
            ([leaf1, int1], "other.example", now_unix),
            ([leaf1, int1], "test.example", later),
            ([leaf2, int2], "test.example", now_unix),
            ([leaf3], "test.example", now_unix),
            ([leaf_sub, int_sub, int0], "test.example", now_unix),
            ([leaf_crit, int1], "test.example", now_unix),
            ([leaf_client, int1], "test.example", now_unix),
            ([leaf_under_notca, notca2], "test.example", now_unix),
            ([leaf_rsa_inter, int1], "test.example", now_unix),
            ([leaf_untrusted], "test.example", now_unix),
            ([leaf1], "test.example", now_unix),
            ([leaf_forged, fake_int], "test.example", now_unix),
            ([leaf_forged, int1], "test.example", now_unix),
            ([leaf1, int1, int2], "TEST.example", now_unix),
            ([int1], "test.example", now_unix),
            ([leaf_p521], "test.example", now_unix),
        ]
        stamps = []
        for chain, host, when in chain_cases:
            inter = tmp / "inter.pem"
            inter.write_bytes(b"".join(p.read_bytes() for p in chain[1:]))
            untrusted = ["-untrusted", str(inter)] if len(chain) > 1 else []
            r = subprocess.run(["openssl", "verify", "-x509_strict", "-purpose", "sslserver", "-verify_hostname", host,
                                "-attime", str(when), "-CAfile", str(roots)] + untrusted + [str(chain[0])],
                               capture_output=True)
            stamp = sh("date", "-u", "-d", f"@{when}", "+%Y%m%d%H%M%S").decode().strip()
            stamps.append((when, stamp))
            cases.append(f"chain {host} {stamp} " + ",".join(der_hex(p) for p in chain))
            want.append("accept" if r.returncode == 0 else "refuse")
            if os.environ.get("PKI_DEBUG"):
                print(host, [c.name for c in chain], r.stdout.decode().strip()[-200:], r.stderr.decode().strip()[-300:])
        good = [c for c, w in zip(cases, want) if c.startswith("chain") and w == "accept"]
        n_chain = len(chain_cases)
        # 3. broken chains: every refusal is fine, an acceptance is checked by OpenSSL
        mutated = {}
        for i in range(a.mutations):
            base = rng.choice(good).split(" ")
            ders = [bytearray.fromhex(h) for h in base[3].split(",")]
            k = rng.randrange(len(ders))
            for _ in range(rng.choice([1, 1, 2, 4])):
                j = rng.randrange(len(ders[k]))
                ders[k][j] = rng.randrange(256) if rng.random() < 0.5 else ders[k][j] ^ (1 << rng.randrange(8))
            mutated[len(cases)] = (base[1], base[2], [bytes(d) for d in ders])
            cases.append(f"chain {base[1]} {base[2]} " + ",".join(d.hex() for d in ders))
            want.append("mutated")
        for when, stamp in stamps[:3] + [(0, "19700101000000"), (951782400, "20000229000000"), (4102444799, "20991231235959")]:
            cases.append(f"stamp {when}")
            want.append(stamp)
        listing = tmp / "cases.txt"
        listing.write_text("\n".join(cases) + "\n")
        driver = LOTUS / f".compare_pki_{os.getpid()}.nn"
        driver.write_text(DRIVER)
        try:
            exe = tmp / "pki"
            b = subprocess.run([str(NUNNC), "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
            if b.returncode:
                sys.exit(b.stderr)
            r = subprocess.run(EXEC + [str(exe), str(listing), str(roots)], capture_output=True, text=True)
            got = r.stdout.splitlines()
            if r.returncode or len(got) != len(want):
                sys.exit(f"the Nunn program failed ({len(got)} of {len(want)} answers):\n{r.stderr[-2000:]}")
            sysroots = pathlib.Path("/etc/ssl/certs/ca-certificates.crt")
            rr = None
            if sysroots.exists():
                rd = LOTUS / f".compare_pki_roots_{os.getpid()}.nn"
                rd.write_text('import x509\nlet b = x509.pem_blocks(read(args()[0]))\nprint(len(b), len(x509.roots(read(args()[0]))))\n')
                try:
                    rx = tmp / "roots"
                    subprocess.run([str(NUNNC), "build", str(rd), "-o", str(rx)] + BUILD, check=True, capture_output=True)
                    rr = subprocess.run(EXEC + [str(rx), str(sysroots)], capture_output=True, text=True).stdout.split()
                finally:
                    rd.unlink()
        finally:
            driver.unlink()
        differ = 0
        for i, (c, w, g) in enumerate(zip(cases, want, got)):
            kind = c.split(" ")[0]
            if w == "mutated":
                if g == "accept":
                    host, stamp, ders = mutated[i]
                    leaf = tmp / "ml.der"
                    leaf.write_bytes(ders[0])
                    lp = sh("openssl", "x509", "-inform", "DER", "-in", str(leaf)) if subprocess.run(
                        ["openssl", "x509", "-inform", "DER", "-in", str(leaf), "-noout"], capture_output=True).returncode == 0 else None
                    inter = tmp / "mi.pem"
                    ip = b""
                    for d in ders[1:]:
                        x = subprocess.run(["openssl", "x509", "-inform", "DER"], input=d, capture_output=True)
                        ip += x.stdout
                    inter.write_bytes(ip)
                    ok = False
                    if lp is not None:
                        lf = tmp / "ml.pem"
                        lf.write_bytes(lp)
                        untrusted = ["-untrusted", str(inter)] if ip else []
                        ok = subprocess.run(["openssl", "verify", "-x509_strict", "-purpose", "sslserver", "-verify_hostname", host,
                                             "-CAfile", str(roots)] + untrusted + [str(lf)], capture_output=True).returncode == 0
                    if not ok:
                        differ += 1
                        print("ACCEPTED A BROKEN CHAIN:", c[:120])
                continue
            g1 = g.split(" ")[0]
            if g1 != w:
                differ += 1
                print("DIFFER", kind, c[:100], "want", w, "got", g)
        accepted = sum(1 for c, g in zip(cases, got) if c.startswith("chain") and g == "accept")
        print(f"{len(cases)} cases ({n_chain} chains, {len(mutated)} broken chains; {accepted} chains accepted), {differ} differ")
        if rr:
            print(f"system roots: {rr[0]} certificates, {rr[1]} read")
            if int(rr[0]) - int(rr[1]) > 3:
                differ += 1
                print("too many system roots were not read")
        sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
