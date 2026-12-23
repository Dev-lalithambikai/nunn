#!/usr/bin/env python3
"""The Lotus cryptography (aios/lotus/) against other implementations on random inputs:
SHA-512, SHA-384, SHA-256, HMAC and HKDF against Python's hashlib and hmac, and, when the optional
`cryptography` package (OpenSSL) is installed, ChaCha20-Poly1305 and AES-256-GCM against
it. Nothing here is a dependency: without `cryptography` those two are skipped, and the
published test vectors in aios/lotus/*_test.nn still check them.

    python3 tests/compare_crypto.py [--count 300] [--interpreter]

The Nunn code runs as a native program by default (--interpreter: in nunn.py, slower).
"""
import argparse, hashlib, hmac, os, pathlib, random, struct, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LOTUS = ROOT / "aios" / "lotus"

DRIVER = r"""
import bytes as by
import sha2
import chacha as cc
import aes
import x25519 as xx
import mlkem
import kem
import blake2
import argon2
import mldsa
import owner
for line in lines(read(args()[0])) {
    if line != "" {
        let f = split(line, " ")
        let op = f[0]
        let k = by.from_hex(f[1])
        let n = by.from_hex(f[2])
        let a = by.from_hex(f[3])
        let m = by.from_hex(f[4])
        if op == "sha512" { print(by.hex(sha2.sha512(m))) }
        else if op == "sha384" { print(by.hex(sha2.sha384(m))) }
        else if op == "hmac512" { print(by.hex(sha2.hmac("sha512", k, m))) }
        else if op == "hmac384" { print(by.hex(sha2.hmac("sha384", k, m))) }
        else if op == "hkdf512" { print(by.hex(sha2.hkdf("sha512", k, n, a, len(m)))) }
        else if op == "sha256" { print(by.hex(sha2.sha256(m))) }
        else if op == "hmac256" { print(by.hex(sha2.hmac("sha256", k, m))) }
        else if op == "hkdf256" { print(by.hex(sha2.hkdf("sha256", k, n, a, len(m)))) }
        else if op == "chacha" { print(by.hex(cc.seal(k, n, a, m))) }
        else if op == "chacha_open" {
            let r = cc.open(k, n, a, m)
            if r == none { print("refused") } else { print(by.hex(r)) }
        }
        else if op == "totp" { print(owner.totp(k, by.get_be64(n, 0))) }
        else if op == "blake2b" { print(by.hex(blake2.blake2b_keyed(m, len(n), k))) }
        else if op == "argon2id" {
            // n holds t, m (KiB), p and the tag length, one byte each
            print(by.hex(argon2.argon2id(m, a, k, [], n[0], n[1], n[2], n[3])))
        }
        else if op == "mldsa_keygen" { print(by.hex(mldsa.keygen(k)[0])) }
        else if op == "mldsa_verify" {
            let kp = mldsa.keygen(k)
            if mldsa.verify(kp[0], m, a, n) { print("valid") } else { print("invalid") }
        }
        else if op == "mldsa_sign" {
            let kp = mldsa.keygen(k)
            print(by.hex(mldsa.sign(kp[1], m, a, n)))
        }
        else if op == "x25519" { print(by.hex(xx.x25519(k, m))) }
        else if op == "mlkem_keygen" {
            let kp = mlkem.keygen(by.part(k, 0, 32), by.part(k, 32, 32))
            print(by.hex(kp[0]))
        }
        else if op == "mlkem_decaps" {
            let kp = mlkem.keygen(by.part(k, 0, 32), by.part(k, 32, 32))
            print(by.hex(mlkem.decaps(kp[1], m)))
        }
        else if op == "mlkem_encaps" {
            let kp = mlkem.keygen(by.part(k, 0, 32), by.part(k, 32, 32))
            let e = mlkem.encaps(kp[0], n)
            print(by.hex(e[0]) + " " + by.hex(e[1]))
        }
        else if op == "kem" {
            let kp = kem.keygen(k)
            let e = kem.encaps(kp[0], n)
            var ct = e[1]
            if len(m) > 0 { ct[m[0] * 6] = bit_xor(ct[m[0] * 6], 1) }
            let ss = kem.decaps(kp[1], ct)
            if ss == e[0] { print("same") } else { print("different") }
        }
        else if op == "aes" { print(by.hex(aes.seal(k, n, a, m))) }
        else if op == "aes_open" {
            let r = aes.open(k, n, a, m)
            if r == none { print("refused") } else { print(by.hex(r)) }
        }
    }
}
"""

def hkdf(h, ikm, salt, info, n):
    if not salt:
        salt = bytes(h().digest_size)
    prk = hmac.new(salt, ikm, h).digest()
    out, t, i = b"", b"", 1
    while len(out) < n:
        t = hmac.new(prk, t + info + bytes([i]), h).digest()
        out += t
        i += 1
    return out[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--interpreter", action="store_true")
    a = ap.parse_args()
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
    except ImportError:
        AESGCM = ChaCha20Poly1305 = None
        print("the optional cryptography package is not installed: ChaCha20-Poly1305 and AES-256-GCM "
              "are checked only by their test vectors")
    rng = random.Random(5)
    rb = lambda n: bytes(rng.randrange(256) for _ in range(n))
    cases, want = [], []
    try:
        from cryptography.hazmat.primitives.asymmetric import x25519 as X, mlkem as M
        from cryptography.hazmat.primitives import serialization as S
    except ImportError:
        X = M = None
    if X is not None:
        raw = (S.Encoding.Raw, S.PublicFormat.Raw)
        for i in range(max(1, a.count // 30)):
            k, u = rb(32), rb(32)
            if i % 3 == 0:     # a u-coordinate with its top bit set, which X25519 must ignore
                u = u[:31] + bytes([u[31] | 128])
            shared = X.X25519PrivateKey.from_private_bytes(k).exchange(
                X.X25519PublicKey.from_public_bytes(u[:31] + bytes([u[31] & 127])))
            cases.append(f"x25519 {k.hex()} - - {u.hex()}"); want.append(shared.hex())
        for i in range(max(1, a.count // 60)):
            seed = rb(64)
            sk = M.MLKEM1024PrivateKey.from_seed_bytes(seed)
            cases.append(f"mlkem_keygen {seed.hex()} - - -"); want.append(sk.public_key().public_bytes(*raw).hex())
            ss, ct = sk.public_key().encapsulate()
            if i % 2:
                j = rng.randrange(len(ct)); ct = ct[:j] + bytes([ct[j] ^ 1]) + ct[j + 1:]
                ss = sk.decapsulate(ct)       # the implicit rejection key
            cases.append(f"mlkem_decaps {seed.hex()} - - {ct.hex()}"); want.append(ss.hex())
            cases.append(f"mlkem_encaps {seed.hex()} {rb(32).hex()} - -"); want.append("agree")
    for i in range(max(1, a.count // 10)):
        m, k, out = rb(rng.randrange(0, 300)), rb(rng.choice([0, 1, 32, 64])), rng.randrange(1, 65)
        cases.append(f"blake2b {k.hex() or '-'} {bytes(out).hex()} - {m.hex() or '-'}")
        want.append(hashlib.blake2b(m, digest_size=out, key=k).hexdigest())
        # TOTP (RFC 6238, HMAC-SHA-512, 8 digits, 30 s) for the Owner Gates (owner.nn)
        secret, t = rb(rng.choice([20, 32, 64, 100])), rng.randrange(0, 1 << 36)
        h = hmac.new(secret, struct.pack(">Q", t // 30), hashlib.sha512).digest()
        o = h[-1] & 15
        cases.append(f"totp {secret.hex()} {struct.pack('>Q', t).hex()} - -")
        want.append("%08d" % ((int.from_bytes(h[o:o + 4], "big") & 0x7fffffff) % 10 ** 8))
    try:
        from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
    except ImportError:
        Argon2id = None
    if Argon2id is not None:
        for i in range(max(1, a.count // 60)):
            t, p = rng.randrange(1, 4), rng.randrange(1, 5)
            mem = rng.randrange(8 * p, 70)
            tag, pw, salt, secret = rng.choice([4, 32, 64, 65, 100]), rb(rng.randrange(0, 40)), rb(rng.randrange(8, 32)), rb(rng.choice([0, 8]))
            kw = {"secret": secret} if secret else {}
            w = Argon2id(salt=salt, length=tag, iterations=t, lanes=p, memory_cost=mem, **kw).derive(pw)
            cases.append(f"argon2id {secret.hex() or '-'} {bytes([t, mem, p, tag]).hex()} {salt.hex()} {pw.hex() or '-'}")
            want.append(w.hex())
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa as MD
    except ImportError:
        MD = None
    if MD is not None:
        for i in range(max(1, a.count // 60)):
            seed, msg, ctx = rb(32), rb(rng.randrange(0, 100)), rb(rng.choice([0, 0, 5, 255]))
            sk = MD.MLDSA87PrivateKey.from_seed_bytes(seed)
            cases.append(f"mldsa_keygen {seed.hex()} - - -"); want.append(sk.public_key().public_bytes(*raw).hex())
            sig = sk.sign(msg, ctx) if ctx else sk.sign(msg)
            ok = i % 3 != 0
            if not ok:
                j = rng.randrange(len(sig)); sig = sig[:j] + bytes([sig[j] ^ 4]) + sig[j + 1:]
            cases.append(f"mldsa_verify {seed.hex()} {sig.hex()} {ctx.hex() or '-'} {msg.hex() or '-'}")
            want.append("valid" if ok else "invalid")
            cases.append(f"mldsa_sign {seed.hex()} {rb(32).hex()} {ctx.hex() or '-'} {msg.hex() or '-'}")
            want.append("openssl:" + seed.hex() + ":" + ctx.hex() + ":" + msg.hex())
    for i in range(max(1, a.count // 60)):
        cases.append(f"kem {rb(96).hex()} {rb(64).hex()} - " + ("-" if i % 2 == 0 else bytes([rng.randrange(256)]).hex()))
        want.append("same" if i % 2 == 0 else "different")
    lengths = [0, 1, 15, 16, 17, 63, 64, 65, 111, 112, 127, 128, 129, 200, 255, 256, 300]
    for i in range(a.count):
        n = rng.choice(lengths) if i % 2 else rng.randrange(0, 400)
        m = rb(n)
        op = ["sha512", "sha384", "hmac512", "hmac384", "hkdf512", "chacha", "aes", "chacha_open", "aes_open", "sha256", "hmac256", "hkdf256"][i % 12]
        k, nonce, aad = rb(rng.choice([0, 1, 32, 64, 128, 129, 200]) if op.startswith(("hmac", "hkdf")) else 32), rb(12), rb(rng.randrange(0, 40))
        if op == "sha512": w = hashlib.sha512(m).hexdigest()
        elif op == "sha384": w = hashlib.sha384(m).hexdigest()
        elif op == "hmac512": w = hmac.new(k, m, hashlib.sha512).hexdigest()
        elif op == "hmac384": w = hmac.new(k, m, hashlib.sha384).hexdigest()
        elif op == "sha256": w = hashlib.sha256(m).hexdigest()
        elif op == "hmac256": w = hmac.new(k, m, hashlib.sha256).hexdigest()
        elif op in ("hkdf512", "hkdf256"):
            nonce = rb(rng.randrange(0, 80))            # the salt
            m = bytes(rng.randrange(1, 300 if op == "hkdf512" else 200))  # only its length matters
            w = hkdf(hashlib.sha512 if op == "hkdf512" else hashlib.sha256, k, nonce, aad, len(m)).hex()
        else:
            cls = {"chacha": ChaCha20Poly1305, "aes": AESGCM}[op.split("_")[0]]
            if cls is None:
                continue
            sealed = cls(k).encrypt(nonce, m, aad or None)
            if op.endswith("_open"):
                if i % 4 == 0:      # a changed bit: must be refused
                    j = rng.randrange(len(sealed))
                    sealed = sealed[:j] + bytes([sealed[j] ^ (1 << rng.randrange(8))]) + sealed[j + 1:]
                    w = "refused"
                else:
                    w = m.hex()
                m = sealed
            else:
                w = sealed.hex()
        cases.append(" ".join([op, k.hex() or "-", nonce.hex() or "-", aad.hex() or "-", m.hex() or "-"]))
        want.append(w)
    with tempfile.TemporaryDirectory() as tmp:
        listing = pathlib.Path(tmp) / "cases.txt"
        listing.write_text("\n".join(cases) + "\n", encoding="utf-8")
        driver = LOTUS / f".compare_crypto_{os.getpid()}.nn"
        driver.write_text(DRIVER, encoding="utf-8")
        try:
            if a.interpreter:
                r = subprocess.run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(driver), str(listing)],
                                   capture_output=True, text=True)
            else:
                exe = pathlib.Path(tmp) / "crypto"
                b = subprocess.run([str(NUNNC), "build", str(driver), "-o", str(exe)] + BUILD, capture_output=True, text=True)
                if b.returncode:
                    sys.exit(b.stderr)
                r = subprocess.run(EXEC + [str(exe), str(listing)], capture_output=True, text=True)
        finally:
            driver.unlink()
    got = r.stdout.splitlines()
    # ML-KEM encapsulation is randomized in OpenSSL: check ours by decapsulating with it
    for i, c in enumerate(cases):
        if c.startswith("mlkem_encaps") and i < len(got) and " " in got[i]:
            seed = bytes.fromhex(c.split(" ")[1])
            ss, ct = got[i].split(" ")
            from cryptography.hazmat.primitives.asymmetric import mlkem as M
            got[i] = "agree" if M.MLKEM1024PrivateKey.from_seed_bytes(seed).decapsulate(bytes.fromhex(ct)).hex() == ss else "disagree"
    if r.returncode or len(got) != len(want):
        sys.exit(f"the Nunn program failed:\n{r.stderr[-2000:]}")
    # our ML-DSA signatures are checked by OpenSSL's verifier
    for i, w in enumerate(want):
        if w.startswith("openssl:") and i < len(got):
            from cryptography.hazmat.primitives.asymmetric import mldsa as MD
            _, seed, ctx, msg = w.split(":")
            pub = MD.MLDSA87PrivateKey.from_seed_bytes(bytes.fromhex(seed)).public_key()
            try:
                if ctx:
                    pub.verify(bytes.fromhex(got[i]), bytes.fromhex(msg), bytes.fromhex(ctx))
                else:
                    pub.verify(bytes.fromhex(got[i]), bytes.fromhex(msg))
                got[i] = w
            except Exception:
                got[i] = "OpenSSL refused our signature"
    bad = 0
    for c, g, w in zip(cases, got, want):
        if g != w:
            bad += 1
            if bad <= 5:
                print(f"DIFFERENT: {c[:120]}\n  nunn: {g[:100]}\n  want: {w[:100]}")
    print(f"{len(cases)} cases, {len(cases) - bad} agree, {bad} differ")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
