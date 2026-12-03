#!/usr/bin/env python3
"""Attack lab: sealed files (write(path, v, key: k) and read(path, key: k), decision 83).

The sealed files hold KV cache pages and memory notes on disk, so an attacker who can
read or write the disk (a stolen SSD, another app, a backup) must learn nothing and
change nothing. Each attack runs against the interpreter and native code, with both
ciphers (NUNN_SEAL=aes and chacha):
  - the standard: OpenSSL (the optional `cryptography` package) opens our sealed files
    and seals files we open, so the format is plain AES-256-GCM / ChaCha20-Poly1305
  - the two implementations open each other's files
  - every single-bit flip of a small sealed file, and of the header, nonce and tag of a
    large one, is refused; so are a cut file, bytes added at the end, an empty file
  - a sealed file renamed, or swapped for another sealed with the same key, is refused
    (the name is part of the associated data)
  - a wrong key, a key one bit away, is refused
  - an unknown cipher number is refused with its own message
  - nonces never repeat (500 seals of the same text)
  - the plain text never appears in the sealed file, nor in a file left next to it

    python3 tests/attack/fuzz_sealed.py
"""
import os, pathlib, random, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
NUNN = ROOT / "interpreter" / "nunn.py"

WRITE = """let a = args()
var k = []
for s in split(a[1], ",") { push(k, int(s)) }
write(a[0], read(a[2]), key: k)
"""
READ = """let a = args()
var k = []
for s in split(a[1], ",") { push(k, int(s)) }
print(read(a[0], key: k))
"""

class Lab:
    def __init__(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        (self.tmp / "w.nn").write_text(WRITE)
        (self.tmp / "r.nn").write_text(READ)
        for name in ("w", "r"):
            b = subprocess.run([str(NUNNC), "build", str(self.tmp / f"{name}.nn"), "-o", str(self.tmp / name)],
                               capture_output=True, text=True)
            if b.returncode:
                sys.exit(f"could not build {name}.nn:\n{b.stderr}")
        self.failures = 0
        self.checks = 0

    def run(self, impl, prog, args, alg):
        env = dict(os.environ, NUNN_SEAL=alg)
        if impl == "native":
            cmd = [str(self.tmp / prog)] + args
        else:
            cmd = [sys.executable, str(NUNN), str(self.tmp / f"{prog}.nn")] + args
        return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=self.tmp)

    def seal(self, impl, path, key, text, alg):
        (self.tmp / "plain.txt").write_text(text)
        r = self.run(impl, "w", [path, ",".join(map(str, key)), "plain.txt"], alg)
        os.remove(self.tmp / "plain.txt")
        assert r.returncode == 0, r.stderr
        return (self.tmp / path).read_bytes()

    def open(self, impl, path, key, alg="aes"):
        r = self.run(impl, "r", [path, ",".join(map(str, key))], alg)
        if r.returncode == 0:
            return r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout
        return None if "cannot be opened with this key" in r.stderr else ("ERROR", r.stderr.strip())

    def expect(self, what, ok):
        self.checks += 1
        if not ok:
            self.failures += 1
            print(f"FAIL  {what}")

def text(rng, n):
    alphabet = "abcdefghijklmnopqrstuvwxyz ABC.,;0123456789\nதமிழ்ािक€"
    return "".join(rng.choice(alphabet) for _ in range(n))

def main():
    rng = random.Random(83)
    lab = Lab()
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
    except ImportError:
        AESGCM = ChaCha20Poly1305 = None
        print("note: the cryptography package is not installed; OpenSSL checks skipped")
    impls = ["interp", "native"]
    for alg in ("aes", "chacha"):
        cipher = {"aes": AESGCM, "chacha": ChaCha20Poly1305}[alg]
        # the standard, and the two implementations against each other
        for n in (0, 1, 15, 16, 17, 64, 1000, 70000):
            msg = text(rng, n)
            key = [rng.randrange(256) for _ in range(32)]
            for maker in impls:
                name = f"x{n}.txt"
                data = lab.seal(maker, name, key, msg, alg)
                lab.expect(f"{alg} {maker} {n}: header", data[:7] == b"NNSEAL\x01" and data[7] == (1 if alg == "aes" else 2))
                lab.expect(f"{alg} {maker} {n}: no plain text in the file", n < 8 or msg.encode()[:16] not in data)
                if cipher:
                    aad = data[:20] + name.encode()
                    try:
                        plain = cipher(bytes(key)).decrypt(data[8:20], data[20:], aad)
                        lab.expect(f"{alg} {maker} {n}: OpenSSL opens it", plain == msg.encode())
                    except Exception as e:
                        lab.expect(f"{alg} {maker} {n}: OpenSSL opens it ({e!r})", False)
                for reader in impls:
                    lab.expect(f"{alg} {maker} -> {reader} {n}", lab.open(reader, name, key) == msg)
            if cipher and n in (0, 17, 1000):
                # a file sealed by OpenSSL opens in both
                nonce = os.urandom(12)
                name = f"o{n}.txt"
                header = b"NNSEAL\x01" + bytes([1 if alg == "aes" else 2]) + nonce
                body = cipher(bytes(key)).encrypt(nonce, msg.encode(), header + name.encode())
                (lab.tmp / name).write_bytes(header + body)
                for reader in impls:
                    lab.expect(f"{alg} OpenSSL -> {reader} {n}", lab.open(reader, name, key) == msg)
            leftovers = [p.name for p in lab.tmp.iterdir() if p.name.startswith(".")]
            lab.expect(f"{alg}: no temporary files left ({leftovers})", not leftovers)

        # tampering: every bit of a small file, and the edges of a large one
        key = [rng.randrange(256) for _ in range(32)]
        small = lab.seal("native", "t.txt", key, "attack at dawn", alg)
        positions = [(i, b) for i in range(len(small)) for b in range(8)]
        big = lab.seal("native", "big.txt", key, text(rng, 5000), alg)
        big_positions = [(i, b) for i in list(range(36)) + list(range(len(big) - 16, len(big))) + rng.sample(range(36, len(big) - 16), 40) for b in range(8)]
        for label, name, original, places in (("small", "t.txt", small, positions), ("big", "big.txt", big, big_positions)):
            refused = 0
            for i, b in places:
                bad = bytearray(original)
                bad[i] ^= 1 << b
                (lab.tmp / name).write_bytes(bytes(bad))
                r = lab.open("native", name, key)
                refused += r is None or (isinstance(r, tuple) and ("not sealed" in r[1] or "cipher this version" in r[1]))
            lab.expect(f"{alg}: {label} file, every flipped bit refused ({refused}/{len(places)})", refused == len(places))
        # the interpreter on a sample of the small file's flips
        for i, b in rng.sample(positions, 40):
            bad = bytearray(small)
            bad[i] ^= 1 << b
            (lab.tmp / "t.txt").write_bytes(bytes(bad))
            r = lab.open("interp", "t.txt", key)
            lab.expect(f"{alg}: interp refuses bit {i}.{b}", r is None or (isinstance(r, tuple) and ("not sealed" in r[1] or "cipher" in r[1])))
        for impl in impls:
            for label, data in (("cut", small[:-1]), ("cut to the header", small[:20]), ("empty", b""),
                                ("bytes added", small + b"\x00"), ("tag only", small[:20] + small[-16:])):
                (lab.tmp / "t.txt").write_bytes(data)
                r = lab.open(impl, "t.txt", key)
                lab.expect(f"{alg} {impl}: {label} refused ({r})", r is None or (isinstance(r, tuple) and "not sealed" in r[1]))
            # renamed, and swapped for another file sealed with the same key
            (lab.tmp / "renamed.txt").write_bytes(small)
            lab.expect(f"{alg} {impl}: renamed file refused", lab.open(impl, "renamed.txt", key) is None)
            other = lab.seal(impl, "other.txt", key, "retreat at noon", alg)
            (lab.tmp / "t.txt").write_bytes(other)
            lab.expect(f"{alg} {impl}: swapped file refused", lab.open(impl, "t.txt", key) is None)
            (lab.tmp / "t.txt").write_bytes(small)
            lab.expect(f"{alg} {impl}: the right file opens", lab.open(impl, "t.txt", key) == "attack at dawn")
            near = list(key)
            near[rng.randrange(32)] ^= 1 << rng.randrange(8)
            lab.expect(f"{alg} {impl}: a key one bit away refused", lab.open(impl, "t.txt", near) is None)
            unknown = bytearray(small)
            unknown[7] = 9
            (lab.tmp / "t.txt").write_bytes(bytes(unknown))
            r = lab.open(impl, "t.txt", key)
            lab.expect(f"{alg} {impl}: unknown cipher", isinstance(r, tuple) and "cipher this version does not know" in r[1])
        # nonces never repeat
        nonces = set()
        for i in range(500 if alg == "aes" else 200):
            nonces.add(lab.seal("native", "n.txt", key, "same text", alg)[8:20])
        lab.expect(f"{alg}: {len(nonces)} different nonces", len(nonces) == (500 if alg == "aes" else 200))
    print(f"{lab.checks - lab.failures}/{lab.checks} checks passed")
    shutil.rmtree(lab.tmp)
    sys.exit(1 if lab.failures else 0)

if __name__ == "__main__":
    main()
