"""
Sealed files for the interpreter: AES-256-GCM (FIPS 197, NIST SP 800-38D) and
ChaCha20-Poly1305 (RFC 8439), from the standards' text, for write(path, v, key: k) and
read(path, key: k). The same file format as compiler/src/aead.rs (docs/README.md,
decision 83): "NNSEAL" 0x01, the cipher (1 = AES-256-GCM, 2 = ChaCha20-Poly1305), a
12-byte random nonce, the ciphertext and the 16-byte tag; the 20 header bytes and the
file's own name are the associated data.

Not constant time (Python shares small whole numbers and numpy indexes tables), as the
interpreter never is: secrets belong in compiled code (decision 78). Correct, and fast
enough for tests: numpy works on every block at once; GHASH uses tables of H's multiples.
"""
import os

import numpy as np

MAGIC = b"NNSEAL\x01"
AES_GCM, CHACHA = 1, 2

# ------------------------------------------------------------------ ChaCha20-Poly1305

def _rotl(x, n):
    return (x << np.uint32(n)) | (x >> np.uint32(32 - n))

def chacha20_xor(key, counter, nonce, data):
    """data ^ the ChaCha20 key stream from block `counter` on (all blocks at once)."""
    n = (len(data) + 63) // 64
    if n == 0:
        return b""
    k = np.frombuffer(key, "<u4")
    nn = np.frombuffer(nonce, "<u4")
    s = np.zeros((16, n), np.uint32)
    s[0:4] = np.array([0x61707865, 0x3320646e, 0x79622d32, 0x6b206574], np.uint32)[:, None]
    s[4:12] = k[:, None]
    s[12] = (np.arange(n, dtype=np.uint64) + counter).astype(np.uint32)
    s[13:16] = nn[:, None]
    x = s.copy()
    def q(a, b, c, d):
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], 16)
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], 12)
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], 8)
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], 7)
    with np.errstate(over="ignore"):
        for _ in range(10):
            q(0, 4, 8, 12); q(1, 5, 9, 13); q(2, 6, 10, 14); q(3, 7, 11, 15)
            q(0, 5, 10, 15); q(1, 6, 11, 12); q(2, 7, 8, 13); q(3, 4, 9, 14)
        x += s
    stream = x.T.astype("<u4").tobytes()[:len(data)]
    return (np.frombuffer(data, np.uint8) ^ np.frombuffer(stream, np.uint8)).tobytes()

def poly1305(key, msg):
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
    s = int.from_bytes(key[16:], "little")
    p, a = (1 << 130) - 5, 0
    for i in range(0, len(msg), 16):
        a = (a + int.from_bytes(msg[i:i + 16] + b"\x01", "little")) * r % p
    return ((a + s) % (1 << 128)).to_bytes(16, "little")

def _pad16(b):
    return b + bytes(-len(b) % 16)

def _chacha_tag(key, nonce, aad, ct):
    otk = chacha20_xor(key, 0, nonce, bytes(32))
    m = _pad16(aad) + _pad16(ct) + len(aad).to_bytes(8, "little") + len(ct).to_bytes(8, "little")
    return poly1305(otk, m)

def chacha_seal(key, nonce, aad, plain):
    ct = chacha20_xor(key, 1, nonce, plain)
    return ct + _chacha_tag(key, nonce, aad, ct)

def chacha_open(key, nonce, aad, sealed):
    if len(sealed) < 16:
        return None
    ct, tag = sealed[:-16], sealed[-16:]
    if not same(_chacha_tag(key, nonce, aad, ct), tag):
        return None
    return chacha20_xor(key, 1, nonce, ct)

def same(a, b):
    if len(a) != len(b):
        return False
    d = 0
    for x, y in zip(a, b):
        d |= x ^ y
    return d == 0

# ------------------------------------------------------------------ AES-256

def _make_sbox():
    def mul(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            a = (a << 1) ^ (0x11b if a & 0x80 else 0)
            b >>= 1
        return r
    box = []
    for x in range(256):
        inv = 0 if x == 0 else next(y for y in range(1, 256) if mul(x, y) == 1)
        s = inv
        for i in range(1, 5):
            s ^= ((inv << i) | (inv >> (8 - i))) & 0xff
        box.append(s ^ 0x63)
    return np.array(box, np.uint8)

SBOX = _make_sbox()
_SHIFT = np.array([(r + 4 * ((c + r) % 4)) for c in range(4) for r in range(4)])  # new[r+4c] = old[r+4((c+r)%4)]

def expand_key(key):
    w = [list(key[4 * i:4 * i + 4]) for i in range(8)]
    rcon = [1, 2, 4, 8, 16, 32, 64]
    for i in range(8, 60):
        t = list(w[i - 1])
        if i % 8 == 0:
            t = [int(SBOX[b]) for b in t[1:] + t[:1]]
            t[0] ^= rcon[i // 8 - 1]
        elif i % 8 == 4:
            t = [int(SBOX[b]) for b in t]
        w.append([a ^ b for a, b in zip(w[i - 8], t)])
    return [np.array(sum(w[4 * r:4 * r + 4], []), np.uint8) for r in range(15)]

def _xtime(x):
    return ((x << 1) & 0xff) ^ (0x1b * (x >> 7)).astype(np.uint8)

def aes_encrypt(rk, blocks):
    """AES-256 of every row of an (n, 16) array of bytes."""
    s = blocks ^ rk[0]
    for r in range(1, 15):
        s = SBOX[s][:, _SHIFT]
        if r != 14:
            a = s.reshape(-1, 4, 4)
            b = np.roll(a, -1, axis=2)
            all4 = (a[:, :, 0] ^ a[:, :, 1] ^ a[:, :, 2] ^ a[:, :, 3])[:, :, None]
            s = (a ^ all4 ^ _xtime(a ^ b)).reshape(-1, 16)
        s = s ^ rk[r]
    return s

class _Ghash:
    """GHASH with H's multiples: 16 tables of 256, one per byte of the block."""
    R = 0xe1 << 120

    def __init__(self, h):
        h = int.from_bytes(h, "big")
        # x^k * H in GCM's bit order: bit k of a block (from the top) times H
        powers = []
        v = h
        for _ in range(128):
            powers.append(v)
            v = (v >> 1) ^ (self.R if v & 1 else 0)
        self.t = []
        for j in range(16):
            tab = [0] * 256
            for b in range(256):
                acc = 0
                for i in range(8):
                    if b & (0x80 >> i):
                        acc ^= powers[8 * j + i]
                tab[b] = acc
            self.t.append(tab)

    def update(self, y, data):
        data = _pad16(data)
        t = self.t
        for i in range(0, len(data), 16):
            x = y ^ int.from_bytes(data[i:i + 16], "big")
            xb = x.to_bytes(16, "big")
            acc = 0
            for j in range(16):
                acc ^= t[j][xb[j]]
            y = acc
        return y

def _gcm(key, nonce, aad, data, encrypt):
    rk = expand_key(key)
    h = aes_encrypt(rk, np.zeros((1, 16), np.uint8))[0].tobytes()
    g = _Ghash(h)
    j0 = nonce + b"\x00\x00\x00\x01"
    n = (len(data) + 15) // 16
    ctr = np.zeros((n, 16), np.uint8)
    ctr[:, :12] = np.frombuffer(nonce, np.uint8)
    counts = (np.arange(n, dtype=np.uint64) + 2).astype(">u4")
    ctr[:, 12:] = counts.view(np.uint8).reshape(n, 4)
    stream = aes_encrypt(rk, ctr).tobytes()[:len(data)]
    out = (np.frombuffer(data, np.uint8) ^ np.frombuffer(stream, np.uint8)).tobytes()
    ct = out if encrypt else data
    y = g.update(0, aad)
    y = g.update(y, ct)
    y = g.update(y, (len(aad) * 8).to_bytes(8, "big") + (len(ct) * 8).to_bytes(8, "big"))
    ek = aes_encrypt(rk, np.frombuffer(j0, np.uint8).reshape(1, 16))[0].tobytes()
    tag = (y ^ int.from_bytes(ek, "big")).to_bytes(16, "big")
    return out, tag

def gcm_seal(key, nonce, aad, plain):
    ct, tag = _gcm(key, nonce, aad, plain, True)
    return ct + tag

def gcm_open(key, nonce, aad, sealed):
    if len(sealed) < 16:
        return None
    ct, tag = sealed[:-16], sealed[-16:]
    # the tag is checked before anything is decrypted is given back
    plain, want = _gcm(key, nonce, aad, ct, False)
    return plain if same(want, tag) else None

# ------------------------------------------------------------------ sealed files

def has_aes_hw():
    """Does this chip have AES instructions (as compiled code would use)?"""
    try:
        with open("/proc/cpuinfo") as f:
            flags = f.read().split()
    except OSError:
        return False
    return "aes" in flags and "pclmulqdq" in flags and "ssse3" in flags

def seal_alg():
    choice = os.environ.get("NUNN_SEAL")
    if choice == "aes":
        return AES_GCM
    if choice == "chacha":
        return CHACHA
    return AES_GCM if has_aes_hw() else CHACHA

def is_sealed(data):
    return len(data) >= 8 and data[:7] == MAGIC

def seal(name, key, plain):
    alg = seal_alg()
    nonce = os.urandom(12)
    header = MAGIC + bytes([alg]) + nonce
    aad = header + name.encode("utf-8")
    body = gcm_seal(key, nonce, aad, plain) if alg == AES_GCM else chacha_seal(key, nonce, aad, plain)
    return header + body

class NotSealed(Exception): pass
class UnknownCipher(Exception): pass
class Refused(Exception): pass

def open_sealed(name, key, data):
    if not is_sealed(data):
        raise NotSealed()
    if len(data) < 20 + 16:
        raise Refused()
    nonce = data[8:20]
    aad = data[:20] + name.encode("utf-8")
    if data[7] == AES_GCM:
        out = gcm_open(key, nonce, aad, data[20:])
    elif data[7] == CHACHA:
        out = chacha_open(key, nonce, aad, data[20:])
    else:
        raise UnknownCipher()
    if out is None:
        raise Refused()
    return out
