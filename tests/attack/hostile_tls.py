"""A TLS 1.3 server that can be told to misbehave, and a certificate maker that can write
certificates OpenSSL would not, for the attack lab (fuzz_tls.py, fuzz_gate.py). Written
from RFC 8446, 7748, 8439 and 5280 with Python's standard library alone. Only for
attacking this project's own client on this machine: nothing here is constant time.
"""
import hashlib, hmac, os, socket, struct, threading, time

# ---------------------------------------------------------------- P-256 (signing), X25519

P = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff
N = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
G = (0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296,
     0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5)


def _add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0]:
        if (a[1] + b[1]) % P == 0:
            return None
        m = (3 * a[0] * a[0] - 3) * pow(2 * a[1], -1, P) % P
    else:
        m = (b[1] - a[1]) * pow(b[0] - a[0], -1, P) % P
    x = (m * m - a[0] - b[0]) % P
    return x, (m * (a[0] - x) - a[1]) % P


def _mul(k, pt):
    out = None
    while k:
        if k & 1:
            out = _add(out, pt)
        pt = _add(pt, pt)
        k >>= 1
    return out


class Key:
    """An ECDSA P-256 key."""
    def __init__(self):
        self.d = int.from_bytes(os.urandom(40), "big") % (N - 1) + 1
        x, y = _mul(self.d, G)
        self.point = b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")

    def sign(self, msg, h="sha256"):
        e = int.from_bytes(hashlib.new(h, msg).digest()[:32], "big")
        k = int.from_bytes(os.urandom(40), "big") % (N - 1) + 1
        r = _mul(k, G)[0] % N
        s = pow(k, -1, N) * (e + r * self.d) % N
        return seq(integer(r), integer(s))


def x25519(k, u):
    p = 2 ** 255 - 19
    k = bytearray(k)
    k[0] &= 248
    k[31] = k[31] & 127 | 64
    k, x1 = int.from_bytes(k, "little"), int.from_bytes(u, "little") & (1 << 255) - 1
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    for t in range(254, -1, -1):
        b = k >> t & 1
        if swap ^ b:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = b
        a, b_ = (x2 + z2) % p, (x2 - z2) % p
        aa, bb = a * a % p, b_ * b_ % p
        e = (aa - bb) % p
        da, cb = (x3 - z3) * a % p, (x3 + z3) * b_ % p
        x3, z3 = (da + cb) ** 2 % p, x1 * (da - cb) ** 2 % p
        x2, z2 = aa * bb % p, e * (aa + 121665 * e) % p
    if swap:
        x2, z2 = x3, z3
    return (x2 * pow(z2, p - 2, p) % p).to_bytes(32, "little")


# ---------------------------------------------------------------- ChaCha20-Poly1305

def _block(key, counter, nonce):
    m = 0xffffffff
    s = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574, *struct.unpack("<8I", key), counter, *struct.unpack("<3I", nonce)]
    w = s[:]

    def q(a, b, c, d):
        w[a] = (w[a] + w[b]) & m; w[d] ^= w[a]; w[d] = (w[d] << 16 | w[d] >> 16) & m
        w[c] = (w[c] + w[d]) & m; w[b] ^= w[c]; w[b] = (w[b] << 12 | w[b] >> 20) & m
        w[a] = (w[a] + w[b]) & m; w[d] ^= w[a]; w[d] = (w[d] << 8 | w[d] >> 24) & m
        w[c] = (w[c] + w[d]) & m; w[b] ^= w[c]; w[b] = (w[b] << 7 | w[b] >> 25) & m
    for _ in range(10):
        q(0, 4, 8, 12); q(1, 5, 9, 13); q(2, 6, 10, 14); q(3, 7, 11, 15)
        q(0, 5, 10, 15); q(1, 6, 11, 12); q(2, 7, 8, 13); q(3, 4, 9, 14)
    return struct.pack("<16I", *((a + b) & m for a, b in zip(w, s)))


def _xor(key, nonce, data):
    out = bytearray()
    for i in range(0, len(data), 64):
        out += bytes(a ^ b for a, b in zip(data[i:i + 64], _block(key, 1 + i // 64, nonce)))
    return bytes(out)


def _tag(key, nonce, aad, ct):
    otk = _block(key, 0, nonce)
    r, s = int.from_bytes(otk[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff, int.from_bytes(otk[16:32], "little")
    pad = lambda b: b + bytes(-len(b) % 16)
    m, acc = pad(aad) + pad(ct) + struct.pack("<QQ", len(aad), len(ct)), 0
    for i in range(0, len(m), 16):
        acc = (acc + int.from_bytes(m[i:i + 16] + b"\x01", "little")) * r % (2 ** 130 - 5)
    return ((acc + s) & (1 << 128) - 1).to_bytes(16, "little")


# ---------------------------------------------------------------- DER and certificates

def tlv(tag, body):
    n = len(body)
    if n < 128:
        return bytes([tag, n]) + body
    ln = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([tag, 128 + len(ln)]) + ln + body


def seq(*parts):
    return tlv(48, b"".join(parts))


def integer(v):
    return tlv(2, v.to_bytes(v.bit_length() // 8 + 1, "big"))


def oid(t):
    a = [int(x) for x in t.split(".")]
    out = bytes([a[0] * 40 + a[1]])
    for v in a[2:]:
        b = bytes([v & 127])
        while v > 127:
            v >>= 7
            b = bytes([v & 127 | 128]) + b
        out += b
    return tlv(6, out)


def name(cn):
    return seq(tlv(49, seq(oid("2.5.4.3"), tlv(12, cn.encode()))))


def ext(which, value, critical=False):
    return seq(oid(which), tlv(1, b"\xff") if critical else b"", tlv(4, value))


ECDSA_SHA256 = seq(oid("1.2.840.10045.4.3.2"))
BC_CA = ext("2.5.29.19", seq(tlv(1, b"\xff")), True)
BC_LEAF = ext("2.5.29.19", seq(), True)
KU_CA = ext("2.5.29.15", tlv(3, b"\x01\x06"), True)
KU_LEAF = ext("2.5.29.15", tlv(3, b"\x07\x80"), True)


def eku(*oids):
    return ext("2.5.29.37", seq(*(oid(o) for o in oids)))


SERVER_AUTH, CLIENT_AUTH, EMAIL = "1.3.6.1.5.5.7.3.1", "1.3.6.1.5.5.7.3.2", "1.3.6.1.5.5.7.3.4"


def san(*names):
    return ext("2.5.29.17", seq(*(tlv(130, n.encode()) for n in names)))


def spki(key):
    return seq(seq(oid("1.2.840.10045.2.1"), oid("1.2.840.10045.3.1.7")), tlv(3, b"\x00" + key.point))


def rsa_spki(n, e):
    return seq(seq(oid("1.2.840.113549.1.1.1"), tlv(5, b"")), tlv(3, b"\x00" + seq(integer(n), integer(e))))


def utc(t):
    return tlv(23, time.strftime("%y%m%d%H%M%SZ", time.gmtime(t)).encode())


def cert(subject, public, issuer, signer, exts, before=None, after=None, version=2, serial=None,
         alg=ECDSA_SHA256, sig=None):
    """A certificate (DER) for the key information `public`, signed by the Key `signer` (or
    with the bytes `sig` as its signature by the algorithm `alg`)."""
    now = time.time()
    body = [tlv(160, integer(version))] if version else []
    body += [integer(serial or int.from_bytes(os.urandom(8), "big")), alg, name(issuer),
             seq(before or utc(now - 86400), after or utc(now + 5 * 86400)), name(subject), public]
    if exts:
        body.append(tlv(163, seq(*exts)))
    tbs = seq(*body)
    return seq(tbs, alg, tlv(3, b"\x00" + (sig or signer.sign(tbs))))


def pem(der):
    import base64
    b = base64.b64encode(der).decode()
    return "-----BEGIN CERTIFICATE-----\n" + "\n".join(b[i:i + 64] for i in range(0, len(b), 64)) + "\n-----END CERTIFICATE-----\n"


class PKI:
    """A root, an intermediate and leaves for a host, all P-256."""
    def __init__(self, host="localhost"):
        self.host = host
        self.rk, self.ik, self.lk = Key(), Key(), Key()
        self.root = cert("Hostile Root", spki(self.rk), "Hostile Root", self.rk, [BC_CA, KU_CA])
        self.leaf = self.make_leaf()

    def make_leaf(self, issuer=None, signer=None, exts=None, **kw):
        return cert(self.host, kw.pop("public", None) or spki(self.lk), issuer or "Hostile Root", signer or self.rk,
                    exts if exts is not None else [BC_LEAF, KU_LEAF, eku(SERVER_AUTH), san(self.host)], **kw)

    def make_inter(self, exts, subject="Hostile Inter", **kw):
        return cert(subject, kw.pop("public", None) or spki(self.ik), "Hostile Root", self.rk, exts, **kw)


# ---------------------------------------------------------------- the server

HASH = "sha256"           # TLS_CHACHA20_POLY1305_SHA256


def _expand(secret, label, ctx, n):
    label = b"tls13 " + label
    info, out, t, i = struct.pack(">H", n) + bytes([len(label)]) + label + bytes([len(ctx)]) + ctx, b"", b"", 1
    while len(out) < n:
        t = hmac.new(secret, t + info + bytes([i]), HASH).digest()
        out, i = out + t, i + 1
    return out[:n]


def _extract(salt, ikm):
    return hmac.new(salt or bytes(32), ikm, HASH).digest()


def _h(b):
    return hashlib.new(HASH, b).digest()


def msg(kind, body):
    return bytes([kind]) + len(body).to_bytes(3, "big") + body


class Conn:
    """One connection of the hostile server; the script (a function of the Conn) drives it."""
    def __init__(self, sock, pki):
        self.s, self.pki, self.out, self.inn, self.buf, self.tr = sock, pki, None, None, b"", b""
        self.request = b""
        self.change = None        # a function of a handshake message's bytes, on its way out
        self.alerts = []

    # records
    def raw(self, b):
        self.s.sendall(b)

    def keys(self, secret):
        return [_expand(secret, b"key", b"", 32), _expand(secret, b"iv", b"", 12), 0, secret]

    def record(self, kind, body, pad=0, version=b"\x03\x03"):
        if self.out is None:
            return self.raw(bytes([kind]) + version + struct.pack(">H", len(body)) + body)
        self.raw(self.sealed(body + bytes([kind]) + bytes(pad)))

    def sealed(self, inner):
        k = self.out
        n = (int.from_bytes(k[1], "big") ^ k[2]).to_bytes(12, "big")
        k[2] += 1
        head = b"\x17\x03\x03" + struct.pack(">H", len(inner) + 16)
        ct = _xor(k[0], n, inner)
        return head + ct + _tag(k[0], n, head, ct)

    def read_record(self):
        while len(self.buf) < 5 or len(self.buf) < 5 + int.from_bytes(self.buf[3:5], "big"):
            d = self.s.recv(65536)
            if not d:
                raise EOFError
            self.buf += d
        n = int.from_bytes(self.buf[3:5], "big")
        kind, body, self.buf = self.buf[0], self.buf[5:5 + n], self.buf[5 + n:]
        if self.inn is None or kind == 20:
            return kind, body
        k = self.inn
        nonce = (int.from_bytes(k[1], "big") ^ k[2]).to_bytes(12, "big")
        k[2] += 1
        assert _tag(k[0], nonce, b"\x17\x03\x03" + struct.pack(">H", n), body[:-16]) == body[-16:], "the client's record does not authenticate"
        inner = _xor(k[0], nonce, body[:-16]).rstrip(b"\0")
        return inner[-1], inner[:-1]

    # the handshake, step by step
    def hello(self, extra=b"", suite=b"\x13\x03", sid=None, versions=b"\x03\x04", legacy=b"\x03\x03", share=None,
              random=None, group=b"\x00\x1d", compression=b"\0", keep_plain=False):
        kind, ch = self.read_record()
        assert kind == 22 and ch[0] == 1
        self.tr = ch
        sent_sid = ch[39:71]
        i = 71
        i += 2 + int.from_bytes(ch[i:i + 2], "big")
        i += 1 + ch[i] + 2
        their = None
        while i < len(ch):
            k, n = struct.unpack(">HH", ch[i:i + 4])
            if k == 51:
                their = ch[i + 4 + 6:i + 4 + n]
            i += 4 + n
        secret = os.urandom(32)
        mine = share if share is not None else x25519(secret, (9).to_bytes(32, "little"))
        x = lambda k, b: struct.pack(">HH", k, len(b)) + b
        exts = (x(43, versions) if versions else b"") + x(51, group + struct.pack(">H", len(mine)) + mine) + extra
        sid = sent_sid if sid is None else sid
        body = legacy + (random or os.urandom(32)) + bytes([len(sid)]) + sid + suite + compression + struct.pack(">H", len(exts)) + exts
        sh = msg(2, body)
        self.tr += sh
        shared = x25519(secret, their) if share is None else bytes(32)
        hs = _extract(_expand(_extract(b"", bytes(32)), b"derived", _h(b""), 32), shared)
        self.c_hs, self.s_hs = _expand(hs, b"c hs traffic", _h(self.tr), 32), _expand(hs, b"s hs traffic", _h(self.tr), 32)
        self.master = _extract(_expand(hs, b"derived", _h(b""), 32), bytes(32))
        if keep_plain:
            return sh
        if self.change:
            sh = self.change(sh)
        self.record(22, sh)
        self.out = self.keys(self.s_hs)

    def hs(self, kind, body, send=True):
        m = msg(kind, body)
        self.tr += m
        if self.change:
            m = self.change(m)
        if send:
            self.record(22, m)
        return m

    def encrypted_extensions(self, exts=b"", **kw):
        return self.hs(8, struct.pack(">H", len(exts)) + exts, **kw)

    def certificate(self, chain=None, ctx=b"", entry_ext=b"", **kw):
        ls = b"".join(len(c).to_bytes(3, "big") + c + struct.pack(">H", len(entry_ext)) + entry_ext
                      for c in (chain or [self.pki.leaf]))
        return self.hs(11, bytes([len(ctx)]) + ctx + len(ls).to_bytes(3, "big") + ls, **kw)

    def verify(self, key=None, context=b"TLS 1.3, server CertificateVerify", alg=b"\x04\x03", transcript=None, sig=None, **kw):
        what = b" " * 64 + context + b"\0" + _h(self.tr if transcript is None else transcript)
        sig = sig if sig is not None else (key or self.pki.lk).sign(what)
        return self.hs(15, alg + struct.pack(">H", len(sig)) + sig, **kw)

    def finished(self, wrong=False, switch=True, **kw):
        f = hmac.new(_expand(self.s_hs, b"finished", b"", 32), _h(self.tr), HASH).digest()
        if wrong:
            f = bytes([f[0] ^ 1]) + f[1:]
        m = self.hs(20, f, **kw)
        self.app_keys = (_expand(self.master, b"c ap traffic", _h(self.tr), 32), _expand(self.master, b"s ap traffic", _h(self.tr), 32))
        if switch:
            self.out = self.keys(self.app_keys[1])
        return m

    def handshake(self, chain=None, **kw):
        self.hello()
        self.encrypted_extensions()
        self.certificate(chain, **kw)
        self.verify()
        self.finished()

    def client_finished(self):
        """The client's Finished, checked; then its request (until the blank line)."""
        self.inn = self.keys(self.c_hs)
        while True:
            kind, body = self.read_record()
            if kind == 21:
                self.alerts.append(body)
                raise EOFError
            if kind != 20:
                break
        want = msg(20, hmac.new(_expand(self.c_hs, b"finished", b"", 32), _h(self.tr), HASH).digest())
        assert kind == 22 and body == want, "the client's Finished is wrong"
        self.inn = self.keys(self.app_keys[0])

    def get_request(self):
        self.client_finished()
        while b"\r\n\r\n" not in self.request:
            kind, body = self.read_record()
            if kind != 23:
                raise EOFError
            self.request += body

    def answer(self, body=b"hello", head=b"HTTP/1.0 200 ok\r\n\r\n"):
        self.record(23, head + body)

    def bye(self):
        self.record(21, b"\x01\x00")

    def key_update(self, ask=0, tail=b"", switch=True):
        self.record(22, msg(24, bytes([ask])) + tail)
        if switch:
            self.out = self.keys(_expand(self.out[3], b"traffic upd", b"", 32))


class Server(threading.Thread):
    """Runs script(conn) for each connection on 127.0.0.1; `got` keeps the Conns."""
    def __init__(self, pki, script):
        super().__init__(daemon=True)
        self.pki, self.script, self.got, self.errors = pki, script, [], []
        self.ls = socket.socket()
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(16)
        self.port = self.ls.getsockname()[1]
        self.start()

    def run(self):
        while True:
            try:
                s, _ = self.ls.accept()
            except OSError:
                return
            threading.Thread(target=self.one, args=(s,), daemon=True).start()

    def one(self, s):
        c = Conn(s, self.pki)
        self.got.append(c)
        try:
            self.script(c)
        except (EOFError, OSError):
            pass
        except Exception as e:           # a mistake of the attack's own must not pass for a refusal
            self.errors.append(repr(e))
        # a fatal alert of the client's, if any is still coming
        try:
            s.settimeout(2)
            c.inn = c.inn or (c.keys(c.c_hs) if hasattr(c, "c_hs") else None)
            while True:
                kind, body = c.read_record()
                if kind == 21:
                    c.alerts.append(body)
        except Exception:
            pass
        s.close()

    def stop(self):
        # shutdown() wakes the thread waiting in accept(); close() alone does not
        try:
            self.ls.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.ls.close()
