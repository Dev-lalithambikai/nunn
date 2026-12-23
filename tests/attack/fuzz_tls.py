#!/usr/bin/env python3
"""Attack lab: the network edge's TLS 1.3 client (aios/lotus/tls.nn, x509.nn; decisions
153 and 190) against a server that lies (hostile_tls.py), on this machine only.

OpenSSL's s_server (tests/compare_tls.py) cannot be made to break the protocol; this
server can. It holds everything a real attacker could: a certificate that is good but
for one thing, or a good certificate without its key, or keys and certificate all good
and a protocol broken at one step. For every script the client must end with an error of
its own ("error: ..." or "error after ..."): an answer accepted, a crash of the program
or a client that never ends is a finding. The honest scripts must be answered.

    python3 tests/attack/fuzz_tls.py [--mutations 60] [--seed 1] [--only TEXT]
"""
import argparse, os, pathlib, random, struct, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostile_tls as ht  # noqa: E402
from hostile_tls import (BC_CA, BC_LEAF, CLIENT_AUTH, EMAIL, KU_CA, KU_LEAF, SERVER_AUTH, eku, ext, integer, msg, oid,  # noqa: E402
                         san, seq, tlv)

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
LOTUS = ROOT / "aios" / "lotus"

CLIENT = r"""
import tls
import x509
import owner as og
import bytes as by
import bignum as bn
import ecdsa as ec
let a = args()
if a[0] == "ecdsa" {
    // one line a case: point, hash, r, s in hexadecimal
    let c = ec.curve("P-256")
    for line in lines(read(a[1])) {
        let f = split(line, " ")
        if len(f) == 4 {
            print(ec.verify(c, ec.public_key(c, by.from_hex(f[0])), by.from_hex(f[1]), bn.from_hex(f[2]), bn.from_hex(f[3])))
        }
    }
} else if a[0] == "chains" {
    // one line a case: host and certificates in hexadecimal
    let roots = x509.roots(read(a[2]))
    for line in lines(read(a[1])) {
        let f = split(line, " ")
        if len(f) == 2 {
            var ders = []
            for h in split(f[1], ",") { push(ders, by.from_hex(h)) }
            let why = x509.check_chain(ders, f[0], roots, x509.stamp(og.unix_now()))
            if why == "" { print("accept") } else { print("refuse " + why) }
        }
    }
} else {
    let roots = x509.roots(read(a[2]))
    var s = tls.connect_via(a[0], "127.0.0.1", int(a[1]), roots, x509.stamp(og.unix_now()), 12)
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
        s = tls.close_tls(r[0])
        if s["error"] != "" { print("error after", len(all), "bytes:", s["error"]) }
        else { print("answer", len(all), by.hex(by.part(all, 0, min(len(all), 64)))) }
    }
}
"""


def scripts(pki):
    """name -> (script, honest)"""
    out = {}

    def bad(name):
        return lambda f: out.__setitem__(name, (f, False))

    def good(name):
        return lambda f: out.__setitem__(name, (f, True))

    def finish(c, body=b"hello"):
        c.get_request()
        c.answer(body)
        c.bye()

    # ------------------------------------------------ honest
    @good("an honest server")
    def _(c):
        c.handshake()
        finish(c)

    @good("one ChangeCipherSpec, tickets, padding, an empty record and both kinds of KeyUpdate")
    def _(c):
        c.hello()
        c.record_ccs = c.raw(b"\x14\x03\x03\x00\x01\x01")
        c.encrypted_extensions()
        c.certificate()
        c.verify()
        c.finished()
        c.get_request()
        c.record(22, msg(4, bytes(13)))
        c.record(23, b"", pad=100)
        c.record(23, b"HTTP/1.0 200 ok\r\n", pad=33)
        c.key_update(0)
        c.record(23, b"\r\nhel")
        c.key_update(1)
        c.record(23, b"lo")
        c.bye()

    @good("the handshake in one record and the answer in tiny ones")
    def _(c):
        c.hello()
        body = c.encrypted_extensions(send=False) + c.certificate(send=False) + c.verify(send=False)
        body += c.finished(send=False, switch=False)
        for i in range(0, len(body), 100):
            c.record(22, body[i:i + 100])
        c.out = c.keys(c.app_keys[1])
        c.get_request()
        for b in b"HTTP/1.0 200 ok\r\n\r\nhello":
            c.record(23, bytes([b]))
        c.bye()

    # ------------------------------------------------ who the server is
    @bad("CertificateVerify by another key")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(key=ht.Key()); c.finished(); finish(c)

    @bad("no CertificateVerify")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.finished(); finish(c)

    @bad("no Certificate and no CertificateVerify")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.finished(); finish(c)

    @bad("CertificateVerify replayed from another handshake")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(transcript=b"another"); c.finished(); finish(c)

    @bad("CertificateVerify with the client's context string")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate()
        c.verify(context=b"TLS 1.3, client CertificateVerify"); c.finished(); finish(c)

    @bad("CertificateVerify named P-384 for a P-256 key")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(alg=b"\x05\x03"); c.finished(); finish(c)

    @bad("CertificateVerify named RSA-PSS for a P-256 key")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(alg=b"\x08\x04"); c.finished(); finish(c)

    for label, sig in {"empty": b"", "r = s = 0": seq(integer(0), integer(0)), "s = n": seq(integer(1), integer(ht.N)),
                       "r = n": seq(integer(ht.N), integer(1)), "not DER": b"\x30\x80", "r and s huge": seq(integer(1 << 4000), integer(1 << 4000)),
                       "negative": seq(tlv(2, b"\x80"), tlv(2, b"\x81"))}.items():
        def f(c, sig=sig):
            c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(sig=sig); c.finished(); finish(c)
        bad("a signature that is " + label)(f)

    @bad("a certificate for a key that is not on the curve")
    def _(c):
        off = type("K", (), {"point": b"\x04" + bytes(63) + b"\x07"})
        c.hello(); c.encrypted_extensions(); c.certificate(chain=[pki.make_leaf(public=ht.spki(off))]); c.verify(); c.finished(); finish(c)

    @bad("an empty certificate list")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.hs(11, bytes(4)); c.verify(); c.finished(); finish(c)

    @bad("a certificate request context")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(ctx=b"x"); c.verify(); c.finished(); finish(c)

    @bad("an extension not asked for with the certificate")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(entry_ext=b"\x00\x12\x00\x01x"); c.verify(); c.finished(); finish(c)

    @bad("a hundred certificates")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(chain=[pki.leaf] * 100); c.verify(); c.finished(); finish(c)

    # ------------------------------------------------ the server's Finished and the transcript
    @bad("a wrong Finished")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(); c.finished(wrong=True); finish(c)

    @bad("no Finished")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(); c.finished(send=False); finish(c)

    @bad("Finished twice")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify()
        m = c.finished(send=False, switch=False)
        c.record(22, m + m)
        c.out = c.keys(c.app_keys[1])
        finish(c)

    @bad("application data before Finished")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.certificate(); c.verify(); c.record(23, b"early"); c.finished(); finish(c)

    # ------------------------------------------------ ServerHello
    def hello(name, **kw):
        def f(c):
            c.hello(**kw); c.encrypted_extensions(); c.certificate(); c.verify(); c.finished(); finish(c)
        bad(name)(f)
    hello("TLS 1.2 in supported_versions", versions=b"\x03\x03")
    hello("no supported_versions", versions=b"")
    hello("no supported_versions and the TLS 1.2 downgrade mark", versions=b"", random=bytes(24) + b"DOWNGRD\x01")
    hello("two versions", versions=b"\x03\x04\x03\x03")
    hello("legacy version 1.3", legacy=b"\x03\x04")
    hello("a session id not ours", sid=b"\x07" * 32)
    hello("no session id", sid=b"")
    hello("a cipher suite not offered (AES-128)", suite=b"\x13\x01")
    hello("a TLS 1.2 cipher suite", suite=b"\xc0\x2f")
    hello("compression", compression=b"\x01")
    hello("a key share of zeros", share=bytes(32))
    hello("a key share of order 8", share=bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800"))
    hello("a key share of p (zero again)", share=(2 ** 255 - 19).to_bytes(32, "little"))
    hello("a short key share", share=bytes(31))
    hello("a key share of another group", group=b"\x00\x17")
    hello("supported_versions twice", extra=b"\x00\x2b\x00\x02\x03\x04")
    hello("early data accepted in ServerHello", extra=b"\x00\x2a\x00\x00")
    hello("a pre-shared key chosen", extra=b"\x00\x29\x00\x02\x00\x00")
    hello("HelloRetryRequest", random=bytes.fromhex("cf21ad74e59a6111be1d8c021e65b891c2a211167abb8c5e079e09e2c8a8339c"))

    @bad("EncryptedExtensions in the clear, in ServerHello's record")
    def _(c):
        sh = c.hello(keep_plain=True)
        ee = c.encrypted_extensions(send=False)
        c.record(22, sh + ee)
        c.out = c.keys(c.s_hs)
        c.certificate(); c.verify(); c.finished(); finish(c)

    @bad("the first byte of EncryptedExtensions in ServerHello's record")
    def _(c):
        sh = c.hello(keep_plain=True)
        ee = c.encrypted_extensions(send=False)
        c.record(22, sh + ee[:1])
        c.out = c.keys(c.s_hs)
        c.record(22, ee[1:])
        c.certificate(); c.verify(); c.finished(); finish(c)

    @bad("a ChangeCipherSpec before ServerHello's keys twice")
    def _(c):
        c.hello()
        c.raw(b"\x14\x03\x03\x00\x01\x01" * 2)
        c.encrypted_extensions(); c.certificate(); c.verify(); c.finished(); finish(c)

    @bad("a ChangeCipherSpec after Finished")
    def _(c):
        c.handshake()
        c.get_request()
        c.raw(b"\x14\x03\x03\x00\x01\x01")
        c.answer(); c.bye()

    @bad("ALPN not asked for")
    def _(c):
        c.hello(); c.encrypted_extensions(b"\x00\x10\x00\x05\x00\x03\x02h2"); c.certificate(); c.verify(); c.finished(); finish(c)

    @bad("a client certificate asked for")
    def _(c):
        c.hello(); c.encrypted_extensions(); c.hs(13, b"\x00\x00\x08\x00\x0d\x00\x04\x00\x02\x04\x03"); c.certificate(); c.verify(); c.finished(); finish(c)

    # ------------------------------------------------ after the handshake
    def after(name, f):
        def g(c):
            c.handshake()
            c.get_request()
            f(c)
        bad(name)(g)
    after("the answer cut without close_notify", lambda c: c.answer())
    after("the answer cut inside a record", lambda c: (c.answer(), c.raw(b"\x17\x03\x03\x01\x00abc")))
    after("an answer in the clear", lambda c: c.raw(b"\x17\x03\x03\x00\x18HTTP/1.0 200 ok\r\n\r\nhello"))
    after("an answer as a plain handshake-time record", lambda c: c.raw(b"\x16\x03\x03\x00\x05hello"))
    after("close_notify in the clear", lambda c: (c.answer(), c.raw(b"\x15\x03\x03\x00\x02\x01\x00")))
    after("a fatal alert after the answer", lambda c: (c.answer(), c.record(21, b"\x02\x28")))
    after("a broken alert", lambda c: (c.answer(), c.record(21, b"\x01")))
    after("a record sent twice", lambda c: (lambda r: (c.raw(r), c.raw(r), c.bye()))(c.sealed(b"HTTP/1.0 200 ok\r\n\r\nhello\x17")))
    after("a record of zeros only", lambda c: (c.answer(), c.raw(c.sealed(bytes(20))), c.bye()))
    after("a record of an unknown type", lambda c: (c.answer(), c.record(99, b"x"), c.bye()))
    after("a heartbeat record", lambda c: (c.answer(), c.record(24, b"\x01\x40\x00"), c.bye()))
    after("a record one byte too long", lambda c: (c.raw(c.sealed(b"HTTP/1.0 200 ok\r\n\r\n" + b"x" * 16366 + b"\x17")), c.bye()))
    after("a record that is only a tag", lambda c: (c.answer(), c.raw(c.sealed(b"")), c.bye()))
    after("ClientHello after the handshake", lambda c: (c.answer(), c.record(22, msg(1, bytes(40))), c.bye()))
    after("a client certificate asked for late", lambda c: (c.answer(), c.record(22, msg(13, b"\x00\x00\x00")), c.bye()))
    after("a KeyUpdate of 2", lambda c: (c.answer(), c.key_update(2), c.bye()))
    after("a KeyUpdate with more after it in its record", lambda c: (c.answer(), c.key_update(0, tail=msg(4, bytes(13))), c.bye()))
    after("a KeyUpdate the keys do not follow", lambda c: (c.key_update(0, switch=False), c.answer(), c.bye()))
    after("application data inside a handshake message", lambda c: (c.record(22, msg(4, bytes(13))[:6]), c.answer(), c.record(22, msg(4, bytes(13))[6:]), c.bye()))
    after("close_notify inside a handshake message", lambda c: (c.answer(), c.record(22, msg(4, bytes(13))[:6]), c.bye()))
    after("an empty handshake record", lambda c: (c.answer(), c.record(22, b""), c.bye()))
    after("a handshake message of 16 MB announced", lambda c: (c.record(22, b"\x04\xff\xff\xff" + bytes(9000)), c.answer(), c.bye()))

    # ------------------------------------------------ servers that waste time (the client's
    # patience here is 12 s; a gate held for ever is a gate closed to every app and the owner)
    def slowly(c, data):
        for b in data:
            c.raw(bytes([b]))
            time.sleep(1.5)
    @bad("a ServerHello a byte every 1.5 s")
    def _(c):
        c.read_record()
        slowly(c, b"\x16\x03\x03\x00\x7a" + bytes(60))
    after("an answer a byte every 1.5 s", lambda c: slowly(c, c.sealed(b"HTTP/1.0 200 ok\r\n\r\n" + bytes(20) + b"\x17")))

    def endless(kind, body):
        def f(c):
            end = time.time() + 30
            while time.time() < end:
                c.record(kind, body)
        return f
    after("empty records without end", endless(23, b""))
    after("tickets without end", endless(22, msg(4, bytes(13))))

    def updates(c):
        end = time.time() + 30
        while time.time() < end:
            c.key_update(1)
    after("key updates without end", updates)
    return out


def chains(pki):
    """name -> (list of certificates, wanted: True accept, False refuse)"""
    out = {}
    std = [BC_LEAF, KU_LEAF, eku(SERVER_AUTH), san(pki.host)]
    under = lambda exts=std, **kw: pki.make_leaf(issuer="Hostile Inter", signer=pki.ik, exts=exts, **kw)
    leaf = under()
    inter = lambda *exts, **kw: pki.make_inter(list(exts), **kw)
    nc = lambda critical: ext("2.5.29.30", seq(tlv(160, seq(tlv(130, b"other.example")))), critical)
    out["honest, under the root"] = ([pki.leaf], True)
    out["honest, under an intermediate"] = ([leaf, inter(BC_CA, KU_CA)], True)
    out["an intermediate for servers"] = ([leaf, inter(BC_CA, KU_CA, eku(SERVER_AUTH, CLIENT_AUTH))], True)
    out["the leaf twice"] = ([leaf, leaf, inter(BC_CA, KU_CA)], True)
    out["an intermediate for e-mail only"] = ([leaf, inter(BC_CA, KU_CA, eku(EMAIL))], False)
    out["an intermediate for clients only"] = ([leaf, inter(BC_CA, KU_CA, eku(CLIENT_AUTH))], False)
    out["an intermediate for another domain (critical)"] = ([leaf, inter(BC_CA, KU_CA, nc(True))], False)
    out["an intermediate for another domain (not critical)"] = ([leaf, inter(BC_CA, KU_CA, nc(False))], False)
    out["an intermediate that is not a CA"] = ([leaf, inter(BC_LEAF, KU_CA)], False)
    out["an intermediate with no basic constraints"] = ([leaf, inter(KU_CA)], False)
    out["an intermediate that may not sign certificates"] = ([leaf, inter(BC_CA, KU_LEAF)], False)
    out["an intermediate of version 1"] = ([leaf, inter(version=0)], False)
    out["an expired intermediate"] = ([leaf, inter(BC_CA, KU_CA, after=ht.utc(time.time() - 60))], False)
    out["an intermediate not valid yet"] = ([leaf, inter(BC_CA, KU_CA, before=ht.utc(time.time() + 3600))], False)
    out["an expired leaf"] = ([pki.make_leaf(after=ht.utc(time.time() - 60))], False)
    out["a leaf not valid yet"] = ([pki.make_leaf(before=ht.utc(time.time() + 3600))], False)
    out["a leaf used as a CA"] = ([pki.make_leaf(issuer=pki.host, signer=pki.lk, exts=std), pki.leaf], False)
    fake = ht.Key()
    out["an issuer's name with another key"] = ([pki.make_leaf(signer=fake)], False)
    out["a root of the server's own"] = ([pki.make_leaf(signer=fake), ht.cert("Hostile Root", ht.spki(fake), "Hostile Root", fake, [BC_CA, KU_CA])], False)
    out["a loop of two CAs"] = ([pki.make_leaf(issuer="Loop A", signer=fake),
                                ht.cert("Loop A", ht.spki(fake), "Loop B", fake, [BC_CA, KU_CA]),
                                ht.cert("Loop B", ht.spki(fake), "Loop A", fake, [BC_CA, KU_CA])], False)
    # names
    h = pki.host
    for label, names, ok in [("no names", [], False), ("another name", ["example.org"], False), ("the name with a NUL and more", [h + "\0.evil.example"], False),
                             ("a name that only starts with it", [h + ".evil.example"], False), ("a name that only ends with it", ["evil" + h], False),
                             ("a wildcard for everything", ["*"], False), ("a wildcard for a top-level domain", ["*.test"], False),
                             ("a wildcard inside a label", [h.replace("gate", "g*")], False), ("a trailing dot", [h + "."], False),
                             ("upper case", [h.upper()], True)]:
        out["a leaf for " + label] = ([pki.make_leaf(exts=std[:3] + ([san(*names)] if names else []))], ok)
    out["the name only as an e-mail address"] = ([pki.make_leaf(exts=std[:3] + [ext("2.5.29.17", seq(tlv(129, h.encode())))])], False)
    out["a leaf that may only encrypt keys"] = ([pki.make_leaf(exts=[BC_LEAF, ext("2.5.29.15", tlv(3, b"\x05\x20"), True), std[2], std[3]])], False)
    out["a leaf for signing code"] = ([pki.make_leaf(exts=[BC_LEAF, KU_LEAF, eku("1.3.6.1.5.5.7.3.3"), std[3]])], False)
    out["a critical extension no one knows"] = ([pki.make_leaf(exts=std + [ext("1.2.3.4", b"\x05\x00", True)])], False)
    out["an extension twice"] = ([pki.make_leaf(exts=std + [san(h)])], False)
    # malformed values: anything but a crash; all of these must be refused
    ku = lambda b: pki.make_leaf(exts=[BC_LEAF, ext("2.5.29.15", tlv(3, b)), std[2], std[3]])
    out["a key usage of 40 bytes"] = ([ku(b"\x00" + b"\xff" * 40)], False)
    out["a key usage of 9 bytes"] = ([ku(b"\x00" + b"\xff" * 9)], False)
    out["an empty key usage"] = ([ku(b"\x00")], False)
    out["a path length of 1000 bits"] = ([leaf, inter(ext("2.5.29.19", seq(tlv(1, b"\xff"), integer(1 << 1000)), True), KU_CA)], False)
    out["a negative path length"] = ([leaf, inter(ext("2.5.29.19", seq(tlv(1, b"\xff"), tlv(2, b"\xff")), True), KU_CA)], False)
    for label, t in {"Z inside": tlv(23, b"26Z101000000Z"), "all Z": tlv(23, b"Z" * 13), "no digits": tlv(23, b"            Z"),
                     "empty": tlv(23, b""), "an offset": tlv(23, b"2601010000+0530"), "month 13": tlv(23, b"261301000000Z"),
                     "day 0": tlv(23, b"260100000000Z"), "hour 24": tlv(23, b"260101240000Z"), "fractions": tlv(24, b"20260101000000.5Z"),
                     "a long year": tlv(24, b"120260101000000Z"), "an integer": integer(5)}.items():
        out["a start time with " + label] = ([pki.make_leaf(before=t)], False)
        out["an end time with " + label] = ([pki.make_leaf(after=t)], False)
    n = (1 << 8191) + 1
    slow = ht.rsa_spki(n, (1 << 255) + 1)
    rsa, junk = seq(oid("1.2.840.113549.1.1.11"), tlv(5, b"")), b"\x01" * 1024
    out["nine 8192-bit RSA CAs with a 256-bit exponent"] = (
        [under(alg=rsa, sig=junk)] + [pki.make_inter([BC_CA, KU_CA], public=slow) for _ in range(9)], False)
    for bits in (8192, 4096):
        out[f"nine {bits}-bit RSA CAs with the usual exponent"] = (
            [under(alg=rsa, sig=junk[:bits // 8])] + [pki.make_inter([BC_CA, KU_CA], public=ht.rsa_spki((1 << bits - 1) + 1, 65537)) for _ in range(9)], False)
    out["a critical flag of 1"] = ([pki.make_leaf(exts=std + [seq(oid("1.2.3.4"), tlv(1, b"\x01"), tlv(4, b"\x05\x00"))])], False)
    out["a CA flag of 1"] = ([leaf, inter(ext("2.5.29.19", seq(tlv(1, b"\x01")), True), KU_CA)], False)
    out["a leaf for any purpose only"] = ([pki.make_leaf(exts=[BC_LEAF, KU_LEAF, eku("2.5.29.37.0"), std[3]])], False)
    return out


def edges(rng):
    """ECDSA P-256 verifications at the places where a curve library goes wrong: sums that
    double, that cancel, that meet G; keys G and -G; r and s at the ends of their range; an
    x coordinate at or above n; hashes of 0 and above n. (point, hash, r, s, good)"""
    N, G = ht.N, ht.G
    enc = lambda q: b"\x04" + q[0].to_bytes(32, "big") + q[1].to_bytes(32, "big")
    out = []

    def verify(q, e, r, s):
        if not (0 < r < N and 0 < s < N):
            return False
        w = pow(s, -1, N)
        p = ht._add(ht._mul(e * w % N, G), ht._mul(r * w % N, q))
        return p is not None and p[0] % N == r

    def add(q, e, r, s):
        out.append((enc(q), (e % 2 ** 256).to_bytes(32, "big"), r, s, verify(q, e % 2 ** 256, r, s)))
    for d in [1, 2, 3, N - 1, N - 2, (N + 1) // 2] + [rng.randrange(1, N) for _ in range(1)]:
        q = ht._mul(d, G)
        for u1, u2 in [(0, 1), (1, 1), (1, N - 1), (d, 1), (N - d, 1), (d, N - 1), (2 * d % N, 1), (N - 2 * d % N, 2), (2, 2), (N - 1, 1),
                       (rng.randrange(N), rng.randrange(1, N)), (1 << 255, 1), (rng.randrange(N), 1 << 254)]:
            p = ht._add(ht._mul(u1, G), ht._mul(u2, q))
            r = p[0] % N if p else 5
            if r == 0:
                continue
            s = r * pow(u2, -1, N) % N
            add(q, u1 * s % N, r, s)
            add(q, u1 * s % N, r, N - s)            # the other s is as good
            add(q, u1 * s % N + 1, r, s)
            if u1 * s % N + N < 2 ** 256:
                add(q, u1 * s % N + N, r, s)        # a hash above n
    q = ht._mul(rng.randrange(1, N), G)
    for r in (0, 1, N - 1, N, N + 1, ht.P - 1, ht.P, 2 ** 256 - 1, 2 ** 300):
        for s in (0, 1, N - 1, N, N + 1, 2 ** 300):
            add(q, 7, r, s)
    # an x coordinate from n to p - 1 (about one point in 2^128, so built the other way):
    # x is a point's, r = x - n; the key that fits it is q = (R - e/s G) s/r
    x = N
    while pow(x ** 3 - 3 * x + 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b, (ht.P - 1) // 2, ht.P) != 1 or x == N:
        x += 1
    y = pow(x ** 3 - 3 * x + 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b, (ht.P + 1) // 4, ht.P)
    r, s, e = x - N, rng.randrange(1, N), rng.randrange(N)
    q = ht._mul(s * pow(r, -1, N) % N, ht._add((x, y), ht._mul((-e * pow(s, -1, N)) % N, G)))
    assert verify(q, e, r, s)
    add(q, e, r, s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    findings, checks = [], 0
    pki = ht.PKI("gate.test")
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        roots = d / "roots.pem"
        roots.write_text(ht.pem(pki.root))
        driver = LOTUS / f".fuzz_tls_{os.getpid()}.nn"
        driver.write_text(CLIENT)
        try:
            b = subprocess.run([str(NUNNC), "build", str(driver), "-o", str(d / "client")], capture_output=True, text=True)
        finally:
            driver.unlink()
        if b.returncode:
            sys.exit("could not build the client:\n" + b.stderr)

        def client(port, timeout=75):
            try:
                r = subprocess.run([str(d / "client"), pki.host, str(port), str(roots)], capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return "STUCK for %d s" % timeout
            return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "CRASH " + (r.stderr + r.stdout).strip()[-200:]

        for name, (script, honest) in scripts(pki).items():
            if a.only not in name:
                continue
            srv = ht.Server(pki, script)
            t0 = time.time()
            got = client(srv.port)
            took = time.time() - t0
            srv.stop()
            checks += 1
            hello = b"HTTP/1.0 200 ok\r\n\r\nhello".hex()
            ok = got == f"answer 24 {hello}" if honest else got.startswith("error")
            if honest and srv.errors:
                ok = False
            if not honest and took > 12 + 30 + 10:      # its patience, one silence, and the work itself
                ok = False
            # a request must never have left for a server that did not prove who it is
            print("ok     " if ok else "FINDING", f"{took:5.1f}s", name, "-", got[:110], *srv.errors[:1])
            if not ok:
                findings.append(f"{name}: {got[:160]}")
        # handshake messages changed on their way out by the server itself, so past every
        # record's tag: the client must give an error of its own, never stop or hang
        if not a.only:
            t0, wrong = time.time(), 0
            for _ in range(a.mutations * 2):

                which, sent = rng.randrange(5), []

                # (the defaults keep them this round's: the last round's server may still be running)
                def change(m, which=which, sent=sent):
                    sent.append(m)
                    if len(sent) - 1 != which:
                        return m
                    while True:
                        m = bytearray(sent[which])
                        for _ in range(rng.choice([1, 1, 2, 4])):
                            j = min(rng.randrange(len(m)), rng.randrange(len(m)))      # more often near the start
                            how = rng.randrange(4)
                            if how == 0:
                                m[j] = rng.choice([0, 1, 127, 128, 255, rng.randrange(256)])
                            elif how == 1:
                                m[j:j] = rng.randbytes(rng.randrange(1, 9))
                            elif how == 2 and len(m) > 12:
                                del m[j:j + rng.randrange(1, 9)]
                            else:
                                m[j] ^= 1 << rng.randrange(8)
                        if rng.random() < 0.7 and len(m) >= 4:       # with a length that fits, most of the time
                            m[1:4] = (len(m) - 4).to_bytes(3, "big")
                        if bytes(m) != sent[which]:
                            sent[which] = bytes(m)
                            return bytes(m)

                def script(c, change=change):
                    c.change = change
                    c.handshake()
                    c.change = None
                    c.get_request()
                    c.answer()
                    c.bye()
                srv = ht.Server(pki, script)
                got = client(srv.port)
                srv.stop()
                checks += 1
                # (a change may leave a message that means the same, such as other random bytes
                # in the ServerHello: then the client's keys differ and it still must refuse)
                if not got.startswith("error"):
                    wrong += 1
                    findings.append(f"message {which} changed, {got[:120]}: {sent[which][:60].hex() if len(sent) > which else ''}")
            print(f"{a.mutations * 2} changed handshake messages, {wrong} not refused ({time.time() - t0:.0f} s)")
        # certificates, without a connection: each case in a process of its own first (a
        # crash must name its case), then mutated ones together
        cs = {k: v for k, v in chains(pki).items() if a.only in k}

        def judge(cases, timeout=60):
            f = d / "chains.txt"
            f.write_text("\n".join(pki.host + " " + ",".join(c.hex() for c in ch) for ch in cases) + "\n")
            try:
                r = subprocess.run([str(d / "client"), "chains", str(f), str(roots)], capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return ["STUCK"]
            return r.stdout.splitlines() + (["CRASH " + r.stderr.strip()[-160:]] if r.returncode else [])
        for name, (ch, want) in cs.items():
            t0 = time.time()
            got = (judge([ch]) or ["nothing"])[-1]
            took = time.time() - t0
            checks += 1
            ok = got == "accept" if want else got.startswith("refuse")
            ok = ok and took < 20
            print("ok     " if ok else "FINDING", f"{took:5.1f}s", name, "-", got[:110])
            if not ok:
                findings.append(f"{name}: {got[:160]} ({took:.0f} s)")
        if a.only in "ECDSA at the edges":
            es = edges(rng)
            f = d / "ecdsa.txt"
            f.write_text("".join(f"{p.hex()} {h.hex()} {r:x} {s:x}\n" for p, h, r, s, _ in es))
            r = subprocess.run([str(d / "client"), "ecdsa", str(f)], capture_output=True, text=True)
            got = r.stdout.split()
            wrong = [i for i, (g, e) in enumerate(zip(got, es)) if g != ("true" if e[4] else "false")]
            checks += len(es)
            print(f"ECDSA at the edges: {len(es)} signatures ({sum(e[4] for e in es)} good), {len(wrong)} judged wrongly")
            if wrong or len(got) != len(es):
                findings.append(f"ECDSA at the edges: {[tuple(map(str, es[i][2:])) for i in wrong[:3]]} {r.stderr[-200:]}")
        # bytes changed inside certificates that are then signed again by the real CA: the
        # reader sees them whole, past every signature. Any answer but a crash is allowed.
        if not a.only:
            batch = []
            for _ in range(a.mutations):
                exts = [bytearray(x) for x in (BC_LEAF, KU_LEAF, eku(SERVER_AUTH), san(pki.host))]
                for _ in range(rng.choice([1, 1, 2, 3])):
                    x = rng.choice(exts)
                    how = rng.randrange(3)
                    j = rng.randrange(len(x))
                    if how == 0:
                        x[j] = rng.randrange(256)
                    elif how == 1:
                        x[j] ^= 1 << rng.randrange(8)
                    else:
                        x[j:j] = rng.randbytes(rng.randrange(1, 12))
                t = bytearray(ht.utc(time.time()))
                if rng.random() < 0.3:
                    t[rng.randrange(2, len(t))] = rng.choice(b"Z0129 -+.")
                batch.append([pki.make_leaf(exts=[bytes(x) for x in exts], before=bytes(t))])
            left, done = batch, 0
            while left:
                got = judge(left, timeout=600)
                good = [g for g in got if g == "accept" or g.startswith("refuse")]
                done += len(good)
                if len(good) == len(left):
                    break
                findings.append(f"a changed certificate stopped the reader: {got[-1][:160]} {left[len(good)][0].hex()[:80]}...")
                left = left[len(good) + 1:]
            checks += len(batch)
            print(f"{len(batch)} certificates with changed insides, {done} answered")
    for f in findings:
        print("FINDING:", f)
    print(f"{checks} checks on the TLS client, {len(findings)} findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
