#!/usr/bin/env python3
"""Attack lab: files from outside (models, sounds, pictures, JSON, packages) that lie
(decision 250). Each file is read by a compiled program (nunnc run) and by the
interpreter, and must be read or refused with a plain mistake: no crash, no hang, and no
memory far beyond what the file's size explains.

1. By hand: sizes that overflow when multiplied, offsets outside the file or past 2^64,
   counts and texts far longer than the file, nesting thousands deep, tables of a hundred
   thousand names, many tensors that all claim the same bytes, rows without columns.
2. By chance: good files of every kind with bytes changed, cut out, doubled, and whole
   numbers replaced by the ones readers get wrong.

    python3 tests/attack/fuzz_files.py [how many changed files, default 1500] [seed]
"""
import io, json, os, pathlib, random, resource, struct, subprocess, sys, tempfile, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
U64 = 1 << 64
SECONDS = 20                            # for one file, however slow the machine
findings, done = [], 0

# ------------------------------------------------------------------ good files, small

def safetensors(header, body=b""):
    h = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + body

def st_entry(dt, shape, a, b):
    return {"dtype": dt, "shape": shape, "data_offsets": [a, b]}

def gstr(s):
    s = s.encode() if isinstance(s, str) else s
    return struct.pack("<Q", len(s)) + s

def gguf(meta, tensors, body=b"", n_kv=None, n_t=None):
    """meta: [(name, type, bytes)]; tensors: [(name, sizes, type, offset)]"""
    b = b"GGUF" + struct.pack("<IQQ", 3, len(tensors) if n_t is None else n_t, len(meta) if n_kv is None else n_kv)
    for k, t, v in meta:
        b += gstr(k) + struct.pack("<I", t) + v
    for name, ne, t, off in tensors:
        b += gstr(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d % U64) for d in ne) + struct.pack("<IQ", t, off % U64)
    return b + b"\0" * (-len(b) % 32) + body

def varint(n):
    out = b""
    while True:
        out += bytes([(n & 127) | (128 if n > 127 else 0)])
        n >>= 7
        if not n:
            return out

def pb(num, v):
    if isinstance(v, int):
        return varint(num << 3) + varint(v % U64)
    return varint(num << 3 | 2) + varint(len(v)) + v

def onnx_tensor(name, dims, dt, raw):
    return b"".join(pb(1, d) for d in dims) + pb(2, dt) + pb(8, name) + pb(9, raw)

def onnx(*graph_parts):
    return pb(1, 8) + pb(7, b"".join(graph_parts)) + pb(8, pb(1, b"") + pb(2, 17))

def png(w, h, colour=2, raw=None, depth=8, chop=0):
    c = {0: 1, 2: 3, 4: 2, 6: 4}[colour]
    if raw is None:
        raw = b"".join(bytes([y % 5]) + bytes((x * 7 + y) % 256 for x in range(w * c)) for y in range(h))
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    data = raw if chop else zlib.compress(raw)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, 0)) + chunk(b"IDAT", data) + chunk(b"IEND", b"")

def wav(ch=1, rate=16000, bits=16, body=bytes(range(200)), fmt=1, size=None):
    f = struct.pack("<HHIIHH", fmt, ch, rate, rate * ch * bits // 8 % (1 << 32), ch * bits // 8 % 65536, bits)
    d = b"fmt " + struct.pack("<I", 16) + f + b"data" + struct.pack("<I", len(body) if size is None else size) + body
    return b"RIFF" + struct.pack("<I", len(d) + 4) + b"WAVE" + d

def pth(shape=(2, 3), stride=(3, 1), offset=0, stored=24, count=6, ops=None):
    """A checkpoint {"w": tensor} as torch.save writes it, its pickle written by hand."""
    def num(n):
        return b"\x8a" + bytes([9]) + (n % (1 << 72)).to_bytes(9, "little") if not 0 <= n < 1 << 31 else b"J" + struct.pack("<i", n)
    def tup(t):
        return b"(" + b"".join(map(num, t)) + b"t"
    def txt(s):
        return b"X" + struct.pack("<I", len(s)) + s.encode()
    p = ops if ops is not None else (
        b"\x80\x02}(" + txt("w") + b"ctorch._utils\n_rebuild_tensor_v2\n((" + txt("storage") + b"ctorch\nFloatStorage\n"
        + txt("0") + txt("cpu") + num(count) + b"tQ" + num(offset) + tup(shape) + tup(stride)
        + b"\x89ccollections\nOrderedDict\n)RtRu.")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", p)
        z.writestr("archive/byteorder", "little")
        z.writestr("archive/data/0", struct.pack("<%df" % (stored // 4), *range(stored // 4)))
        z.writestr("archive/version", "3\n")
    return out.getvalue()

TOKENIZER = json.dumps({"version": "1.0", "added_tokens": [{"id": 3, "content": "<s>", "special": True}],
                        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
                        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "\u0120": 4}, "merges": ["a b"]}}).encode()
F32 = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
GOOD = {
    "safetensors": [safetensors({"__metadata__": {"a": "b"}, "w": st_entry("F32", [2, 3], 0, 24), "h": st_entry("F16", [2, 2], 24, 32),
                                 "i": st_entry("I64", [], 32, 40)}, F32 + bytes(range(16)))],
    "gguf": [gguf([("general.architecture", 8, gstr("llama")), ("general.alignment", 4, struct.pack("<I", 32)),
                   ("tokens", 9, struct.pack("<IQ", 8, 2) + gstr("a") + gstr("b")), ("x", 6, struct.pack("<f", 1.5))],
                  [("w", [3, 2], 0, 0), ("q", [32, 2], 8, 32), ("t", [128, 1], 42, 128), ("k", [256], 12, 192)],
                  bytes(i * 7 % 251 for i in range(400)))],
    "onnx": [onnx(pb(1, pb(1, b"x") + pb(2, b"y") + pb(4, b"Gemm") + pb(5, pb(1, b"alpha") + b"\x15" + struct.pack("<f", 1) + pb(20, 1))),
                  pb(2, b"g"), pb(5, onnx_tensor(b"w", [2, 3], 1, F32)), pb(11, pb(1, b"x")), pb(12, pb(1, b"y")))],
    "pth": [pth()],
    "png": [png(5, 4), png(3, 3, 0), png(4, 6, 6)],
    "ppm": [b"P6 2 2 255\n" + bytes(range(12))],
    "wav": [wav(), wav(2, 8000, 8)],
    "json": [TOKENIZER, b'{"a": [1, 2.5e3, -0.0, true, null, "\\ud83d\\ude00\\u0041"], "b": {"c": {}}}'],
}

# ------------------------------------------------------------------ files that lie

def deep(n, a=b"[", b=b"]"):
    return a * n + b * n

def by_hand(add):
    """add(what, extension, bytes) for each file."""
    E = st_entry
    for n in (2000, 200000):
        add(f"safetensors: header nested {n} deep", "safetensors", safetensors(b'{"w":' + deep(n) + b"}"))
        add(f"safetensors: objects nested {n} deep", "safetensors", safetensors(b'{"w":' * n + b"1" + b"}" * n))
        add(f"gguf: lists nested {n} deep", "gguf", gguf([("x", 9, struct.pack("<IQ", 9, 1) * n + struct.pack("<IQ", 0, 0))], []))
        add(f"json: lists nested {n} deep", "json", deep(n))
        add(f"json: objects nested {n} deep", "json", b'{"a":' * n + b"1" + b"}" * n)
        g = b""
        for _ in range(min(n, 3000)):
            g = pb(1, pb(5, pb(1, b"b") + pb(6, g) + pb(20, 5)))
        add(f"onnx: graphs nested {min(n, 3000)} deep", "onnx", pb(7, g))
        add(f"pth: tuples nested {n} deep", "pth", pth(ops=b"\x80\x02)" + b"\x85" * n + b"."))
    for shape in ([1 << 32, 1 << 32], [1 << 62], [1 << 61, 8], [1 << 63, 2], [0, 1 << 62], [1 << 62, 0], [1 << 40, 0],
                  [0, 1 << 40, 1 << 40], [1] * 100000, [1e300], [-1], [2.5], [None], ["2"], [True, 6], [[6]], "6", 6, {"a": 1}):
        for dt in ("F32", "I8"):
            add(f"safetensors: {dt} shape {str(shape)[:40]}", "safetensors", safetensors({"w": E(dt, shape, 0, 0)}))
            add(f"safetensors: {dt} shape {str(shape)[:40]} with 24 bytes", "safetensors", safetensors({"w": E(dt, shape, 0, 24)}, F32))
    for a, b in ((-24, 0), (0, U64), (U64 - 24, U64), (24, 0), (1 << 63, (1 << 63) + 24), (0.5, 24.5), (None, None), ("0", "24"), (1e400, 1e400), (True, 25)):
        add(f"safetensors: offsets {a} {b}", "safetensors", safetensors({"w": E("F32", [6], a, b)}, F32 + b"\0"))
    for n in (0, 1, U64 - 1, U64 - 8, 1 << 63, 1 << 40):
        add(f"safetensors: header length {n}", "safetensors", struct.pack("<Q", n) + b"{}")
    add("safetensors: 60,000 names", "safetensors", safetensors({f"t{i}": 0 for i in range(60000)} | {"w": E("F32", [6], 0, 24)}, F32))
    add("safetensors: 100,000 tensors", "safetensors", safetensors({f"t{i}": E("I8", [0], 0, 0) for i in range(100000)}))
    big = bytes(1 << 20)
    add("safetensors: 2,000 tensors on the same 1 MB", "safetensors", safetensors({f"t{i}": E("F32", [512, 512], 0, 1 << 20) for i in range(2000)}, big))
    add("safetensors: dtype is a list", "safetensors", safetensors({"w": E(["F32"], [6], 0, 24)}, F32))
    add("safetensors: offsets of three", "safetensors", safetensors({"w": {"dtype": "F32", "shape": [6], "data_offsets": [0, 24, 1]}}, F32))
    add("safetensors: broken surrogates", "safetensors", safetensors(b'{"\\ud800\\u0041":1,"\\udc00":2,"\\ud800\\ud800":3}'))
    add("safetensors: not UTF-8", "safetensors", safetensors(b'{"\xff":1}'))
    for t, per in ((0, 1), (24, 1), (8, 32), (12, 256), (42, 64), (143, 128)):
        for ne in ([1 << 32, 1 << 32], [1 << 62], [1 << 61, 8], [1 << 63, 2], [0, 1 << 62], [1 << 62, 0], [1 << 40, 0],
                   [0, 1 << 40, 1 << 40], [1] * 100000, [], [0], [per, U64 - 1]):
            for off in (0, 1 << 40, U64 - 32):
                if off and len(ne) != 2:
                    continue
                add(f"gguf: type {t} sizes {str(ne)[:40]} at {off}", "gguf", gguf([], [("w", ne, t, off)], bytes(256)))
    for off in (U64 - 64, U64 - 32, 1 << 63, 224, 256, 1 << 20):
        add(f"gguf: offset {off}", "gguf", gguf([], [("w", [8, 2], 0, off)], bytes(256)))
    for a in (0, 1, 3, 1 << 31, (1 << 32) - 1):
        add(f"gguf: alignment {a}", "gguf", gguf([("general.alignment", 4, struct.pack("<I", a))], [("w", [8], 0, 0)], bytes(64)))
    add("gguf: alignment 2^63 - 1", "gguf", gguf([("general.alignment", 10, struct.pack("<Q", (1 << 63) - 1))], [("w", [8], 0, 32)], bytes(64)))
    for n in (U64 - 1, 1 << 40, 1 << 63):
        add(f"gguf: {n} settings", "gguf", gguf([], [], n_kv=n))
        add(f"gguf: {n} tensors", "gguf", gguf([], [], n_t=n))
        add(f"gguf: a list of {n}", "gguf", gguf([("x", 9, struct.pack("<IQ", 0, n))], []))
        add(f"gguf: a name of {n} bytes", "gguf", b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, n) + b"abc")
    for n in (1 << 32, 3 << 30):
        add(f"gguf: a name of {n} bytes", "gguf", b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, n) + b"abc")
    add("gguf: 2^32 - 1 sizes", "gguf", b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + gstr("w") + struct.pack("<I", (1 << 32) - 1))
    add("gguf: 100,000 settings", "gguf", gguf([(f"k{i}", 0, b"\1") for i in range(100000)], []))
    add("gguf: 60,000 ternary tensors", "gguf", gguf([], [(f"t{i}", [0], 42, i * 32) for i in range(60000)]))
    add("gguf: 2,000 tensors on the same 1 MB", "gguf", gguf([], [(f"t{i}", [512, 512], 0, 0) for i in range(2000)], big))
    for dims in ([1 << 32, 1 << 32], [1 << 62], [1 << 61, 8], [0, 1 << 62], [1 << 62, 0], [1] * 100000, [-1], [-2, -3]):
        for raw in (b"", F32):
            add(f"onnx: sizes {str(dims)[:40]}, {len(raw)} bytes", "onnx", onnx(pb(5, onnx_tensor(b"w", dims, 1, raw))))
    add("onnx: 100,000 tensors", "onnx", onnx(*[pb(5, onnx_tensor(b"t%d" % i, [0], 1, b"")) for i in range(100000)]))
    add("onnx: 100,000 settings of a node", "onnx", onnx(pb(1, b"".join(pb(5, pb(1, b"a%d" % i) + pb(3, 1) + pb(20, 2)) for i in range(100000)))))
    add("onnx: a length past 2^64", "onnx", b"\x3a" + b"\xff" * 9 + b"\x01")
    for shape, stride in (((1 << 32, 1 << 32), (0, 0)), ((1 << 40,), (0,)), ((1 << 62, 8), (0, 0)), ((2, 3), (-3, 1)), ((2, 3), (1 << 62, 1)),
                          ((0, 1 << 62), (1, 1)), ((1 << 62, 0), (1, 1)), ((1,) * 5000, (1,) * 5000), ((-1,), (1,))):
        add(f"pth: sizes {str(shape)[:40]} strides {str(stride)[:30]}", "pth", pth(shape, stride))
    for off in (-1, 6, 1 << 62, U64):
        add(f"pth: offset {off}", "pth", pth(offset=off))
    for w, h, c in (((1 << 32) - 1, (1 << 32) - 1, 6), (1 << 31, 1 << 31, 2), (0, 0, 2), (0, 5, 2), (5, 0, 2), (1, (1 << 32) - 1, 0), (1 << 30, 4, 6)):
        add(f"png: {w} x {h}", "png", png(w, h, c, raw=bytes(64)))
    # h * (4w + 1) is 2^64 + 1, 2^64 * 2 + 1 ...: a product that wraps to next to nothing
    for k in range(1, 4000):
        n = k * U64 + 1
        hit = next((d for d in range((1 << 32) - 1, (1 << 32) - 1500, -1) if n % d == 0 and (n // d) % 4 == 1 and (n // d) >> 2 < 1 << 32), None)
        if hit:
            add(f"png: {(n // hit) >> 2} x {hit}, whose product wraps", "png", png((n // hit) >> 2, hit, 6, raw=bytes(64)))
            break
    z = zlib.compressobj()
    add("png: 200 MB of zeros for a 2 x 2 picture", "png", png(2, 2, raw=b"".join(z.compress(bytes(1 << 20)) for _ in range(200)) + z.flush(), chop=1))
    add("png: no header", "png", b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 0) + b"IEND")
    add("png: a header of 3 bytes", "png", b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 3) + b"IHDRabc" + bytes(4))
    add("png: a chunk of 4 GB", "png", b"\x89PNG\r\n\x1a\n" + struct.pack(">I", (1 << 32) - 1) + b"IDAT")
    for z in (b"", b"\x78\x9c", b"\x78\x9c\x05", b"\x78\x9c\xed" + b"\xff" * 300, b"\x78\x9c\x05" + b"\x00" * 300, b"\x78\x9c\x01\x00\x00\xff\xff"):
        add(f"png: zlib data {z[:4].hex()}", "png", png(2, 2, raw=z, chop=1))
    for dims in (b"4294967296 4294967296", b"9223372036854775808 2", b"99999999999999999999999 1", b"0 0", b"0 18446744073709551615", b"4000000000 4000000000"):
        add(f"ppm: {dims.decode()}", "ppm", b"P6 " + dims + b" 255\n" + bytes(12))
        add(f"pgm: {dims.decode()}", "pgm", b"P5 " + dims + b" 255\n" + bytes(12))
    for kw in (dict(ch=0), dict(ch=65535), dict(rate=0), dict(rate=(1 << 32) - 1), dict(bits=0), dict(bits=65535), dict(bits=24), dict(fmt=3),
               dict(size=(1 << 32) - 1), dict(size=(1 << 32) - 8), dict(body=b""), dict(ch=65535, body=b"\1")):
        add(f"wav: {kw if 'body' not in kw else 'no sound'}", "wav", wav(**kw))
    add("wav: a chunk of 2^32 - 8 bytes before the sound", "wav", b"RIFF\0\0\0\0WAVEjunk" + struct.pack("<I", (1 << 32) - 8) + bytes(64))
    add("json: 100,000 names", "json", json.dumps({f"k{i}": i for i in range(100000)}).encode())
    add("json: a number of 100,000 digits", "json", b"9" * 100000)
    add("json: 1e999999999", "json", b"[1e999999999, -1e999999999, 1e-999999999]")
    add("json: a text of 300,000 escapes that does not end", "json", b'"' + b'\\"' * 300000)
    for t in (b"", b"[", b'"', b'"\\u', b'"\\ud800\\u', b"-", b"1.", b"\xff", b"nul", b"[1,]", b"\0", b"{\"a\"", b"\xef\xbb\xbf{}"):
        add(f"json: {t!r}", "json", t)

EDGES = [0, 1, 2, 3, 4, 7, 8, 127, 128, 255, 256, 32767, 32768, 65535, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, 1 << 63, U64 - 1, U64 - 8]

def changed(rng, good):
    d = bytearray(good)
    for _ in range(rng.choice([1, 1, 1, 2, 3, 8])):
        if not d:
            break
        i, k = rng.randrange(len(d)), rng.randrange(8)
        if k == 0:
            d[i] ^= 1 << rng.randrange(8)
        elif k == 1:
            d[i] = rng.randrange(256)
        elif k == 2:
            del d[i:i + rng.choice([1, 4, 8, 32])]
        elif k == 3:
            d = d[:i]
        elif k == 4:
            a = rng.randrange(len(d))
            d[i:i] = d[a:a + rng.choice([1, 8, 40])]
        elif k == 5:
            n = rng.choice([1, 2, 4, 8])
            d[i:i + n] = (rng.choice(EDGES) % (1 << 8 * n)).to_bytes(n, rng.choice(["little", "big"]))
        elif k == 6:
            n = rng.choice([4, 8])
            i -= i % n
            d[i:i + n] = (rng.choice(EDGES) % (1 << 8 * n)).to_bytes(n, "little")
        else:
            # a number written in digits (JSON, PPM)
            at = [j for j in range(len(d)) if 48 <= d[j] <= 57]
            if at:
                j = rng.choice(at)
                d[j:j + 1] = str(rng.choice(EDGES)).encode()
    return bytes(d)

# ------------------------------------------------------------------ reading them

# what a program does with a value it was given, so that sizes that lie are used
USE = """
fn use(v) {
    let t = type(v)
    if t == "map" {
        for k in keys(v) { use(v[k]) }
        return
    }
    if t == "tensor" { if len(text(v.shape)) > 0 { let s = sum(v * 1.0) } }
    if t == "audio" { let s = len(text(v.duration)) }
    if t == "image" { let s = pixels(v).shape }
}
"""
READER = USE + """
let a = args()
if a[1] == "json" { use(from_json(read(a[0]))) } else {
    if a[1] == "0" { use(read(a[0])) } else { use(read(a[0], quantize: int(a[1]))) }
}
print("read")
"""

def limit():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))

def run(cmd):
    """(exit status, output, seconds, most memory in MB)"""
    out = tempfile.TemporaryFile()
    t = time.time()
    p = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=out, stderr=out, preexec_fn=limit)
    while True:
        pid, status, use = os.wait4(p.pid, os.WNOHANG)
        if pid:
            break
        if time.time() - t > SECONDS:
            p.kill()
            _, status, use = os.wait4(p.pid, 0)
            status = None
            break
        time.sleep(0.002)
    p.returncode = 0
    out.seek(0)
    return (None if status is None else os.waitstatus_to_exitcode(status)), out.read(4000).decode("utf-8", "replace"), time.time() - t, use.ru_maxrss // 1024

def judge(what, who, size, got, base):
    global done
    done += 1
    code, out, secs, mb = got
    # (a list or a map of a few bytes a value takes some tens of bytes a value in memory)
    room = base + 40 + 80 * size // (1 << 20)
    why = None
    if code is None:
        why = f"still reading after {SECONDS} s"
    elif code not in (0, 1) or "panicked" in out or "Traceback" in out:
        why = f"stopped with status {code}: {out.strip()[-300:]}"
    elif code == 1 and "rror" not in out:
        why = f"no plain mistake: {out[:200]}"
    elif mb > room:
        why = f"took {mb} MB for a file of {size} bytes ({room} allowed)"
    if why:
        findings.append((what, who, why))
        print(f"FINDING: {what} ({who}): {why}", flush=True)

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 250)
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / "reader.nn").write_text(READER)
        native, interp = [NUNNC, "run", t / "reader.nn"], [sys.executable, ROOT / "interpreter" / "nunn.py", t / "reader.nn"]
        def modes(ext):
            return {"json": ["json"], "gguf": ["0", "8", "2"], "safetensors": ["0", "4"]}.get(ext, ["0"])
        base = {}
        for ext, goods in GOOD.items():
            for g in goods:
                p = t / f"good.{ext}"
                p.write_bytes(g)
                for m in modes(ext):
                    for who, cmd in (("nunnc", native), ("interpreter", interp)):
                        code, out, _, mb = run(cmd + [p, m])
                        assert code == 0 and "read" in out, (ext, m, who, out)
                        base[who] = max(base.get(who, 0), mb)
        print(f"good files read: {base} MB", flush=True)
        hand = []
        def add(what, ext, data):
            # (written at once: a child's most memory counts what this program held at its start)
            p = t / f"f{len(hand)}.{ext}"
            p.write_bytes(data)
            hand.append((what, ext, p, len(data)))
        by_hand(add)
        base = {who: max(mb, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024) for who, mb in base.items()}
        def one(job):
            what, ext, p, size = job
            for m in modes(ext):
                w = what + (f", in {m} bits" if m in "842" else "")
                judge(w, "nunnc", size, run(native + [p, m]), base["nunnc"])
                if m in ("json", "0"):
                    judge(w, "interpreter", size, run(interp + [p, m]), base["interpreter"])
            p.unlink()
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(one, hand))
        print(f"{len(hand)} files made by hand done, {len(findings)} findings", flush=True)
        exts = list(GOOD)
        for i in range(n):
            ext = exts[i % len(exts)]
            data = changed(rng, rng.choice(GOOD[ext]))
            p = t / f"c{i}.{ext}"
            p.write_bytes(data)
            m = rng.choice(modes(ext))
            before = len(findings)
            judge(f"changed {ext} number {i}", "nunnc", len(data), run(native + [p, m]), base["nunnc"])
            if i % 5 == 0:
                judge(f"changed {ext} number {i}", "interpreter", len(data), run(interp + [p, m]), base["interpreter"])
            if len(findings) > before:
                print("   ", m, data[:600].hex())
            p.unlink()
    print(f"{done} readings, {len(findings)} findings")
    return 1 if findings else 0

if __name__ == "__main__":
    sys.exit(main())
