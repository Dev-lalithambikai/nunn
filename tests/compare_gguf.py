#!/usr/bin/env python3
"""read("model.gguf") (llama.cpp's file format) against a reader written here
independently, value by value in plain Python.

Random GGUF files are made here (every metadata type, arrays of arrays, F32, F16, BF16,
F64, I8, I16, I32, I64, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K tensors (the K-quants against
a decoder written here the way ggml-quants.c walks a block), and Bonsai's ternary Q2_0,
PQ2_0 and PTQ1_0 (packed here from chosen values, the way their quantizers pack), alignments of 32 and 64, versions 2 and
3), plus broken ones. The interpreter's values must be the reference's bit for bit;
the interpreter, `nunnc run` and (with --native) a native build must print the same.

    python3 tests/compare_gguf.py [--native] [seed] [count]
"""
import os, pathlib, random, struct, subprocess, sys, tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "interpreter"))
import weights  # noqa: E402

TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "IQ4_NL": 20, "IQ4_XS": 23, "Q8_0": 8, "I8": 24, "I16": 25, "I32": 26, "I64": 27, "F64": 28, "BF16": 30,
         "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "Q2_0": 42, "PQ2_0": 142, "PTQ1_0": 143,
         "Q2_0_g128": 42}   # early Bonsai files: type 42 in PrismML's 128-value layout
TERNARY = {"Q2_0": 64, "PQ2_0": 128, "PTQ1_0": 128, "Q2_0_g128": 128}


def pack_ternary(kind, codes, d):
    """One block from its codes (0..3 for the 2-bit kinds, trits 0..2 for PTQ1_0)."""
    draw = struct.pack("<e", float(d))
    if kind != "PTQ1_0":   # Q2_0, PQ2_0 and Q2_0_g128 differ only in values per block
        return draw + bytes(sum(codes[4 * i + k] << (2 * k) for k in range(4)) for i in range(len(codes) // 4))
    def byte(digits):   # most significant digit first, padded to five, scaled into 0..255
        q = 0
        for t in digits + [0] * (5 - len(digits)):
            q = q * 3 + t
        return (q * 256 + 242) // 243
    qs = [byte([codes[16 * n + m] for n in range(5)]) for m in range(16)]
    qs += [byte([codes[80 + 8 * n + m] for n in range(5)]) for m in range(8)]
    qh = [byte([codes[120 + 2 * n + h] for n in range(4)]) for h in range(2)]
    return bytes(qs + qh) + draw
KSIZE = {"Q2_K": 84, "Q3_K": 110, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def ref_k_quant(kind, blk):
    """One K-quant block of 256 values, decoded the way ggml-quants.c walks it (written
    here with plain integers and f32 rounding after each operation)."""
    if kind == "Q2_K":
        # dequantize_row_q2_K: d, dmin at the end; q walks 32 bytes for each 128 values
        d, dmin = f32(struct.unpack("<e", blk[80:82])[0]), f32(struct.unpack("<e", blk[82:84])[0])
        scales, qs = list(blk[0:16]), list(blk[16:80])
        out, q, is_ = [], 0, 0
        for _ in range(2):
            shift = 0
            for _ in range(4):
                for part in (0, 16):
                    sc = scales[is_]
                    is_ += 1
                    dl, ml = f32(d * (sc & 0xF)), f32(dmin * (sc >> 4))
                    out += [f32(f32(dl * ((qs[q + part + l] >> shift) & 3)) - ml) for l in range(16)]
                shift += 2
            q += 32
        return out
    if kind == "Q3_K":
        # dequantize_row_q3_K: the 12 scale bytes unpacked through four 32-bit words with
        # kmask1/kmask2, as ggml does; m walks the hmask bits
        hm, qs, d = list(blk[0:32]), list(blk[32:96]), f32(struct.unpack("<e", blk[108:110])[0])
        aux = list(struct.unpack("<3I", blk[96:108])) + [0]
        kmask1, kmask2 = 0x03030303, 0x0F0F0F0F
        tmp = aux[2]
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4)
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4)
        scales = list(struct.unpack("<16b", struct.pack("<4I", *aux)))
        out, q, is_, m = [], 0, 0, 1
        for _ in range(2):
            shift = 0
            for _ in range(4):
                for part in (0, 16):
                    dl = f32(d * (scales[is_] - 32))
                    is_ += 1
                    out += [f32(dl * (((qs[q + part + l] >> shift) & 3) - (0 if hm[part + l] & m else 4))) for l in range(16)]
                shift += 2
                m <<= 1
            q += 32
        return out
    if kind == "Q6_K":
        ql, qh = list(blk[0:128]), list(blk[128:192])
        sc = list(struct.unpack("<16b", blk[192:208]))
        d = f32(struct.unpack("<e", blk[208:210])[0])
        out = [0.0] * 256
        base, qlo, qho, sco = 0, 0, 0, 0
        for _ in range(2):
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[qlo + l] & 0xF) | (((qh[qho + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) - 32
                out[base + l] = f32(f32(d * sc[sco + is_]) * q1)
                out[base + l + 32] = f32(f32(d * sc[sco + is_ + 2]) * q2)
                out[base + l + 64] = f32(f32(d * sc[sco + is_ + 4]) * q3)
                out[base + l + 96] = f32(f32(d * sc[sco + is_ + 6]) * q4)
            base += 128
            qlo += 64
            qho += 32
            sco += 8
        return out
    y = []
    d = f32(struct.unpack("<e", blk[0:2])[0])
    dmin = f32(struct.unpack("<e", blk[2:4])[0])
    q = list(blk[4:16])
    def scale_min(j):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4)
    if kind == "Q5_K":
        qh, ql = list(blk[16:48]), list(blk[48:176])
    else:
        qh, ql = None, list(blk[16:144])
    is_, at, u1, u2 = 0, 0, 1, 2
    for _ in range(4):
        sc, m = scale_min(is_)
        d1, m1 = f32(d * sc), f32(dmin * m)
        sc, m = scale_min(is_ + 1)
        d2, m2 = f32(d * sc), f32(dmin * m)
        for l in range(32):
            v = (ql[at + l] & 0xF) + (16 if qh is not None and qh[l] & u1 else 0)
            y.append(f32(f32(d1 * v) - m1))
        for l in range(32):
            v = (ql[at + l] >> 4) + (16 if qh is not None and qh[l] & u2 else 0)
            y.append(f32(f32(d2 * v) - m2))
        at += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return y


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def meta_value(rng, depth=0):
    """(type, bytes, the value Nunn should give)"""
    t = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12] + ([9] if depth < 2 else []))
    if t == 9:
        et = rng.choice([4, 6, 8, 7] + ([9] if depth < 1 else []))
        n = rng.randint(0, 4)
        items = [meta_value_of(rng, et, depth + 1) for _ in range(n)]
        return 9, struct.pack("<IQ", et, n) + b"".join(b for _, b, _ in items), [v for _, _, v in items]
    return meta_value_of(rng, t, depth)


def meta_value_of(rng, t, depth):
    if t == 9:
        return meta_value_list(rng, depth)
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 10: "Q", 11: "q"}
    if t in fmt:
        bits = struct.calcsize("<" + fmt[t]) * 8
        lo, hi = (0, 2 ** bits - 1) if fmt[t].isupper() else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
        v = rng.choice([lo, hi, 0, 1, rng.randint(lo, hi)])
        want = v - 2 ** 64 if t == 10 and v >= 2 ** 63 else v
        return t, struct.pack("<" + fmt[t], v), want
    if t == 6:
        v = struct.unpack("<f", struct.pack("<f", rng.uniform(-1e3, 1e3)))[0]
        return t, struct.pack("<f", v), v
    if t == 12:
        v = rng.uniform(-1e9, 1e9)
        return t, struct.pack("<d", v), v
    if t == 7:
        v = rng.random() < 0.5
        return t, struct.pack("<B", int(v)), v
    s = rng.choice(["", "llama", "தமிழ்", "a b\nc", "<|im_start|>", "x" * 40])
    return 8, gstr(s), s


def meta_value_list(rng, depth):
    et = rng.choice([4, 8])
    n = rng.randint(0, 3)
    items = [meta_value_of(rng, et, depth + 1) for _ in range(n)]
    return 9, struct.pack("<IQ", et, n) + b"".join(b for _, b, _ in items), [v for _, _, v in items]


def tensor_bytes(rng, kind, ne):
    """(raw bytes, reference values as a flat list of Python numbers, Nunn dtype)"""
    count = 1
    for d in ne:
        count *= d
    if kind in KSIZE:
        raw, vals = b"", []
        for _ in range(count // 256):
            body = bytes(rng.randint(0, 255) for _ in range(KSIZE[kind]))
            scale = struct.pack("<e", float(np.float16(rng.uniform(-0.05, 0.05))))
            if kind == "Q6_K":
                blk = body[:208] + scale
            elif kind == "Q2_K":
                blk = body[:80] + scale + struct.pack("<e", float(np.float16(rng.uniform(-0.05, 0.05))))
            elif kind == "Q3_K":
                blk = body[:108] + scale
            else:
                blk = scale + struct.pack("<e", float(np.float16(rng.uniform(-0.05, 0.05)))) + body[4:]
            raw += blk
            vals += ref_k_quant(kind, blk)
        return raw, vals, "f32"
    if kind in TERNARY:
        raw, vals = b"", []
        per = TERNARY[kind]
        for _ in range(count // per):
            d = np.float16(rng.uniform(-0.1, 0.1))
            codes = [rng.randint(0, 3 if kind != "PTQ1_0" else 2) for _ in range(per)]
            raw += pack_ternary(kind, codes, d)
            vals += [float(np.float32(c - 1) * np.float32(d)) for c in codes]
        return raw, vals, "f32"
    if kind in ("Q8_0", "Q4_0"):
        raw, vals = b"", []
        for _ in range(count // 32):
            d = np.float16(rng.uniform(-0.1, 0.1))
            draw = struct.pack("<e", float(d))
            df = float(np.float32(d))
            if kind == "Q8_0":
                qs = [rng.randint(-128, 127) for _ in range(32)]
                raw += draw + struct.pack("<32b", *qs)
                vals += [float(np.float32(df) * np.float32(q)) for q in qs]
            else:
                qs = [rng.randint(0, 15) for _ in range(32)]
                packed = bytes(qs[i] | (qs[i + 16] << 4) for i in range(16))
                raw += draw + packed
                vals += [float(np.float32(df) * np.float32(q - 8)) for q in qs]
        return raw, vals, "f32"
    if kind in ("IQ4_NL", "IQ4_XS"):
        # dequantize_row_iq4_nl / iq4_xs, value by value: y[j] from qs[j]'s low nibble,
        # y[j + 16] from its high one, each a level of kvalues_iq4nl times d (times the
        # sub-block's 6-bit scale less 32 for IQ4_XS)
        levels = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        raw, vals = b"", []
        per = 32 if kind == "IQ4_NL" else 256
        for _ in range(count // per):
            d = np.float16(rng.uniform(-0.01, 0.01))
            qs = [rng.randint(0, 15) for _ in range(per)]
            if kind == "IQ4_NL":
                raw += struct.pack("<e", float(d)) + bytes(qs[i] | (qs[i + 16] << 4) for i in range(16))
                vals += [f32(float(np.float32(d)) * levels[q]) for q in qs]
                continue
            ls = [rng.randint(0, 63) for _ in range(8)]
            h = sum((x >> 4) << (2 * i) for i, x in enumerate(ls))
            lo = bytes((ls[2 * i] & 15) | ((ls[2 * i + 1] & 15) << 4) for i in range(4))
            body = b"".join(bytes(qs[32 * ib + j] | (qs[32 * ib + j + 16] << 4) for j in range(16)) for ib in range(8))
            raw += struct.pack("<eH", float(d), h) + lo + body
            for ib in range(8):
                dl = f32(float(np.float32(d)) * (ls[ib] - 32))
                vals += [f32(dl * levels[q]) for q in qs[32 * ib:32 * ib + 32]]
        return raw, vals, "f32"
    if kind in ("Q4_1", "Q5_0", "Q5_1"):
        # ggml's dequantize_row_q4_1 / q5_0 / q5_1, value by value: y[j] from the low
        # nibble of qs[j], y[j + 16] from its high one; Q5's fifth bit of y[i] is bit i of qh
        raw, vals = b"", []
        five = kind != "Q4_1"
        for _ in range(count // 32):
            d = np.float16(rng.uniform(-0.1, 0.1))
            m = np.float16(rng.uniform(-0.2, 0.2))
            qs = [rng.randint(0, 31 if five else 15) for _ in range(32)]
            qh = sum(((q >> 4) & 1) << i for i, q in enumerate(qs))
            packed = bytes((qs[i] & 15) | ((qs[i + 16] & 15) << 4) for i in range(16))
            raw += struct.pack("<e", float(d)) + (b"" if kind == "Q5_0" else struct.pack("<e", float(m)))
            raw += (struct.pack("<I", qh) if five else b"") + packed
            for q in qs:
                if kind == "Q5_0":
                    vals.append(float(np.float32(q - 16) * np.float32(d)))
                else:
                    vals.append(float(np.float32(np.float32(q) * np.float32(d)) + np.float32(m)))
        return raw, vals, "f32"
    if kind == "BF16":
        hs = [rng.randint(0, 0xFFFF) & 0xFF7F if rng.random() < 0.9 else 0 for _ in range(count)]
        hs = [h if ((h >> 7) & 0xFF) != 0xFF else 0 for h in hs]   # no NaN or infinity
        return struct.pack(f"<{count}H", *hs), [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in hs], "f32"
    if kind == "F16":
        vs = [float(np.float16(rng.uniform(-100, 100))) for _ in range(count)]
        return struct.pack(f"<{count}e", *vs), vs, "f16"
    if kind == "F32":
        vs = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1e4, 1e4)))[0] for _ in range(count)]
        return struct.pack(f"<{count}f", *vs), vs, "f32"
    if kind == "F64":
        vs = [rng.uniform(-1e6, 1e6) for _ in range(count)]
        return struct.pack(f"<{count}d", *vs), vs, "f64"
    fmt, bits, dt = {"I8": ("b", 8, "i8"), "I16": ("h", 16, "i32"), "I32": ("i", 32, "i32"), "I64": ("q", 64, "i64")}[kind]
    vs = [rng.randint(-2 ** (bits - 1), 2 ** (bits - 1) - 1) for _ in range(count)]
    return struct.pack(f"<{count}{fmt}", *vs), vs, dt


def make(rng, path):
    """Writes a random GGUF file; gives (metadata, [(name, shape, dtype, values)])."""
    version = rng.choice([2, 3, 3])
    align = rng.choice([None, 32, 64])
    meta = {}
    kv = b""
    kv_count = [0]
    keys = ["general.architecture", "llama.block_count", "tokenizer.ggml.tokens", "x.y", "தமிழ்.key", "list"]
    for _ in range(rng.randint(0, 5)):
        k = rng.choice(keys) + str(rng.randint(0, 3))
        t, b, v = meta_value(rng)
        kv += gstr(k) + struct.pack("<I", t) + b
        kv_count[0] += 1
        meta[k] = v
    if align is not None:
        kv += gstr("general.alignment") + struct.pack("<II", 4, align)
        kv_count[0] += 1
        meta["general.alignment"] = align
    tensors, infos, blobs, at = [], b"", [], 0
    a = align or 32
    for i in range(rng.randint(1, 4)):
        kind = rng.choice(list(TYPES))
        if kind in KSIZE:
            ne = [256] + ([rng.randint(1, 2)] if rng.random() < 0.5 else [])
        elif kind == "Q2_0_g128":   # large enough that the 64-value layout cannot fit its room
            ne = [128 * rng.randint(1, 2), 32]
        elif kind in TERNARY:
            ne = [TERNARY[kind] * rng.randint(1, 2)] + ([rng.randint(1, 3)] if rng.random() < 0.6 else [])
        elif kind == "IQ4_XS":
            ne = [256] + ([rng.randint(1, 2)] if rng.random() < 0.5 else [])
        elif kind in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL"):
            ne = [32 * rng.randint(1, 3)] + ([rng.randint(1, 3)] if rng.random() < 0.7 else [])
        else:
            ne = [rng.randint(1, 6) for _ in range(rng.randint(1, 3))]
        raw, vals, dt = tensor_bytes(rng, kind, ne)
        name = f"blk.{i}.{kind.lower()}"
        infos += gstr(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<IQ", TYPES[kind], at)
        blobs.append(raw + b"\0" * (-len(raw) % a))
        at += len(blobs[-1])
        tensors.append((name, list(reversed(ne)), dt, vals))
    n_kv = kv_count[0]
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), n_kv) + kv + infos
    head += b"\0" * (-len(head) % a)
    path.write_bytes(head + b"".join(blobs))
    return meta, tensors


def broken(rng, good, path):
    """A broken copy of a good file, and the message it must give."""
    data = good.read_bytes()
    k = rng.randint(0, 3)
    if k == 0:
        path.write_bytes(b"GGUX" + data[4:])
        return "this is not a GGUF file"
    if k == 1:
        path.write_bytes(data[:4] + struct.pack("<I", 1) + data[8:])
        return "GGUF version 1 is not read"
    if k == 2:
        path.write_bytes(data[:rng.randint(5, 20)])
        return "this is not a GGUF file"
    path.write_bytes(data[:len(data) - 40] if len(data) > 200 else data[:30])
    return None   # cut short somewhere: some mistake, the same everywhere


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return struct.pack("<d", float(a)) == struct.pack("<d", float(b))
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 40
    rng = random.Random(seed)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        prog = []
        made = []
        for k in range(count):
            p = tmp / f"m{k}.gguf"
            meta, tensors = make(rng, p)
            made.append((p, meta, tensors))
            # the interpreter's reader against the reference, value by value
            got = weights.read_gguf(str(p), p.name)
            if list(got["metadata"]) != list(meta) or not all(same(got["metadata"][x], meta[x]) for x in meta):
                bad += 1
                print(f"DIFF m{k}.gguf metadata: {got['metadata']!r} != {meta!r}")
            for name, shape, dt, vals in tensors:
                t = got["tensors"].get(name)
                arr = np.asarray(t.a if hasattr(t, "a") else t)
                flat = [x.item() for x in arr.reshape(-1)]
                if list(arr.shape) != shape or str(arr.dtype).replace("float", "f").replace("int", "i") != dt \
                        or not all(same(x, y) for x, y in zip(flat, vals)):
                    bad += 1
                    print(f"DIFF m{k}.gguf tensor {name}: shape {list(arr.shape)} {arr.dtype}, want {shape} {dt}")
            prog += [f'let g{k} = read("m{k}.gguf")',
                     f'print(g{k}["metadata"])',
                     f'for name in keys(g{k}["tensors"]) {{ print(name, values(g{k}["tensors"][name])) }}']
            if k % 3 == 0:   # read(path, sha512: h): the same tensors, in the same order
                prog += [f'print("checked", {k}, read("m{k}.gguf", sha512: file_sha512("m{k}.gguf")) == g{k}, '
                         f'keys(read("m{k}.gguf", sha512: file_sha512("m{k}.gguf"))["tensors"]) == keys(g{k}["tensors"]))']
            if k % 4 == 0:
                bits = rng.choice([8, 4, 2, 2])
                prog += [f'let q{k} = read("m{k}.gguf", quantize: {bits})["tensors"]',
                         f'for name in keys(q{k}) {{ print(name, values(q{k}[name])) }}']
                if bits == 2:   # ternary matrices kept in 2 bits: the very values of a plain read
                    prog += [f'for name in keys(q{k}) {{ print("same", name, dequantize(q{k}[name]) == g{k}["tensors"][name]) }}']
        for k in range(max(4, count // 5)):
            p = tmp / f"b{k}.gguf"
            broken(rng, made[k % len(made)][0], p)
            prog_b = [f'print(read("b{k}.gguf"))']
            (tmp / f"b{k}.nn").write_text("\n".join(prog_b) + "\n", encoding="utf-8")
            # with its own hash a broken file gives the same mistake; with another, the hash one
            (tmp / f"c{k}.nn").write_text(f'print(read("b{k}.gguf", sha512: file_sha512("b{k}.gguf")))\n', encoding="utf-8")
            (tmp / f"d{k}.nn").write_text(f'print(read("b{k}.gguf", sha512: file_sha512("m0.gguf")))\n', encoding="utf-8")
        # every value exactly: decimals as their 64 bits, whole numbers as they are
        prog = ['fn values(t) -> text {',
                '    var out = [text(t.shape), t.dtype]',
                '    var flat = reshape(dequantize(t), [t.size])',
                '    for x in flat {',
                '        if type(x) == "int" { push(out, text(x)) } else { push(out, text(bits(x))) }',
                '    }',
                '    return join(out, " ")',
                '}'] + prog
        (tmp / "check.nn").write_text("\n".join(prog) + "\n", encoding="utf-8")
        progs = ["check.nn"] + [f"{x}{k}.nn" for k in range(max(4, count // 5)) for x in "bcd"]
        open_b = {}
        for name in progs:
            p = tmp / name
            runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(p)],
                    "nunnc run": [str(NUNNC), "run", str(p)]}
            if "--native" in sys.argv:
                exe = tmp / (name + ".bin")
                b = subprocess.run([str(NUNNC), "build", str(p), "-o", str(exe)], capture_output=True, text=True)
                if b.returncode == 0:
                    runs["native"] = [str(exe)]
            outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=600) for k, c in runs.items()}
            outs = {k: r.stdout + r.stderr for k, r in outs.items()}
            for k, o in outs.items():
                if o != outs["interpreter"]:
                    bad += 1
                    a, b = o.splitlines(), outs["interpreter"].splitlines()
                    i = next((i for i, (x, y) in enumerate(zip(a + [""], b + [""])) if x != y), 0)
                    print(f"DIFFER {name}: {k} prints something else than the interpreter, from line {i + 1}:\n"
                          f"  {k}: {a[i:i + 1]}\n  interpreter: {b[i:i + 1]}")
            if name == "check.nn":
                same_count = sum(line.startswith("same ") for line in outs["interpreter"].splitlines())
            if name == "check.nn" and any(line.startswith("same ") and line.endswith(" false")
                                          for line in outs["interpreter"].splitlines()):
                bad += 1
                print("read(..., quantize: 2) changed a value:\n" + "\n".join(
                    line for line in outs["interpreter"].splitlines() if line.endswith(" false")))
            if name == "check.nn" and any(line.startswith("checked ") and "false" in line
                                          for line in outs["interpreter"].splitlines()):
                bad += 1
                print("read(..., sha512: h) gave other tensors than a plain read")
            first_line = lambda o: o.splitlines()[0] if o else ""
            if name[0] == "c" and first_line(outs["interpreter"]) != first_line(open_b.get(name[1:], outs["interpreter"])):
                bad += 1
                print(f"{name}: a broken file read with its own hash gives another mistake")
            if name[0] == "b":
                open_b[name[1:]] = outs["interpreter"]
            if name[0] == "d" and "not the one that was checked" not in outs["interpreter"]:
                bad += 1
                print(f"{name}: a file read with another file's hash was not refused")
            if name == "check.nn" and "Error" in outs["interpreter"]:
                bad += 1
                print("the Nunn program failed:\n" + outs["interpreter"][-2000:])
    print(f"{count} GGUF files and {max(4, count // 5)} broken ones ({same_count} tensors read with quantize: 2 "
          f"equal to a plain read): {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
