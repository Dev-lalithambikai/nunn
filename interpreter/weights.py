"""
Model weights for Nunn: the safetensors format, read and written by Nunn's own
code (struct and json from the standard library, numpy for the arrays).

read("model.safetensors") gives a map from each tensor's name to the tensor, in
the order the file lists them. write("model.safetensors", map) saves a map of
tensors. The file is a little-endian u64 header length, a JSON header naming
each tensor's dtype, shape and byte range, then the raw values.

Number types: F64, F32, F16, I64, I32 and I8 load as themselves; BF16 loads as
f32 (exactly), I16, U8 and U16 as i32. Nunn writes F64, F32, F16, I64, I32, I8.
The header Nunn writes has no spaces and is padded with spaces to a multiple of
8 bytes, so every implementation writes the same bytes.
"""
import json, struct

import numpy as np

from tensors import Tensor
import tensors as T

class WeightsError(Exception):
    def __init__(self, msg, hint=None):
        self.msg, self.hint = msg, hint
        super().__init__(msg)

LOAD = {"F64": ("<f8", "float64"), "F32": ("<f4", "float32"), "F16": ("<f2", "float16"),
        "I64": ("<i8", "int64"), "I32": ("<i4", "int32"), "I8": ("i1", "int8"),
        "I16": ("<i2", "int32"), "U8": ("u1", "int32"), "U16": ("<u2", "int32")}
SAVE = {"float64": ("F64", "<f8"), "float32": ("F32", "<f4"), "float16": ("F16", "<f2"),
        "int64": ("I64", "<i8"), "int32": ("I32", "<i4"), "int8": ("I8", "i1")}

BAD = ("this is not a safetensors file", "a .safetensors file starts with its header's length and a JSON header")

def shape_count(dims, size):
    """The number of values of a shape read from a file, or None when it cannot be one: at
    most 64 sizes (numpy's limit), a product that fits in 64 bits and, for a tensor without
    values, no other sizes beyond the file's own length or 2^20 (rows without columns would
    otherwise cost memory that no byte of the file pays for). `size`: the file's bytes."""
    if len(dims) > 64:
        return None
    full, count = 1, 1
    for d in dims:
        full, count = full * max(d, 1), count * d
        if full >= 1 << 64:
            return None
    return count if count or full <= max(size, 1 << 20) else None

def shared_bytes(name):
    """Tensors that claim more bytes together than the file has share some, which no program
    that writes such files does; a small file could ask for any amount of memory that way."""
    return WeightsError(f"tensors in {name} share the same bytes", "each tensor of a whole file has bytes of its own")

def read(path, name, quantize=None):
    """With quantize (8 or 4), every decimal tensor with two or more dimensions is
    quantized per row as it is read: quantize(t, bits, per_row: true). With 2, a GGUF
    file's ternary matrices (Q2_0, PQ2_0, PTQ1_0) stay in their 2 bits with one scale a
    block, and every other tensor is read as it is."""
    with open(path, "rb") as f:
        data = f.read()
    return read_bytes(data, name, quantize)

def read_bytes(data, name, quantize=None):
    if len(data) < 8:
        raise WeightsError(*BAD)
    n = struct.unpack("<Q", data[:8])[0]
    if n > len(data) - 8:
        raise WeightsError(*BAD)
    try:
        header = data[8:8 + n].decode("utf-8")
        header = None if T.nested(header) else json.loads(header)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise WeightsError(*BAD)
    if not isinstance(header, dict):
        raise WeightsError(*BAD)
    body = data[8 + n:]
    out, claimed = {}, 0
    # every entry is checked before any is read
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict) or not {"dtype", "shape", "data_offsets"} <= set(info):
            raise WeightsError(f"tensor '{key}' in {name} has no dtype, shape or data_offsets", BAD[1])
        dt, shape, offs = info["dtype"], info["shape"], info["data_offsets"]
        if not isinstance(dt, str) or not isinstance(shape, list) or not isinstance(offs, list):
            raise WeightsError(*BAD)
        if dt not in LOAD and dt != "BF16":
            raise WeightsError(f"tensor '{key}' in {name} has number type {dt}, which Nunn cannot load",
                               "Nunn loads F64, F32, F16, BF16, I64, I32, I16, I8, U16 and U8")
        width = 2 if dt == "BF16" else np.dtype(LOAD[dt][0]).itemsize
        if any(type(d) is not int or not 0 <= d < 1 << 63 for d in shape) or len(offs) != 2 or any(type(o) is not int for o in offs):
            raise WeightsError(*BAD)
        count = shape_count(shape, len(data))
        start, end = offs
        if not 0 <= start <= end <= len(body) or count is None or end - start != count * width:
            raise WeightsError(f"tensor '{key}' in {name} does not fit its shape {shape}",
                               "its data_offsets must hold exactly as many values as its shape")
        claimed += end - start
    if claimed > len(body):
        raise shared_bytes(name)
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dt, shape, (start, end) = info["dtype"], info["shape"], info["data_offsets"]
        if dt == "BF16":
            raw = np.frombuffer(body[start:end], dtype="<u2").astype("uint32") << 16
            arr = raw.view("<f4").astype("float32")
        else:
            arr = np.frombuffer(body[start:end], dtype=LOAD[dt][0]).astype(LOAD[dt][1])
        arr = arr.reshape(shape).copy()
        if quantize in (8, 4) and arr.ndim >= 2 and arr.dtype.kind == "f":
            out[key] = T.quantize(Tensor(arr), quantize, per_row=True)
        else:
            out[key] = Tensor(arr) if arr.ndim else arr.item()
    return out

def to_bytes(value):
    if not isinstance(value, dict) or not all(isinstance(v, Tensor) for v in value.values()):
        raise WeightsError("a .safetensors file holds a map of tensors",
                           'e.g. write("model.safetensors", {"w": w, "b": b})')
    if not all(isinstance(k, str) for k in value):
        raise WeightsError("the names in a .safetensors file must be text")
    header, chunks, at = {}, [], 0
    for k, t in value.items():
        if t.scale is not None:
            raise WeightsError(f"tensor '{k}' is quantized", "dequantize() it first")
        dt, fmt = SAVE[str(t.a.dtype)]
        raw = np.ascontiguousarray(t.a).astype(fmt).tobytes()
        header[k] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [at, at + len(raw)]}
        chunks.append(raw)
        at += len(raw)
    h = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h + b"".join(chunks)

# ================================================================ GGUF (llama.cpp's format)
# read("model.gguf") gives {"metadata": {...}, "tensors": {...}}: the file's metadata (the
# model's settings and tokenizer: numbers, text, true/false and lists of them) and its
# tensors by name, in the file's order. A tensor's shape is its GGUF sizes in reverse
# (GGUF lists the fastest-changing size first), as numpy and llama.cpp's Python tools
# give it. F32, F64 and the whole-number types load as themselves (I16 as i32), F16 as
# f16, BF16 as f32; the block formats Q8_0 and Q4_0 are expanded to f32: each block of
# 32 values is its f16 scale times its 8-bit (or 4-bit, less 8) whole numbers, one f32
# multiplication each; Q5_0 the same with a fifth bit from the block's 32-bit word (less
# 16), Q4_1 and Q5_1 without the offset but plus the block's f16 minimum (one f32
# multiplication and one addition); the K-quants Q4_K, Q5_K and Q6_K (blocks of 256 values with 6- or
# 8-bit sub-block scales) as ggml's own dequantization gives them. With quantize (8 or 4) every decimal tensor of two or more
# dimensions is quantized per row as for .safetensors.

GGUF_BAD = ("this is not a GGUF file", "a .gguf file starts with GGUF, its version, and its tensor and metadata counts")
GGML_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
              17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
              24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
              42: "Q2_0", 142: "PQ2_0", 143: "PTQ1_0"}
# type -> (bytes per block, values per block)
GGML_SIZES = {0: (4, 1), 1: (2, 1), 30: (2, 1), 28: (8, 1), 24: (1, 1), 25: (2, 1), 26: (4, 1), 27: (8, 1),
              8: (34, 32), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32), 20: (18, 32), 23: (136, 256), 10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256),
              42: (18, 64), 142: (34, 128), 143: (28, 128)}


def _q4_1_q5(t, raw):
    """Q4_1 (3), Q5_0 (6) and Q5_1 (7) blocks of 32 values as ggml dequantizes them: the
    low 4 bits of value j and j + 16 share byte j; Q5's fifth bits are bit j of a 32-bit
    word; Q5_0 is d * (q - 16), Q4_1 and Q5_1 are d * q + m."""
    lay = [("d", "<f2")] + ([("m", "<f2")] if t != 6 else []) + ([("h", "<u4")] if t != 3 else []) + [("q", "u1", (16,))]
    b = np.frombuffer(raw, dtype=np.dtype(lay))
    q = np.concatenate([b["q"] & 0x0F, b["q"] >> 4], axis=1).astype("uint32")
    if t != 3:
        q = q | (((b["h"][:, None] >> np.arange(32, dtype="uint32")) & 1) << 4)
    q = q.astype("float32") - (16 if t == 6 else 0)
    arr = b["d"].astype("float32")[:, None] * q
    if t != 6:
        arr = arr + b["m"].astype("float32")[:, None]
    return arr.reshape(-1)


# IQ4_NL's 16 levels (ggml's kvalues_iq4nl)
IQ4_LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype="float32")


def _iq4(t, raw):
    """IQ4_NL (20: 32 values, an f16 d, 4-bit level numbers) and IQ4_XS (23: 256 values,
    an f16 d and eight 6-bit sub-block scales less 32) as ggml dequantizes them: value j
    and j + 16 of each 32 share byte j; each is (d * scale) * level, in f32."""
    f32 = np.float32
    if t == 20:
        b = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("q", "u1", (16,))]))
        q = np.concatenate([b["q"] & 0x0F, b["q"] >> 4], axis=1)
        return (b["d"].astype("float32")[:, None] * IQ4_LEVELS[q]).reshape(-1)
    b = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("h", "<u2"), ("l", "u1", (4,)), ("q", "u1", (128,))]))
    out = np.empty((len(b), 256), dtype="float32")
    for ib in range(8):
        ls = ((b["l"][:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((b["h"] >> (2 * ib)) & 3) << 4)
        dl = (b["d"].astype("float32") * (ls.astype("int32") - 32).astype("float32"))[:, None]
        qs = b["q"][:, 16 * ib:16 * ib + 16]
        out[:, 32 * ib:32 * ib + 16] = dl * IQ4_LEVELS[qs & 0x0F]
        out[:, 32 * ib + 16:32 * ib + 32] = dl * IQ4_LEVELS[qs >> 4]
    return out.reshape(-1)


def _q2_0_is_g128(ne, room):
    """Q2_0 (type 42) is 64 values to an 18-byte block; PrismML's first Bonsai files used
    the same type for 128 values in 34 bytes (their PQ2_0). The 128-value layout is
    taken when the 64-value one does not fit in the room the tensor has and it does."""
    count = 1
    for d in ne:
        count *= d
    if not ne or ne[0] % 128 or count % 128:
        return False
    return count // 64 * 18 > room >= count // 128 * 34


def _ternary_tensor(t, raw, shape):
    """Ternary blocks kept in 2 bits (read(path, quantize: 2)): the values -1..2 and one
    float32 scale a block; real() gives exactly what _ternary() gives."""
    q, d = _ternary_parts(t, raw)
    return Tensor(q.astype("int8").reshape(shape), 2, d.reshape(shape[0], -1, 1))


def _ternary_parts(t, raw):
    """Bonsai's ternary blocks (Q2_0, PQ2_0, PTQ1_0): the values -1..2 (float32, a row a
    block) and the blocks' scales; see ternary_blocks in compiler/src/weights.rs for the
    layouts."""
    size, per = GGML_SIZES[t]
    b = np.frombuffer(raw, dtype="u1").reshape(-1, size)
    if t == 143:
        d = b[:, 26:28].copy().view("<f2").astype("float32")
        pow3 = np.array([1, 3, 9, 27, 81], dtype="u1")
        def trits(x, n):   # (blocks, bytes) -> (blocks, n, bytes)
            return (((x[:, None, :] * pow3[None, :n, None]).astype("u1").astype("u2") * 3) >> 8).astype("float32") - 1
        q = np.concatenate([trits(b[:, :16], 5).reshape(-1, 80), trits(b[:, 16:24], 5).reshape(-1, 40),
                            trits(b[:, 24:26], 4).reshape(-1, 8)], axis=1)
    else:
        d = b[:, 0:2].copy().view("<f2").astype("float32")
        q = ((b[:, 2:, None] >> np.array([0, 2, 4, 6], dtype="u1")) & 3).reshape(-1, per).astype("float32") - 1
    return q, d


def _ternary(t, raw):
    """Bonsai's ternary blocks as f32."""
    q, d = _ternary_parts(t, raw)
    return (q * d).reshape(-1)

def _scale_min_k4(j, q):
    """The 6-bit scale and min of sub-block j (0..7) from a K-quant block's 12 bytes."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

def _k_quants(t, raw):
    """The f32 values of Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13) or Q6_K (14) blocks of
    256 values, as ggml's dequantize_row_q2_K/q3_K/q4_K/q5_K/q6_K give them: every product
    and difference in f32."""
    f32 = np.float32
    out = np.empty(len(raw) // GGML_SIZES[t][0] * 256, dtype="float32")
    y = 0
    for blk in range(len(raw) // GGML_SIZES[t][0]):
        b = raw[blk * GGML_SIZES[t][0]:(blk + 1) * GGML_SIZES[t][0]]
        if t == 10:
            # scales[16] (low 4 bits: scale, high: min), qs[64] (2-bit values), d, dmin
            d = f32(np.frombuffer(b[80:82], dtype="<f2")[0])
            dmin = f32(np.frombuffer(b[82:84], dtype="<f2")[0])
            for n in range(2):
                q = b[16 + 32 * n:48 + 32 * n]
                for j in range(4):
                    for half in range(2):
                        sc = b[8 * n + 2 * j + half]
                        dl, ml = d * f32(sc & 0xF), dmin * f32(sc >> 4)
                        for l in range(16):
                            out[y + 128 * n + 32 * j + 16 * half + l] = dl * f32((q[l + 16 * half] >> (2 * j)) & 3) - ml
            y += 256
            continue
        if t == 11:
            # hmask[32] (the third bit, set: no 4 taken away), qs[64] (low 2 bits),
            # scales[12] (16 six-bit scales less 32, packed as ggml packs them), d
            hm, q, raw_sc = b[0:32], b[32:96], b[96:108]
            d = f32(np.frombuffer(b[108:110], dtype="<f2")[0])
            aux = list(struct.unpack("<3I", raw_sc))
            k1, k2 = 0x03030303, 0x0F0F0F0F
            tmp = aux[2]
            aux = [(aux[0] & k2) | (((tmp >> 0) & k1) << 4), (aux[1] & k2) | (((tmp >> 2) & k1) << 4),
                   ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)]
            scales = np.frombuffer(struct.pack("<4I", *aux), dtype="i1")
            for n in range(2):
                qq = q[32 * n:32 * n + 32]
                for j in range(4):
                    m = 1 << (4 * n + j)
                    for half in range(2):
                        dl = d * f32(int(scales[8 * n + 2 * j + half]) - 32)
                        for l in range(16):
                            i = l + 16 * half
                            v = ((qq[i] >> (2 * j)) & 3) - (0 if hm[i] & m else 4)
                            out[y + 128 * n + 32 * j + 16 * half + l] = dl * f32(v)
            y += 256
            continue
        if t == 14:
            ql, qh, sc = b[0:128], b[128:192], np.frombuffer(b[192:208], dtype="i1")
            d = f32(np.frombuffer(b[208:210], dtype="<f2")[0])
            for n in range(2):
                L, H, S = ql[64 * n:64 * n + 64], qh[32 * n:32 * n + 32], sc[8 * n:8 * n + 8]
                for l in range(32):
                    i = l // 16
                    qs = [((L[l] & 0xF) | (((H[l] >> 0) & 3) << 4)) - 32, ((L[l + 32] & 0xF) | (((H[l] >> 2) & 3) << 4)) - 32,
                          ((L[l] >> 4) | (((H[l] >> 4) & 3) << 4)) - 32, ((L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4)) - 32]
                    for k in range(4):
                        out[y + 128 * n + l + 32 * k] = (d * f32(S[i + 2 * k])) * f32(qs[k])
            y += 256
            continue
        d = f32(np.frombuffer(b[0:2], dtype="<f2")[0])
        dmin = f32(np.frombuffer(b[2:4], dtype="<f2")[0])
        scales = b[4:16]
        qh = b[16:48] if t == 13 else None
        qs = b[48:176] if t == 13 else b[16:144]
        for c in range(4):
            sc1, m1 = _scale_min_k4(2 * c, scales)
            sc2, m2 = _scale_min_k4(2 * c + 1, scales)
            d1, mm1, d2, mm2 = d * f32(sc1), dmin * f32(m1), d * f32(sc2), dmin * f32(m2)
            q = qs[32 * c:32 * c + 32]
            for l in range(32):
                lo, hi = q[l] & 0xF, q[l] >> 4
                if t == 13:
                    lo += 16 if qh[l] & (1 << (2 * c)) else 0
                    hi += 16 if qh[l] & (2 << (2 * c)) else 0
                out[y + 64 * c + l] = d1 * f32(lo) - mm1
                out[y + 64 * c + 32 + l] = d2 * f32(hi) - mm2
        y += 256
    return out

GGUF_DEPTH = 32   # lists inside lists in a file's settings, at most this deep (real files: 1)

class _GReader:
    def __init__(self, data):
        self.d, self.i = data, 0

    def take(self, n):
        if self.i + n > len(self.d):
            raise WeightsError(*GGUF_BAD)
        b = self.d[self.i:self.i + n]
        self.i += n
        return b

    def num(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def text(self):
        n = self.num("Q")
        try:
            return self.take(n).decode("utf-8")
        except UnicodeDecodeError:
            raise WeightsError(*GGUF_BAD)

    def value(self, t, depth=0):
        fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}
        if t in fmts:
            v = self.num(fmts[t])
            if t == 10 and v >= 2 ** 63:
                v -= 2 ** 64          # as a 64-bit whole number, as in compiled code
            return float(v) if t in (6, 12) else v
        if t == 7:
            return self.num("B") != 0
        if t == 8:
            return self.text()
        if t == 9:
            if depth >= GGUF_DEPTH:
                raise WeightsError(*GGUF_BAD)
            et, n = self.num("I"), self.num("Q")
            return [self.value(et, depth + 1) for _ in range(n)]
        raise WeightsError(*GGUF_BAD)

def read_gguf(path, name, quantize=None):
    with open(path, "rb") as f:
        data = f.read()
    return read_gguf_bytes(data, name, quantize)

def read_gguf_bytes(data, name, quantize=None):
    r = _GReader(data)
    if r.take(4) != b"GGUF":
        raise WeightsError(*GGUF_BAD)
    version = r.num("I")
    if version not in (2, 3):
        raise WeightsError(f"GGUF version {version} is not read", "Nunn reads GGUF versions 2 and 3")
    n_tensors, n_kv = r.num("Q"), r.num("Q")
    meta = {}
    for _ in range(n_kv):
        key = r.text()
        meta[key] = r.value(r.num("I"))
    infos = []
    for _ in range(n_tensors):
        tname = r.text()
        nd = r.num("I")
        ne = [r.num("Q") for _ in range(nd)]
        infos.append((tname, ne, r.num("I"), r.num("Q")))
    align = meta.get("general.alignment", 32)
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0:
        align = 32
    start = r.i + (-r.i % align)
    tensors = {}
    # where each tensor's bytes must end: the next tensor's start (or the file's end)
    starts = sorted({off for _, _, _, off in infos})
    room = {o: (starts[i + 1] if i + 1 < len(starts) else len(data) - start) - o for i, o in enumerate(starts)}
    # every tensor is checked before any is read
    plan, claimed = [], 0
    for tname, ne, t, off in infos:
        if t == 42 and _q2_0_is_g128(ne, room[off]):
            t = 142   # an early Bonsai file: type 42 written in PrismML's 128-value layout
        if t not in GGML_SIZES:
            raise WeightsError(f"tensor '{tname}' in {name} has GGUF type {GGML_NAMES.get(t, str(t))}, which Nunn cannot load yet",
                               "Nunn loads F32, F16, BF16, F64, I8, I16, I32, I64, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q2_0, PQ2_0 and PTQ1_0 tensors")
        count = shape_count(ne, len(data))
        size, per = GGML_SIZES[t]
        if count is None:
            raise WeightsError(f"tensor '{tname}' in {name} does not fit its shape {list(reversed(ne))}",
                               "the file ends before the tensor's values do")
        if count % per != 0 or (ne and ne[0] % per != 0):
            raise WeightsError(f"tensor '{tname}' in {name} does not fit its shape {list(reversed(ne))}",
                               "its first GGUF size must be a whole number of blocks")
        nbytes = count // per * size
        a = start + off
        if a + nbytes > len(data):
            raise WeightsError(f"tensor '{tname}' in {name} does not fit its shape {list(reversed(ne))}",
                               "the file ends before the tensor's values do")
        claimed += nbytes
        plan.append((tname, ne, t, a, nbytes))
    if claimed > len(data):
        raise shared_bytes(name)
    for tname, ne, t, a, nbytes in plan:
        raw = data[a:a + nbytes]
        if quantize == 2 and t in (42, 142, 143) and len(ne) >= 2:
            tensors[tname] = _ternary_tensor(t, raw, list(reversed(ne)))
            continue
        if t == 8:
            blocks = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("q", "i1", (32,))]))
            arr = (blocks["d"].astype("float32")[:, None] * blocks["q"].astype("float32")).reshape(-1)
        elif t == 2:
            blocks = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("q", "u1", (16,))]))
            q = np.concatenate([blocks["q"] & 0x0F, blocks["q"] >> 4], axis=1).astype("float32") - 8
            arr = (blocks["d"].astype("float32")[:, None] * q).reshape(-1)
        elif t in (3, 6, 7):
            arr = _q4_1_q5(t, raw)
        elif t in (20, 23):
            arr = _iq4(t, raw)
        elif t in (10, 11, 12, 13, 14):
            arr = _k_quants(t, raw)
        elif t in (42, 142, 143):
            arr = _ternary(t, raw)
        elif t == 30:
            arr = (np.frombuffer(raw, dtype="<u2").astype("uint32") << 16).view("<f4").astype("float32")
        else:
            fmt = {0: ("<f4", "float32"), 1: ("<f2", "float16"), 28: ("<f8", "float64"), 24: ("i1", "int8"),
                   25: ("<i2", "int32"), 26: ("<i4", "int32"), 27: ("<i8", "int64")}[t]
            arr = np.frombuffer(raw, dtype=fmt[0]).astype(fmt[1])
        arr = arr.reshape(list(reversed(ne))).copy()
        if quantize in (8, 4) and arr.ndim >= 2 and arr.dtype.kind == "f":
            tensors[tname] = T.quantize(Tensor(arr), quantize, per_row=True)
        else:
            tensors[tname] = Tensor(arr) if arr.ndim else arr.item()
    return {"metadata": meta, "tensors": tensors}

# ---------------------------------------------------------------------------- ONNX
# read("model.onnx"): an ONNX model (a ModelProto in protobuf's encoding, onnx.proto),
# read with a reader written here from protobuf's wire format: the graph's nodes with
# their attributes, its inputs and outputs, and its initializers as tensors.

ONNX_BAD = ("this is not an ONNX file", "an .onnx file is an ONNX ModelProto in protobuf's encoding")
# data_type -> (its name, numpy layout of raw_data, Nunn dtype, field of the typed values)
ONNX_TYPES = {1: ("float", "<f4", "float32", 4), 2: ("uint8", "u1", "int32", 5), 3: ("int8", "i1", "int8", 5),
              4: ("uint16", "<u2", "int32", 5), 5: ("int16", "<i2", "int32", 5), 6: ("int32", "<i4", "int32", 5),
              7: ("int64", "<i8", "int64", 7), 9: ("bool", "u1", "int8", 5), 10: ("float16", "<f2", "float16", 5),
              11: ("double", "<f8", "float64", 10), 12: ("uint32", "<u4", "int64", 11), 13: ("uint64", "<u8", "int64", 11),
              16: ("bfloat16", "<u2", "float32", 5)}
ONNX_NAMES = {0: "", 8: "string", 14: "complex64", 15: "complex128", 17: "float8e4m3fn", 18: "float8e4m3fnuz",
              19: "float8e5m2", 20: "float8e5m2fnuz", 21: "uint4", 22: "int4", 23: "float4e2m1"}

def _pb_fields(data, a, b):
    """The fields of one message (bytes a..b): [(number, wire type, value)], a value
    being a whole number (varints, 32- and 64-bit fields as their bits) or bytes."""
    out, i = [], a
    def varint():
        nonlocal i
        v, s = 0, 0
        while True:
            if i >= b or s > 63:
                raise WeightsError(*ONNX_BAD)
            c = data[i]
            i += 1
            v |= (c & 0x7F) << s
            s += 7
            if c < 0x80:
                return v & 0xFFFFFFFFFFFFFFFF
    while i < b:
        key = varint()
        num, wt = key >> 3, key & 7
        if num == 0:
            raise WeightsError(*ONNX_BAD)
        if wt == 0:
            out.append((num, 0, varint()))
        elif wt == 1 or wt == 5:
            n = 8 if wt == 1 else 4
            if i + n > b:
                raise WeightsError(*ONNX_BAD)
            out.append((num, wt, int.from_bytes(data[i:i + n], "little")))
            i += n
        elif wt == 2:
            n = varint()
            if n > b - i:
                raise WeightsError(*ONNX_BAD)
            out.append((num, 2, (i, i + n)))
            i += n
        else:
            raise WeightsError(*ONNX_BAD)
    return out

def _pb_signed(v):
    return v - (1 << 64) if v >= 1 << 63 else v

ONNX_DEPTH = 32   # graphs inside attributes (If, Loop, Scan) nested at most this deep

class _Onnx:
    def __init__(self, data, name):
        self.d, self.name, self.depth = data, name, 0

    def text(self, span):
        return self.d[span[0]:span[1]].decode("utf-8", errors="replace")

    def fields(self, span):
        return _pb_fields(self.d, span[0], span[1])

    def nums(self, fs, num, kind):
        """A repeated number field, packed or not: kind "v" varint, "f" float, "d" double,
        "q" fixed 64-bit."""
        out = []
        size = {"f": 4, "d": 8, "q": 8}.get(kind)
        for n, wt, v in fs:
            if n != num:
                continue
            if wt == 2:
                a, b = v
                if kind == "v":
                    j = a
                    while j < b:
                        x, s = 0, 0
                        while True:
                            if j >= b or s > 63:
                                raise WeightsError(*ONNX_BAD)
                            c = self.d[j]
                            j += 1
                            x |= (c & 0x7F) << s
                            s += 7
                            if c < 0x80:
                                break
                        out.append(x & 0xFFFFFFFFFFFFFFFF)
                else:
                    if (b - a) % size:
                        raise WeightsError(*ONNX_BAD)
                    out += [int.from_bytes(self.d[j:j + size], "little") for j in range(a, b, size)]
            else:
                out.append(v)
        if kind == "f":
            return [struct.unpack("<f", struct.pack("<I", x))[0] for x in out]
        if kind == "d":
            return [struct.unpack("<d", struct.pack("<Q", x))[0] for x in out]
        return out

    def tensor(self, span):
        fs = self.fields(span)
        dims = [_pb_signed(x) for x in self.nums(fs, 1, "v")]
        dt, tname, raw, external = 0, "", None, False
        for n, wt, v in fs:
            if n == 2 and wt == 0:
                dt = _pb_signed(v)
            elif n == 8 and wt == 2:
                tname = self.text(v)
            elif n == 9 and wt == 2:
                raw = self.d[v[0]:v[1]]
            elif n == 14 and wt == 0:
                external = v == 1
        if any(x < 0 for x in dims):
            raise WeightsError(f"tensor '{tname}' in {self.name} has a negative size", "ONNX sizes are 0 or more")
        if external:
            raise WeightsError(f"tensor '{tname}' in {self.name} keeps its values in another file",
                               "Nunn reads ONNX models whose tensors are inside the .onnx file")
        if dt not in ONNX_TYPES:
            kind = ONNX_NAMES.get(dt, str(dt))
            raise WeightsError(f"tensor '{tname}' in {self.name} holds {kind or 'no type'} values, which Nunn cannot load",
                               "Nunn loads float, double, float16, bfloat16, int8-64, uint8-64 and bool tensors")
        _, layout, ndt, field = ONNX_TYPES[dt]
        count = shape_count(dims, len(self.d))
        if raw is not None:
            if count is None or len(raw) != count * np.dtype(layout).itemsize:
                raise WeightsError(f"tensor '{tname}' in {self.name} does not fit its shape {dims}",
                                   "its raw_data must hold exactly its values")
            arr = np.frombuffer(raw, dtype=layout)
        else:
            kind = {4: "f", 10: "d", 11: "v", 7: "v", 5: "v"}[field]
            vals = self.nums(fs, field, kind)
            if len(vals) != count:
                raise WeightsError(f"tensor '{tname}' in {self.name} does not fit its shape {dims}",
                                   "it must hold exactly its values")
            if field == 4:
                arr = np.array(vals, dtype="<f4")
            elif field == 10:
                arr = np.array(vals, dtype="<f8")
            elif field == 5:   # int32_data: the values, or the 16 bits of a float16/bfloat16
                arr = np.array([x & 0xFFFFFFFF for x in vals], dtype="<u4").view("<i4")
                if dt in (10, 16):
                    arr = (arr & 0xFFFF).astype("<u2")
                    if dt == 10:
                        arr = arr.view("<f2")
                else:
                    arr = arr.astype(layout)
            else:              # int64_data, uint64_data
                arr = np.array(vals, dtype="<u8").view("<i8") if field == 7 else np.array(vals, dtype="<u8")
        if dt == 16:
            arr = (arr.astype("uint32") << 16).view("<f4")
        arr = arr.astype(ndt).reshape(dims).copy()
        return tname, (Tensor(arr) if arr.ndim else arr.item())

    def value_info(self, span):
        fs = self.fields(span)
        out = {"name": "", "type": "", "shape": []}
        for n, wt, v in fs:
            if n == 1 and wt == 2:
                out["name"] = self.text(v)
            elif n == 2 and wt == 2:
                for n2, wt2, v2 in self.fields(v):
                    if n2 == 1 and wt2 == 2:     # a tensor type
                        for n3, wt3, v3 in self.fields(v2):
                            if n3 == 1 and wt3 == 0:
                                t = _pb_signed(v3)
                                out["type"] = ONNX_TYPES[t][0] if t in ONNX_TYPES else ONNX_NAMES.get(t, str(t))
                            elif n3 == 2 and wt3 == 2:
                                shape = []
                                for n4, wt4, v4 in self.fields(v3):
                                    if n4 == 1 and wt4 == 2:
                                        d = "?"
                                        for n5, wt5, v5 in self.fields(v4):
                                            if n5 == 1 and wt5 == 0:
                                                d = _pb_signed(v5)
                                            elif n5 == 2 and wt5 == 2:
                                                d = self.text(v5)
                                        shape.append(d)
                                out["shape"] = shape
        return out

    def attribute(self, span):
        fs = self.fields(span)
        name, kind = "", None
        for n, wt, v in fs:
            if n == 1 and wt == 2:
                name = self.text(v)
            elif n == 20 and wt == 0:
                kind = _pb_signed(v)
        present = {n for n, _, _ in fs}
        if kind is None or kind == 0:   # older files: the type from the field that is there
            for k, n in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11)):
                if n in present:
                    kind = k
                    break
        last = lambda num: [v for n, _, v in fs if n == num][-1] if num in present else None
        if kind == 1:
            v = last(2)
            return name, struct.unpack("<f", struct.pack("<I", v or 0))[0]
        if kind == 2:
            return name, _pb_signed(last(3) or 0)
        if kind == 3:
            v = last(4)
            return name, self.text(v) if v is not None else ""
        if kind == 4:
            return name, self.tensor(last(5))[1]
        if kind == 5:
            return name, self.graph(last(6))
        if kind == 6:
            return name, self.nums(fs, 7, "f")
        if kind == 7:
            return name, [_pb_signed(x) for x in self.nums(fs, 8, "v")]
        if kind == 8:
            return name, [self.text(v) for n, wt, v in fs if n == 9 and wt == 2]
        if kind == 9:
            return name, [self.tensor(v)[1] for n, wt, v in fs if n == 10 and wt == 2]
        if kind == 10:
            return name, [self.graph(v) for n, wt, v in fs if n == 11 and wt == 2]
        raise WeightsError(f"attribute '{name}' in {self.name} is of a kind Nunn does not read (type {kind})",
                           "Nunn reads float, int, string, tensor and graph attributes and lists of them")

    def node(self, span):
        out = {"op": "", "name": "", "domain": "", "inputs": [], "outputs": [], "attributes": {}}
        for n, wt, v in self.fields(span):
            if wt != 2:
                continue
            if n == 1:
                out["inputs"].append(self.text(v))
            elif n == 2:
                out["outputs"].append(self.text(v))
            elif n == 3:
                out["name"] = self.text(v)
            elif n == 4:
                out["op"] = self.text(v)
            elif n == 7:
                out["domain"] = self.text(v)
            elif n == 5:
                k, val = self.attribute(v)
                out["attributes"][k] = val
        return out

    def graph(self, span):
        # a hostile file could nest graphs until the reader runs out of stack: refused
        self.depth += 1
        if self.depth > ONNX_DEPTH:
            raise WeightsError(f"graphs in {self.name} are nested more than {ONNX_DEPTH} deep",
                               "ONNX models nest a few If, Loop or Scan bodies at most")
        try:
            return self._graph(span)
        finally:
            self.depth -= 1

    def _graph(self, span):
        out = {"name": "", "inputs": [], "outputs": [], "nodes": [], "tensors": {}, "types": {}}
        for n, wt, v in self.fields(span):
            if wt != 2:
                continue
            if n == 1:
                out["nodes"].append(self.node(v))
            elif n == 2:
                out["name"] = self.text(v)
            elif n == 5:
                k, t = self.tensor(v)
                out["tensors"][k] = t
                # each initializer's ONNX type ("uint8", "int8"...): a tensor of no sizes
                # is read as a plain number, which keeps no type of its own
                dt = next((_pb_signed(x) for m, w, x in self.fields(v) if m == 2 and w == 0), 0)
                out["types"][k] = ONNX_TYPES[dt][0]
            elif n == 11:
                out["inputs"].append(self.value_info(v))
            elif n == 12:
                out["outputs"].append(self.value_info(v))
        return out

def read_onnx(path, name):
    with open(path, "rb") as f:
        data = f.read()
    return read_onnx_bytes(data, name)

def read_onnx_bytes(data, name):
    r = _Onnx(data, name)
    model = {"ir_version": 0, "producer": "", "opsets": {}, "metadata": {}}
    graph = None
    for n, wt, v in r.fields((0, len(data))):
        if n == 1 and wt == 0:
            model["ir_version"] = _pb_signed(v)
        elif n == 2 and wt == 2:
            model["producer"] = r.text(v)
        elif n == 8 and wt == 2:
            dom, ver = "", 0
            for n2, wt2, v2 in r.fields(v):
                if n2 == 1 and wt2 == 2:
                    dom = r.text(v2)
                elif n2 == 2 and wt2 == 0:
                    ver = _pb_signed(v2)
            model["opsets"][dom] = ver
        elif n == 14 and wt == 2:
            k, val = "", ""
            for n2, wt2, v2 in r.fields(v):
                if n2 == 1 and wt2 == 2:
                    k = r.text(v2)
                elif n2 == 2 and wt2 == 2:
                    val = r.text(v2)
            model["metadata"][k] = val
        elif n == 7 and wt == 2:
            graph = v
    if graph is None or model["ir_version"] <= 0:
        raise WeightsError(*ONNX_BAD)
    model.update(r.graph(graph))
    return model

# ------------------------------------------------------------------ PyTorch .pth files
#
# read("model.pth") reads a PyTorch checkpoint (torch.save's zip layout: data.pkl and
# data/<key> for each storage) without running anything in it (decision 133). A pickle
# can call any Python function, so Nunn does not use Python's pickle: its own small
# machine runs only the opcodes torch.save writes and knows only these names:
# collections.OrderedDict, torch._utils._rebuild_tensor_v2 and _rebuild_parameter, and
# torch's storage types; any other name refuses the whole file. The result is a map of
# the top-level map's tensors (and numbers) by name, in the file's order. ZIP entries
# must be stored (torch.save does not compress); zip64 and big-endian files are refused.
# Limits keep a small file from costing much (decision 135): at most PTH_MAX_OPS
# opcodes, tensors of at most 64 sizes and 2^34 values, and tensor values made of at
# most 4 times the bytes the storages hold (plus 16 MiB); a tensor that is under two
# names is two tensors (changing one does not change the other).

PTH_BAD = ("this is not a PyTorch .pth file", "a .pth file is a zip archive with data.pkl and data/ inside")
PTH_TYPES = {"FloatStorage": ("<f4", "float32", 4), "DoubleStorage": ("<f8", "float64", 8),
             "HalfStorage": ("<f2", "float16", 2), "BFloat16Storage": ("bf16", "float32", 2),
             "LongStorage": ("<i8", "int64", 8), "IntStorage": ("<i4", "int32", 4), "ShortStorage": ("<i2", "int32", 2),
             "CharStorage": ("i1", "int8", 1), "ByteStorage": ("u1", "int32", 1), "BoolStorage": ("u1", "int32", 1)}
PTH_MAX_OPS = 4000000
PTH_MAX_DIMS = 64
PTH_MAX_VALUES = 2 ** 34


def _shown(t):
    """A name from a pickle as it may be shown: control characters as \\xNN."""
    return "".join(c if 32 <= ord(c) != 127 else "\\x%02x" % ord(c) for c in t)


def read_pth(path, name):
    with open(path, "rb") as f:
        data = f.read()
    return read_pth_bytes(data, name)


def _zip_entries(d):
    """{name: (start, size)} of a zip archive's stored entries."""
    u16 = lambda i: d[i] | d[i + 1] << 8
    u32 = lambda i: u16(i) | u16(i + 2) << 16
    end = -1
    i = len(d) - 22
    while i >= max(0, len(d) - 22 - 65535):
        if d[i:i + 4] == b"PK\x05\x06":
            end = i
            break
        i -= 1
    if end < 0:
        raise WeightsError(*PTH_BAD)
    count, cd_size, cd_at = u16(end + 10), u32(end + 12), u32(end + 16)
    if count == 0xFFFF or cd_at == 0xFFFFFFFF:
        raise WeightsError("this .pth file is in zip64 form, which Nunn does not read yet", PTH_BAD[1])
    if cd_at + cd_size > end:
        raise WeightsError(*PTH_BAD)
    out, at = {}, cd_at
    for _ in range(count):
        if at + 46 > end or d[at:at + 4] != b"PK\x01\x02":
            raise WeightsError(*PTH_BAD)
        method, csize, usize = u16(at + 10), u32(at + 20), u32(at + 24)
        n, e, c, local = u16(at + 28), u16(at + 30), u16(at + 32), u32(at + 42)
        if at + 46 + n > end:
            raise WeightsError(*PTH_BAD)
        entry = d[at + 46:at + 46 + n].decode("utf-8", "replace")
        if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or local == 0xFFFFFFFF:
            raise WeightsError("this .pth file is in zip64 form, which Nunn does not read yet", PTH_BAD[1])
        if method != 0 or csize != usize:
            raise WeightsError(f"entry {_shown(entry)} of this .pth file is compressed", "torch.save writes them stored")
        if local + 30 > len(d) or d[local:local + 4] != b"PK\x03\x04":
            raise WeightsError(*PTH_BAD)
        start = local + 30 + u16(local + 26) + u16(local + 28)
        if start + usize > len(d):
            raise WeightsError(*PTH_BAD)
        out[entry] = (start, usize)
        at += 46 + n + e + c
    return out


class _Glob:
    """A name data.pkl may use: "dict", "tensor", "parameter" or a storage type's name."""
    def __init__(self, what):
        self.what = what


class _Storage:
    def __init__(self, kind, key, numel):
        self.kind, self.key, self.numel = kind, key, numel


def _key_ok(k):
    return isinstance(k, str) or (isinstance(k, int) and not isinstance(k, bool))


def read_pth_bytes(data, name):
    ents = _zip_entries(data)
    pkl = [k for k in ents if k == "data.pkl" or k.endswith("/data.pkl")]
    if len(pkl) != 1:
        raise WeightsError(*PTH_BAD)
    prefix = pkl[0][:-len("data.pkl")]
    if prefix + "byteorder" in ents:
        a, n = ents[prefix + "byteorder"]
        if data[a:a + n] not in (b"little", b"little\n"):
            raise WeightsError("this .pth file stores its numbers big-endian, which Nunn does not read")
    a, n = ents[pkl[0]]
    p = data[a:a + n]
    refuse = lambda what: WeightsError(f"this .pth file would run code ({what}): refused",
                                       "Nunn reads only the tensors of a checkpoint torch.save wrote")
    # what the storages hold, in bytes: tensors made may come to at most 4 times that
    stored = sum(n2 for k2, (_, n2) in ents.items() if k2.startswith(prefix + "data/"))
    budget = 4 * stored + (1 << 24)
    made = [0]

    def spend(nbytes):
        made[0] += nbytes
        if made[0] > budget:
            raise WeightsError(f"{name} makes far more tensor values than it stores",
                               "a checkpoint's tensors are views of its storages")
    bad = lambda: WeightsError("a damaged data.pkl in this .pth file", PTH_BAD[1])
    stack, memo, marks = [], {}, []
    i = 0

    def need(k):
        if i + k > len(p):
            raise bad()

    def take(k):
        nonlocal i
        need(k)
        b = p[i:i + k]
        i += k
        return b

    def top():
        if not stack:
            raise bad()
        return stack[-1]

    def pop():
        if not stack:
            raise bad()
        return stack.pop()

    def pop_mark():
        if not marks:
            raise bad()
        at = marks.pop()
        if at > len(stack):
            raise bad()
        items = stack[at:]
        del stack[at:]
        return items

    def glob(module, nm):
        if (module, nm) == ("collections", "OrderedDict"):
            return _Glob("dict")
        if (module, nm) == ("torch._utils", "_rebuild_tensor_v2"):
            return _Glob("tensor")
        if (module, nm) == ("torch._utils", "_rebuild_parameter"):
            return _Glob("parameter")
        if module == "torch" and nm in PTH_TYPES:
            return _Glob(nm)
        raise refuse(f"{_shown(module)}.{_shown(nm)}")

    def tensor_of(args):
        if len(args) < 4 or not isinstance(args[0], _Storage):
            raise bad()
        kind, key, numel = args[0].kind, args[0].key, args[0].numel
        off, size, stride = args[1], args[2], args[3]
        if (not isinstance(off, int) or isinstance(off, bool) or not isinstance(size, tuple)
                or not isinstance(stride, tuple) or len(size) != len(stride)
                or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in size + stride)):
            raise bad()
        if len(size) > PTH_MAX_DIMS:
            raise WeightsError(f"a tensor in {name} has more than 64 sizes", PTH_BAD[1])
        count = 1
        for s in size:
            if s > PTH_MAX_VALUES:
                raise WeightsError(f"a tensor in {name} is too large", "a tensor holds at most 2^34 values")
            count = min(count * s, PTH_MAX_VALUES + 1)
        if count > PTH_MAX_VALUES:
            raise WeightsError(f"a tensor in {name} is too large", "a tensor holds at most 2^34 values")
        want, acc = [], 1
        for s in reversed(size):
            want.append(acc)
            acc = min(acc * s, 2 ** 64)
        want.reverse()
        if any(st != w for st, w, s in zip(stride, want, size) if s > 1):
            raise WeightsError(f"a tensor in {name} is not stored in order (strides {list(stride)})",
                               "save it with .contiguous() first")
        fmt, dt, width = PTH_TYPES[kind]
        entry = prefix + "data/" + key
        if entry not in ents:
            raise WeightsError(f"the storage {_shown(key)} of a tensor is missing from {name}", PTH_BAD[1])
        sa, sn = ents[entry]
        if off < 0 or off + count > numel or numel * width > sn:
            raise WeightsError(f"a tensor in {name} does not fit its storage", PTH_BAD[1])
        spend(count * width)
        raw = data[sa + off * width:sa + (off + count) * width]
        if fmt == "bf16":
            arr = (np.frombuffer(raw, dtype="<u2").astype("uint32") << 16).view("<f4").astype("float32")
        else:
            arr = np.frombuffer(raw, dtype=fmt).astype(dt)
        return Tensor(arr.reshape(size).copy())

    ops = 0
    while True:
        ops += 1
        if ops > PTH_MAX_OPS:
            raise WeightsError(f"data.pkl in {name} is too long", PTH_BAD[1])
        need(1)
        op = p[i]
        i += 1
        if op == 0x80:                      # PROTO
            take(1)
        elif op == 0x95:                    # FRAME
            take(8)
        elif op == ord("."):                # STOP
            break
        elif op == ord("("):                # MARK
            marks.append(len(stack))
        elif op == ord("}"):
            stack.append({})
        elif op == ord("]"):
            stack.append([])
        elif op == ord(")"):
            stack.append(())
        elif op == ord("N"):
            stack.append(None)
        elif op == 0x88:
            stack.append(True)
        elif op == 0x89:
            stack.append(False)
        elif op == ord("J"):
            stack.append(struct.unpack("<i", take(4))[0])
        elif op == ord("K"):
            stack.append(take(1)[0])
        elif op == ord("M"):
            stack.append(struct.unpack("<H", take(2))[0])
        elif op == 0x8a:                    # LONG1
            k = take(1)[0]
            if k > 8:
                raise bad()
            stack.append(int.from_bytes(take(k), "little", signed=True) if k else 0)
        elif op == ord("G"):
            stack.append(struct.unpack(">d", take(8))[0])
        elif op in (ord("X"), 0x8c, 0x8d):  # BINUNICODE, SHORT_BINUNICODE, BINUNICODE8
            k = {ord("X"): 4, 0x8c: 1, 0x8d: 8}[op]
            n2 = int.from_bytes(take(k), "little")
            stack.append(take(n2).decode("utf-8", "replace"))
        elif op in (ord("q"), ord("r")):    # BINPUT, LONG_BINPUT
            memo[int.from_bytes(take(1 if op == ord("q") else 4), "little")] = top()
        elif op == 0x94:                    # MEMOIZE
            memo[len(memo)] = top()
        elif op in (ord("h"), ord("j")):    # BINGET, LONG_BINGET
            k = int.from_bytes(take(1 if op == ord("h") else 4), "little")
            if k not in memo:
                raise bad()
            stack.append(memo[k])
        elif op == ord("t"):
            stack.append(tuple(pop_mark()))
        elif op in (0x85, 0x86, 0x87):      # TUPLE1-3
            k = op - 0x84
            if len(stack) < k:
                raise bad()
            items = stack[-k:]
            del stack[-k:]
            stack.append(tuple(items))
        elif op == ord("c"):                # GLOBAL
            j = p.find(b"\n", i)
            j2 = p.find(b"\n", j + 1) if j >= 0 else -1
            if j < 0 or j2 < 0:
                raise bad()
            module, nm = p[i:j].decode("utf-8", "replace"), p[j + 1:j2].decode("utf-8", "replace")
            i = j2 + 1
            stack.append(glob(module, nm))
        elif op == 0x93:                    # STACK_GLOBAL
            nm, module = pop(), pop()
            if not isinstance(nm, str) or not isinstance(module, str):
                raise bad()
            stack.append(glob(module, nm))
        elif op == ord("Q"):                # BINPERSID
            pid = pop()
            if (not isinstance(pid, tuple) or len(pid) != 5 or pid[0] != "storage" or not isinstance(pid[1], _Glob)
                    or pid[1].what not in PTH_TYPES or not isinstance(pid[2], str) or not isinstance(pid[4], int)
                    or isinstance(pid[4], bool) or pid[4] < 0):
                raise bad()
            stack.append(_Storage(pid[1].what, pid[2], pid[4]))
        elif op == ord("R"):                # REDUCE
            args, f = pop(), pop()
            if not isinstance(args, tuple) or not isinstance(f, _Glob):
                raise bad()
            if f.what == "dict" and args == ():
                stack.append({})
            elif f.what == "tensor":
                stack.append(tensor_of(args))
            elif f.what == "parameter" and args and isinstance(args[0], Tensor):
                stack.append(args[0])
            else:
                raise bad()
        elif op == ord("b"):                # BUILD: a state for a map or a tensor is left out
            pop()
            if not isinstance(top(), (dict, Tensor)):
                raise bad()
        elif op == ord("s"):                # SETITEM
            v, k = pop(), pop()
            d = top()
            if not isinstance(d, dict) or not _key_ok(k):
                raise bad()
            d[k] = v
        elif op == ord("u"):                # SETITEMS
            items = pop_mark()
            d = top()
            if not isinstance(d, dict) or len(items) % 2:
                raise bad()
            for k2 in range(0, len(items), 2):
                if not _key_ok(items[k2]):
                    raise bad()
                d[items[k2]] = items[k2 + 1]
        elif op == ord("a"):                # APPEND
            v = pop()
            if not isinstance(top(), list):
                raise bad()
            top().append(v)
        elif op == ord("e"):                # APPENDS
            items = pop_mark()
            if not isinstance(top(), list):
                raise bad()
            top().extend(items)
        else:
            raise WeightsError(f"data.pkl in {name} uses pickle opcode {op}, which Nunn does not read", PTH_BAD[1])
        if len(stack) > 1000000 or len(memo) > 1000000:
            raise bad()
    if len(stack) != 1 or not isinstance(stack[0], dict):
        raise WeightsError(f"{name} does not hold a map of tensors (a state_dict)", PTH_BAD[1])
    out, given = {}, set()
    for k, v in stack[0].items():
        if isinstance(k, str) and isinstance(v, Tensor):
            if not v.shape:
                out[k] = v.a.item()
            elif id(v) in given:
                # one tensor under two names is two tensors (changing one leaves the
                # other), and the copy is tensor values made, as nunnc counts it
                spend(v.a.nbytes)
                out[k] = Tensor(v.a.copy())
            else:
                given.add(id(v))
                out[k] = v
        elif isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    return out
