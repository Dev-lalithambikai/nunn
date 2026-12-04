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
        header = json.loads(data[8:8 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise WeightsError(*BAD)
    if not isinstance(header, dict):
        raise WeightsError(*BAD)
    body = data[8 + n:]
    out = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict) or not {"dtype", "shape", "data_offsets"} <= set(info):
            raise WeightsError(f"tensor '{key}' in {name} has no dtype, shape or data_offsets", BAD[1])
        dt, shape, offs = info["dtype"], info["shape"], info["data_offsets"]
        if dt not in LOAD and dt != "BF16":
            raise WeightsError(f"tensor '{key}' in {name} has number type {dt}, which Nunn cannot load",
                               "Nunn loads F64, F32, F16, BF16, I64, I32, I16, I8, U16 and U8")
        width = 2 if dt == "BF16" else np.dtype(LOAD[dt][0]).itemsize
        count = 1
        for d in shape:
            count *= d
        start, end = offs
        if not 0 <= start <= end <= len(body) or end - start != count * width:
            raise WeightsError(f"tensor '{key}' in {name} does not fit its shape {shape}",
                               "its data_offsets must hold exactly as many values as its shape")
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
# multiplication each; the K-quants Q4_K, Q5_K and Q6_K (blocks of 256 values with 6- or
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
              8: (34, 32), 2: (18, 32), 12: (144, 256), 13: (176, 256), 14: (210, 256),
              42: (18, 64), 142: (34, 128), 143: (28, 128)}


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
    """The f32 values of Q4_K (12), Q5_K (13) or Q6_K (14) blocks of 256 values, as
    ggml's dequantize_row_q4_K/q5_K/q6_K give them: every product and difference in f32."""
    f32 = np.float32
    out = np.empty(len(raw) // GGML_SIZES[t][0] * 256, dtype="float32")
    y = 0
    for blk in range(len(raw) // GGML_SIZES[t][0]):
        b = raw[blk * GGML_SIZES[t][0]:(blk + 1) * GGML_SIZES[t][0]]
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

    def value(self, t):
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
            et, n = self.num("I"), self.num("Q")
            return [self.value(et) for _ in range(n)]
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
    for tname, ne, t, off in infos:
        if t == 42 and _q2_0_is_g128(ne, room[off]):
            t = 142   # an early Bonsai file: type 42 written in PrismML's 128-value layout
        if t not in GGML_SIZES:
            raise WeightsError(f"tensor '{tname}' in {name} has GGUF type {GGML_NAMES.get(t, str(t))}, which Nunn cannot load yet",
                               "Nunn loads F32, F16, BF16, F64, I8, I16, I32, I64, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q2_0, PQ2_0 and PTQ1_0 tensors")
        count = 1
        for d in ne:
            count *= d
        size, per = GGML_SIZES[t]
        if count % per != 0 or (ne and ne[0] % per != 0):
            raise WeightsError(f"tensor '{tname}' in {name} does not fit its shape {list(reversed(ne))}",
                               "its first GGUF size must be a whole number of blocks")
        nbytes = count // per * size
        a = start + off
        if a + nbytes > len(data):
            raise WeightsError(f"tensor '{tname}' in {name} does not fit its shape {list(reversed(ne))}",
                               "the file ends before the tensor's values do")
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
        elif t in (12, 13, 14):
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
