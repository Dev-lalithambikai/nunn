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
    quantized per row as it is read: quantize(t, bits, per_row: true)."""
    with open(path, "rb") as f:
        data = f.read()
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
        if quantize and arr.ndim >= 2 and arr.dtype.kind == "f":
            out[key] = T.quantize(Tensor(arr), quantize, per_row=True)
        else:
            out[key] = Tensor(arr) if arr.ndim else arr.item()
    return out

def write(path, value):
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
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(chunks))
