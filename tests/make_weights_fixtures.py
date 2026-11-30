#!/usr/bin/env python3
"""Writes the .safetensors files tests/cases/weights.nn reads: every number type Nunn
loads (as other programs, e.g. PyTorch, write them) and broken files for the messages.
Run once; the files are kept in tests/cases/data/."""
import json, pathlib, struct
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "cases" / "data"

def save(name, tensors, metadata=None, raw_header=None, pad=True):
    header, body = {}, b""
    if metadata is not None:
        header["__metadata__"] = metadata
    for k, (dt, arr) in tensors.items():
        if dt == "BF16":
            raw = (np.asarray(arr, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()
        else:
            raw = np.asarray(arr).astype({"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4",
                                          "I16": "<i2", "I8": "i1", "U8": "u1", "U16": "<u2"}[dt]).tobytes()
        header[k] = {"dtype": dt, "shape": list(np.shape(arr)), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = (raw_header if raw_header is not None else json.dumps(header, indent=1)).encode()
    if pad:
        h += b" " * (-len(h) % 8)
    (OUT / name).write_bytes(struct.pack("<Q", len(h)) + h + body)

OUT.mkdir(parents=True, exist_ok=True)
save("all_types.safetensors", {
    "bf16": ("BF16", [[1.0, -2.5], [3.140625, 1e10]]),
    "f16": ("F16", [0.5, -0.1, 65504.0]),
    "f32": ("F32", [[0.1, 0.2, 0.3]]),
    "f64": ("F64", [1e-300, 2.0]),
    "i16": ("I16", [-32768, 7]),
    "u8": ("U8", [0, 200, 255]),
    "u16": ("U16", [65535, 1]),
    "i64": ("I64", [-(2 ** 62), 5]),
    "i32": ("I32", [[1, 2], [3, 4]]),
    "i8": ("I8", [-128, 127]),
    "scalar": ("F32", np.float32(2.5)),
}, metadata={"format": "pt", "note": "made by tests/make_weights_fixtures.py"})
save("bad_type.safetensors", {"flags": ("U8", [1])}, raw_header=json.dumps(
    {"flags": {"dtype": "BOOL", "shape": [1], "data_offsets": [0, 1]}}))
save("bad_shape.safetensors", {"w": ("F32", [1.0, 2.0])}, raw_header=json.dumps(
    {"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}))
save("bad_fields.safetensors", {"w": ("F32", [1.0])}, raw_header=json.dumps(
    {"w": {"dtype": "F32", "data_offsets": [0, 4]}}))
(OUT / "not_weights.safetensors").write_bytes(b"hello, this is text")
