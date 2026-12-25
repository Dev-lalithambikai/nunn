"""Safetensors files for the benchmark programs: numpy arrays, F32 and BF16."""
import json
import struct

import numpy as np


def read(path):
    data = np.fromfile(path, dtype="u1")
    n = struct.unpack("<Q", data[:8].tobytes())[0]
    out = {}
    for key, info in json.loads(data[8:8 + n].tobytes()).items():
        if key == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[8 + n + a:8 + n + b]
        if info["dtype"] == "BF16":
            x = (raw.view("<u2").astype("<u4") << 16).view("<f4")
        else:
            assert info["dtype"] == "F32", info["dtype"]
            x = raw.view("<f4") if raw.ctypes.data % 4 == 0 else np.frombuffer(raw.tobytes(), "<f4")
        out[key] = x.reshape(info["shape"])
    return out


def write(path, tensors, bf16=False):
    header, at = {}, 0
    for k, x in tensors.items():
        size = x.size * (2 if bf16 else 4)
        header[k] = {"dtype": "BF16" if bf16 else "F32", "shape": list(x.shape), "data_offsets": [at, at + size]}
        at += size
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for x in tensors.values():
            x = np.ascontiguousarray(x, "<f4")
            f.write(((x.view("<u4") >> 16).astype("<u2") if bf16 else x).tobytes())
