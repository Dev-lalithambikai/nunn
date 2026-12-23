#!/usr/bin/env python3
"""tools/gguf_size.py - aios-model.json beside a model folder's model.gguf (decision 145),
so the planner (aios/ai/models.nn) can size a GGUF model without reading its weights:

    python3 tools/gguf_size.py models/bonsai2-2b/model.gguf

Only the file's header is read (plain Python, no numpy): the weights are counted from
its tensors' sizes; "bytes" is what the AI service holds for them natively (ternary
matrices kept in 2 bits, a value a quarter byte plus an f32 scale a block; every other
tensor as f32), plus room for the key/value caches of 512 tokens, and a tenth on top, as
models.size() reckons a Hugging Face folder.
"""
import json, pathlib, struct, sys

CONTEXT = 512
TERNARY = {42: 64, 142: 128, 143: 128}   # Q2_0, PQ2_0, PTQ1_0: values a block


class Header:
    def __init__(self, f):
        self.f = f

    def num(self, fmt):
        return struct.unpack("<" + fmt, self.f.read(struct.calcsize("<" + fmt)))[0]

    def text(self):
        return self.f.read(self.num("Q")).decode("utf-8", errors="replace")

    def value(self, t):
        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in scalar:
            return self.num(scalar[t])
        if t == 8:
            return self.text()
        if t == 9:
            inner, n = self.num("I"), self.num("Q")
            return [self.value(inner) for _ in range(n)]
        raise SystemExit(f"gguf_size.py: unknown GGUF value type {t}")


def main():
    path = pathlib.Path(sys.argv[1])
    with open(path, "rb") as f:
        h = Header(f)
        if f.read(4) != b"GGUF":
            raise SystemExit(f"gguf_size.py: {path} is not a GGUF file")
        h.num("I")
        n_tensors, n_kv = h.num("Q"), h.num("Q")
        meta = {}
        for _ in range(n_kv):
            key = h.text()
            meta[key] = h.value(h.num("I"))
        count = held = 0
        for _ in range(n_tensors):
            h.text()
            dims = [h.num("Q") for _ in range(h.num("I"))]
            t = h.num("I")
            h.num("Q")
            n = 1
            for d in dims:
                n *= d
            count += n
            held += n // 4 + n // TERNARY[t] * 4 if t in TERNARY and len(dims) >= 2 else n * 4
    arch = meta.get("general.architecture", "")
    layers = int(meta.get(f"{arch}.block_count", 0))
    heads = meta.get(f"{arch}.attention.head_count", 1)
    heads = max(heads) if isinstance(heads, list) else heads
    kv = meta.get(f"{arch}.attention.head_count_kv", heads)
    kv = max(kv) if isinstance(kv, list) else kv
    key_len = int(meta.get(f"{arch}.attention.key_length", int(meta.get(f"{arch}.embedding_length", 0)) // max(1, int(heads))))
    cache = 2 * layers * int(kv) * key_len * CONTEXT * 4
    out = {"format": "gguf", "weights": int(count), "bytes": int((held + cache) * 1.1), "layers": layers}
    (path.parent / "aios-model.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"{path}: {count:,} weights, {out['bytes'] / 2 ** 30:.2f} GiB held by the service")


if __name__ == "__main__":
    main()
