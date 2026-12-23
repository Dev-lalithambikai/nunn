#!/usr/bin/env python3
"""tools/gguf_size.py - aios-model.json beside a model folder's model.gguf (decision 145),
so the planner (aios/ai/models.nn) can size a GGUF model without reading its weights:

    python3 tools/gguf_size.py models/bonsai2-2b/model.gguf

The weights are counted from the file's tensors; "bytes" is what the AI service holds
for them natively (ternary matrices kept in 2 bits, a value a quarter byte plus an f32
scale a block; every other tensor as f32), plus room for the key/value caches of 512
tokens, and a tenth on top, as models.size() reckons a Hugging Face folder.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "interpreter"))
import weights  # noqa: E402

CONTEXT = 512


def main():
    path = pathlib.Path(sys.argv[1])
    g = weights.read_gguf(str(path), path.name, quantize=2)
    meta, count, held = g["metadata"], 0, 0
    for t in g["tensors"].values():
        a = getattr(t, "a", None)
        if a is None:
            continue
        count += a.size
        if getattr(t, "bits", None) == 2:
            held += a.size // 4 + t.scale.size * 4
        else:
            held += a.size * 4
    arch = meta.get("general.architecture", "")
    layers = int(meta.get(f"{arch}.block_count", 0))
    kv = meta.get(f"{arch}.attention.head_count_kv", meta.get(f"{arch}.attention.head_count", 1))
    kv = max(kv) if isinstance(kv, list) else kv
    key_len = int(meta.get(f"{arch}.attention.key_length", meta.get(f"{arch}.embedding_length", 0) // max(1, int(meta.get(f"{arch}.attention.head_count", 1)))))
    cache = 2 * layers * int(kv) * key_len * CONTEXT * 4
    out = {"format": "gguf", "weights": int(count), "bytes": int((held + cache) * 1.1), "layers": layers}
    (path.parent / "aios-model.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"{path}: {count:,} weights, {out['bytes'] / 2 ** 30:.2f} GiB held by the service")


if __name__ == "__main__":
    main()
