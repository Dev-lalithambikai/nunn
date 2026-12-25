#!/usr/bin/env python3
"""Attack lab: whole models from outside whose settings and tokenizers lie (decision 250):
a tiny random Llama model in a folder (config.json, tokenizer.json, model.safetensors) and
as one GGUF file, with one setting or token table changed at a time to the values that
readers get wrong, then loaded and run by aios/ai/llama.nn. It must run or stop with a plain
mistake: no crash of the runtime, no hang, no memory far beyond the model's size.
(A model for the AI service is checked by its signature first; this is about a model that
was signed without looking, or not signed at all.)

    python3 tests/attack/fuzz_model.py [how many changes, default 400] [seed]
"""
import copy, json, os, pathlib, random, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tests" / "attack")]
import compare_llama as cl
import fuzz_files as ff

ODD = [0, 1, -1, 2, 3, 7, 1000, 65536, 1 << 24, 1 << 31, 1 << 40, (1 << 63) - 1, -(1 << 63), 1 << 64, 0.5, -0.0, 1e308, 1e-320, None, True, "", "x", "9" * 40,
       [], [1], {}, {"a": 1}, [[]]]
PROGRAM = """
import llama
let a = args()
if a[0] == "folder" {
    let m = llama.load(a[1])
    let t = llama.tokenizer(a[1])
    let ids = llama.encode(t, "the tea is hot, 2 cups")
    print(llama.decode(t, llama.run(m, ids, 3)))
} else {
    let g = llama.load_gguf(a[1], 0)
    let ids = llama.encode(g[1], "the tea is hot, 2 cups")
    print(llama.decode(g[1], llama.run(g[0], ids, 3)))
}
print("ran")
"""

def places(v, at=()):
    """Every place in a JSON value: the path to it."""
    yield at
    if isinstance(v, dict):
        for k in list(v)[:40]:
            yield from places(v[k], at + (k,))
    elif isinstance(v, list):
        for i in range(min(len(v), 4)):
            yield from places(v[i], at + (i,))

def put(v, at, new):
    v = copy.deepcopy(v)
    if not at:
        return new
    x = v
    for k in at[:-1]:
        x = x[k]
    x[at[-1]] = new
    return v

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 250)
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 60)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in cl.SPECIAL:
        vocab[t] = len(vocab)
    tok = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in cl.SPECIAL],
           "pre_tokenizer": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        exe = tmp / "model"
        src = ROOT / "aios" / "ai" / f".fuzz_model_{os.getpid()}.nn"
        src.write_text(PROGRAM)
        try:
            subprocess.run([str(ff.NUNNC), "build", str(src), "-o", str(exe)], check=True)
        finally:
            src.unlink()
        cfg, w = cl.make_model(np.random.default_rng(5), len(vocab), True, eos)
        cfg |= {"model_type": "llama", "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                                        "original_max_position_embeddings": 128}, "head_dim": 8}
        good = tmp / "good"
        good.mkdir()
        w = cl.save_model(good, cfg, w)
        gguf = tmp / "good.gguf"
        cl.save_gguf(gguf, {k: v for k, v in cfg.items() if k not in ("model_type", "rope_scaling")}, w, vocab, merges)
        (good / "tokenizer.json").write_text(json.dumps(tok))
        for how, p in (("folder", good), ("gguf", gguf)):
            code, out, secs, mb = ff.run([exe, how, p])
            assert code == 0 and "ran" in out, (how, code, out)
            print(f"the good {how}: {secs:.1f} s, {mb} MB")
        weights = (good / "model.safetensors").read_bytes()
        raw = gguf.read_bytes()
        meta_end = raw.index(b"token_embd.weight")
        jobs = [("config", at, v) for at in places(cfg) for v in ODD]
        first = [("tokenizer", ("added_tokens", 0, "content"), ""), ("config", ("head_dim",), 1 << 40), ("config", ("num_hidden_layers",), 1 << 24),
                 ("config", ("num_key_value_heads",), 1 << 31)]      # (each hung once)
        rng.shuffle(jobs)
        jobs = first + jobs[:n // 2]
        jobs += [("tokenizer", at, rng.choice(ODD)) for at in rng.choices(list(places(tok)), k=n // 4)]
        jobs += [("gguf", rng.randrange(8, meta_end - 8), rng.choice(ff.EDGES)) for _ in range(n - len(jobs))]

        def one(job):
            i, (what, at, new) = job
            if what == "gguf":
                p = tmp / f"m{i}.gguf"
                p.write_bytes(raw[:at] + struct.pack("<Q", new)[:rng.choice([1, 4, 8])] + raw[at + 8:])
                ff.judge(f"model {what} byte {at} = {new}", "nunnc", len(raw), ff.run([exe, "gguf", p]), 200)
                p.unlink()
                return
            d = tmp / f"m{i}"
            d.mkdir()
            (d / "config.json").write_text(json.dumps(put(cfg, at, new) if what == "config" else cfg))
            (d / "tokenizer.json").write_text(json.dumps(put(tok, at, new) if what == "tokenizer" else tok))
            (d / "model.safetensors").write_bytes(weights)
            ff.judge(f"model {what} {'.'.join(map(str, at))[:60]} = {str(new)[:30]}", "nunnc", len(weights), ff.run([exe, "folder", d]), 200)
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(one, enumerate(jobs)))
    print(f"{ff.done} models, {len(ff.findings)} findings")
    return 1 if ff.findings else 0

if __name__ == "__main__":
    sys.exit(main())
