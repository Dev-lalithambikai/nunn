#!/usr/bin/env python3
"""aios/ai/llama.nn on a real published model, against numpy.

    python3 tests/check_real_model.py <model folder> [--run] [--no-8bit]

The folder is a model as Hugging Face publishes it (config.json, model.safetensors or
split files with model.safetensors.index.json, tokenizer.json), for example
SmolLM-135M. For each prompt, a Nunn program built natively with nunnc (and with --run
also `nunnc run`) prints the token ids, the next-token scores and the greedy
continuation; numpy computes the same from the same files with transformers' Llama
formulas (the reference in tests/compare_llama.py). The ids must be equal, the scores
close (relative 1e-3 of the largest), and each token of the continuation numpy's best,
or within 1e-3 of it (a near tie, where rounding may decide).

--no-8bit leaves out the second pass with 8-bit weights (for larger models, to keep
the memory needed in bounds). SentencePiece-style tokenizers (Llama 2, TinyLlama) are
followed too.

CI downloads SmolLM-135M and runs this (.github/workflows/native.yml, job real-model);
the sandbox the project is developed in cannot download models.
"""
import json, pathlib, struct, subprocess, sys, tempfile, time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as ref  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["The capital of France is", "Water boils at", "def fibonacci(n):",
           "Once upon a time, there was a little", "In 1969, 3 astronauts flew 384400 km to the"]
# a text apart from the prompts, from which keys' channel scales are taken as a load-time
# calibration would take them (decision 143)
CALIBRATION = ("The weather today is mild. 1, 2, 3: count with me! def add(a, b): return a + b. "
               "Thiruvalluvar wrote the Thirukkural in Tamil; Paris is in France.")
N = 10
TYPES = {"F32": "<f4", "F16": "<f2", "F64": "<f8", "I64": "<i8", "I32": "<i4"}


def read_safetensors(path):
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    body = memoryview(data)[8 + n:]
    out = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = body[a:b]
        if info["dtype"] == "BF16":
            x = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        else:
            x = np.frombuffer(raw, dtype=TYPES[info["dtype"]]).astype("<f4")
        out[key] = x.reshape(info["shape"])
    return out


def read_pth(path, cfg):
    """model.pth (a PyTorch checkpoint, as MiniMind publishes its weights, decision 136),
    read by the interpreter's own reader (nothing in it runs), as float32 arrays by
    Hugging Face's names: MiniMind's older names mapped as compare_minimind.py maps them."""
    sys.path.insert(0, str(ROOT / "interpreter"))
    import weights  # noqa: E402  (interpreter/weights.py)
    import compare_minimind  # noqa: E402
    raw = weights.read_pth(str(path), path.name)
    w = {k: np.asarray(v.a, dtype="float32") for k, v in raw.items() if hasattr(v, "a")}
    if "tok_embeddings.weight" in w:
        H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        w = compare_minimind.to_hf(w, H, KV, cfg.get("head_dim", cfg["hidden_size"] // H))
    if "lm_head.weight" not in w:
        w["lm_head.weight"] = w["model.embed_tokens.weight"]
    return w


def load(folder):
    cfg = json.loads((folder / "config.json").read_text())
    cfg.setdefault("num_key_value_heads", cfg["num_attention_heads"])
    cfg.setdefault("rope_theta", 10000.0)
    cfg.setdefault("rms_norm_eps", 1e-6)
    index = folder / "model.safetensors.index.json"
    if (folder / "model.pth").exists() and not (folder / "model.safetensors").exists() and not index.exists():
        return cfg, read_pth(folder / "model.pth", cfg)
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    w = {}
    for f in files:
        w.update(read_safetensors(folder / f))
    if cfg.get("tie_word_embeddings", False):
        w.pop("lm_head.weight", None)
    return cfg, w


def pre_steps(pre):
    """The pre-tokenizer's steps, named as llama.nn names them."""
    if not isinstance(pre, dict):
        return []
    kind = pre.get("type")
    if kind == "Sequence":
        return [s for p in pre["pretokenizers"] for s in pre_steps(p)]
    if kind == "ByteLevel":
        return ["gpt2"] if pre.get("use_regex", True) else []
    if kind == "Digits":
        return ["digit" if pre.get("individual_digits") else "digits"]
    if kind == "Split" and "Regex" in pre.get("pattern", {}):
        rx = pre["pattern"]["Regex"]
        return ["llama3" if r"\p{N}{1,3}" in rx else "qwen2" if r"\p{N}|" in rx else "gpt2"]
    return []


def tokenizer(folder):
    """vocab, merge ranks, and how the text is cut and started (a map)."""
    spec = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = dict(spec["model"]["vocab"])
    for a in spec.get("added_tokens", []):
        vocab[a["content"]] = a["id"]
    merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in spec["model"]["merges"]]
    start = []
    post = spec.get("post_processor") or {}
    if post.get("type") == "TemplateProcessing":
        for item in post["single"]:
            if "Sequence" in item:
                break
            if "SpecialToken" in item:
                start.append(vocab[item["SpecialToken"]["id"]])
    how = {"steps": pre_steps(spec.get("pre_tokenizer")) or ["gpt2"], "whole": spec["model"].get("ignore_merges", False),
           "start": start, "sp": None}
    # SentencePiece-style (Llama 2, TinyLlama): spaces as "▁" by the normalizer or Metaspace
    def metaspace(x):
        if not isinstance(x, dict):
            return None
        if x.get("type") == "Metaspace":
            return x
        for p in x.get("pretokenizers", []):
            if metaspace(p):
                return metaspace(p)
        return None
    norm = json.dumps(spec.get("normalizer"))
    if '"Prepend"' in norm or '"content": "\u2581"' in norm or "\u2581" in norm:
        how["sp"] = ("whole", "always")
    ms = metaspace(spec.get("pre_tokenizer"))
    if ms:
        how["sp"] = ("words" if ms.get("split", True) else "whole",
                     ms.get("prepend_scheme", "always") if ms.get("add_prefix_space", True) else "never")
    return vocab, {m: i for i, m in enumerate(merges)}, how


def encode(text, vocab, ranks, how):
    """Byte-level BPE after the tokenizer's pre-tokenizer steps (no added tokens in these
    prompts)."""
    if how["sp"]:
        ids = ref.encode_sp(text, vocab, ranks, *how["sp"])
        return ids if how["start"] else ids[1:]
    bc = ref.byte_chars()
    by_rank = {r: m for m, r in ranks.items()}
    ids = list(how["start"])
    for piece in ref.pre_tokenize(text, how["steps"]):
        word = "".join(bc[b] for b in piece.encode("utf-8"))
        if how["whole"] and word in vocab:
            ids.append(vocab[word])
            continue
        parts = list(word)
        while len(parts) > 1:
            found = [(ranks[(a, b)], i) for i, (a, b) in enumerate(zip(parts, parts[1:])) if (a, b) in ranks]
            if not found:
                break
            a, b = by_rank[min(found)[0]]
            out, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        ids += [vocab[p] for p in parts]
    return ids


def decode(ids, vocab):
    inv = {i: t for t, i in vocab.items()}
    if "<0x0A>" in vocab:
        return ref.decode_sp([i for i in ids if i in inv], inv, strip=False)
    bc = ref.byte_chars()
    return bytes(bc.index(c) for i in ids if i in inv for c in inv[i] if c in bc).decode("utf-8", errors="replace")


def forward(cfg, w, ids, kv=(0, 0, 0, 0)):
    cfg = dict(cfg)
    cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    return ref.forward(cfg, w, ids, kv)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = pathlib.Path(sys.argv[1]).resolve()
    cfg, w = load(folder)
    vocab, ranks, how = tokenizer(folder)
    eos = cfg.get("eos_token_id", -1)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", f'let m = llama.load("{folder}")', f'let t = llama.tokenizer("{folder}")']
        for k, p in enumerate(PROMPTS):
            lines += [f"let ids{k} = llama.encode(t, {json.dumps(p)})", f"print(ids{k})", f"var out{k} = []",
                      f"for x in llama.next_scores(m, ids{k}) {{ push(out{k}, text(x)) }}",
                      f'print(join(out{k}, " "))', f"print(llama.run(m, ids{k}, {N}))"]
        # the model again with 8-bit weights, one scale per row (llama.load_bits)
        eight = "--no-8bit" not in sys.argv
        if eight:
            lines.append(f'let q = llama.load_bits("{folder}", 8)')
        for k, p in enumerate(PROMPTS if eight else []):
            lines += [f"var q{k} = []", f"for x in llama.next_scores(q, ids{k}) {{ push(q{k}, text(x)) }}",
                      f'print(join(q{k}, " "))', f"print(llama.run(q, ids{k}, {N}))"]
        prog = tmp / "real.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        exe = tmp / "real"
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True)
        runs = {"native": [str(exe)]}
        if "--run" in sys.argv:
            runs["nunnc run"] = [str(NUNNC), "run", str(prog)]
        for way, cmd in runs.items():
            began = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            got = r.stdout.splitlines()
            print(f"info {way}: the Nunn program took {time.time() - began:.0f} s; what follows is numpy", flush=True)
            if r.returncode or len(got) != (5 if eight else 3) * len(PROMPTS):
                print(f"DIFF {way}: the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
                bad += 1
                continue
            for k, p in enumerate(PROMPTS):
                ids = encode(p, vocab, ranks, how)
                want = forward(cfg, w, ids)
                scores = np.array([float(x) for x in got[3 * k + 1].split()])
                err = float(np.abs(scores - want).max() / np.abs(want).max())
                cont = json.loads(got[3 * k + 2])
                # the greedy path, allowing another choice only at a near tie (then numpy
                # follows the path Nunn took)
                path, ties, wrong = list(ids), 0, 0
                for nxt in cont:
                    s = forward(cfg, w, path)
                    best = int(np.argmax(s))
                    if nxt != best:
                        if s[best] - s[nxt] < 1e-3 * abs(s[best]):
                            ties += 1
                        else:
                            wrong += 1
                            break
                    path.append(nxt)
                    if nxt == eos:
                        break
                checks = [json.loads(got[3 * k]) == ids, err < 1e-3, wrong == 0]
                ok = all(checks)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {way} {p!r}: {len(ids)} tokens, scores within {err:.1e}, "
                      f"continues {decode(cont, vocab)!r}" + (f" ({ties} near ties)" if ties else "")
                      + ("" if ok else f"  {checks}"))
            # 8-bit: the same numbers as numpy with the same quantization; how the text
            # compares with the full-width model's is only reported
            wq = {key: ref.quantize_rows(v) if v.ndim >= 2 else v for key, v in w.items()} if eight else {}
            at = 3 * len(PROMPTS)
            for k, p in enumerate(PROMPTS if eight else []):
                ids = encode(p, vocab, ranks, how)
                want = forward(cfg, wq, ids)
                scores = np.array([float(x) for x in got[at + 2 * k].split()])
                err = float(np.abs(scores - want).max() / np.abs(want).max())
                full = forward(cfg, w, ids)
                cont = json.loads(got[at + 2 * k + 1])
                ok = err < 1e-3
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {way} 8-bit {p!r}: scores within {err:.1e} of numpy's 8-bit model, "
                      f"best token {'the same as' if int(np.argmax(scores)) == int(np.argmax(full)) else 'not'} "
                      f"the full model's, continues {decode(cont, vocab)!r}")
    # informative: how far fewer-bit KV caches move the scores on real weights, rows kept
    # as they are vs around their midpoints (llama.kv_mid, decision 97; numpy only, the
    # Nunn side is checked against the same numpy in compare_llama.py)
    for kb, vb in ((8, 8), (4, 4)):
        drift = [0.0, 0.0]
        for p in PROMPTS:
            ids = encode(p, vocab, ranks, how)
            full = forward(cfg, w, ids)
            for i in (0, 1):
                drift[i] += float(np.abs(forward(cfg, w, ids, (kb, vb, 0, i, "none")) - full).max() / np.abs(full).max()) / len(PROMPTS)
        now = sum(float(np.abs(forward(cfg, w, encode(p, vocab, ranks, how), (kb, vb, 0, 1)) - forward(cfg, w, encode(p, vocab, ranks, how))).max()
                        / np.abs(forward(cfg, w, encode(p, vocab, ranks, how))).max()) for p in PROMPTS) / len(PROMPTS)
        centred = sum(float(np.abs(forward(cfg, w, encode(p, vocab, ranks, how), (kb, vb, 0, 1, 5)) - forward(cfg, w, encode(p, vocab, ranks, how))).max()
                            / np.abs(forward(cfg, w, encode(p, vocab, ranks, how))).max()) for p in PROMPTS) / len(PROMPTS)
        print(f"info KV cache {kb}/{vb} bits on {folder.name}: centred by the prompt's mean and scaled from the weights "
              f"{centred:.2%}")
        print(f"info KV cache {kb}/{vb} bits on {folder.name}: scores move {drift[0]:.2%} (rows as they are), "
              f"{drift[1]:.2%} (rows around their midpoints), {now:.2%} as llama.nn keeps them (keys scaled by "
              f"channel from the weights, decision 143), mean over the prompts")
        # keys' channels centred over the prompt, and also scaled by channel (numpy only,
        # to choose what llama.nn does about models with outlier key channels, decision 143)
        more = [0.0, 0.0, 0.0]
        for p in PROMPTS:
            ids = encode(p, vocab, ranks, how)
            full = forward(cfg, w, ids)
            for i, k in enumerate(((kb, vb, 0, 1, 1), (kb, vb, 0, 0, 2), (0, vb, 0, 1))):
                more[i] += float(np.abs(forward(cfg, w, ids, k) - full).max() / np.abs(full).max()) / len(PROMPTS)
        print(f"info KV cache {kb}/{vb} bits on {folder.name}: keys centred by channel {more[0]:.2%}, "
              f"centred and scaled by channel {more[1]:.2%}, keys kept in f32 {more[2]:.2%}")
        # scales alone, tied over each rotation pair (they could live in the weights):
        # from the prompt itself, and from another text (as a load-time calibration would)
        cal = ref.key_scales(dict(cfg, head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
                             w, encode(CALIBRATION, vocab, ranks, how))
        # and from 64 token ids spread evenly over the vocabulary (no tokenizer needed)
        V = w["model.embed_tokens.weight"].shape[0]
        spread = ref.key_scales(dict(cfg, head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
                                w, [(i * 7919) % V for i in range(1, 65)])
        # and from the weights alone: each key channel's size for a unit-sized input (the
        # row of k_proj times the norm before it, plus its bias), or with q/k norms the
        # k_norm weight
        H_ = cfg["num_attention_heads"]
        hd_ = cfg.get("head_dim", cfg["hidden_size"] // H_)
        KV_ = cfg.get("num_key_value_heads", H_)
        static = []
        for l in range(cfg["num_hidden_layers"]):
            p_ = f"model.layers.{l}."
            if p_ + "self_attn.k_norm.weight" in w:
                est = np.tile(np.abs(w[p_ + "self_attn.k_norm.weight"]), KV_)
            else:
                wk = w[p_ + "self_attn.k_proj.weight"] * w[p_ + "input_layernorm.weight"][None, :]
                est = np.sqrt((wk.astype("float64") ** 2).sum(1)) + np.abs(w.get(p_ + "self_attn.k_proj.bias", 0))
            static.append(est.reshape(KV_, 1, hd_).astype("float32"))
        sc = [0.0, 0.0, 0.0, 0.0]
        for p in PROMPTS:
            ids = encode(p, vocab, ranks, how)
            full = forward(cfg, w, ids)
            for i, k in enumerate(((kb, vb, 0, 1, 3), (kb, vb, 0, 1, 4, cal), (kb, vb, 0, 1, 4, spread),
                                   (kb, vb, 0, 1, 4, static))):
                sc[i] += float(np.abs(forward(cfg, w, ids, k) - full).max() / np.abs(full).max()) / len(PROMPTS)
        print(f"info KV cache {kb}/{vb} bits on {folder.name}: keys scaled by channel pair (rows around midpoints) "
              f"from the prompt {sc[0]:.2%}, from another text {sc[1]:.2%}, from spread token ids {sc[2]:.2%}, "
              f"from the weights {sc[3]:.2%}")
    print(f"{len(PROMPTS)} prompts on {folder.name}: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
