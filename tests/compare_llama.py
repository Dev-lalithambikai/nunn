#!/usr/bin/env python3
"""aios/ai/llama.nn (Llama-family models in Nunn) against numpy, on small random models
saved the way Hugging Face publishes models: config.json, model.safetensors (BF16,
weights [outputs, inputs], HF names) and tokenizer.json (byte-level BPE, merges learned
here from a little text).

Checked: the token ids of each prompt (against GPT-2's pattern run with Python's re and
the GPT-2 BPE loop written here), decoding back to the prompt, the next-token scores
(to 1e-4) and the greedy continuation, for a model with tied embeddings and one with
lm_head, saved in two files with an index, both with grouped-query attention; in 8 and
4 bits; and both saved as GGUF files the way llama.cpp's converter writes them. The
interpreter, `nunnc run` and (with --native) a native build must print the same.

    python3 tests/compare_llama.py [--native]
"""
import json, pathlib, random, re, struct, subprocess, sys, tempfile, unicodedata

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
CORPUS = (ROOT / "aios" / "ai" / "notes.txt").read_text(encoding="utf-8").replace("|", " ")
PROMPTS = ["The Sun is a star.", "Water boils at 100 degrees", "  two  spaces\nand lines\n\n",
           "Nunn's compiler, nunnc; it's fast!", "தமிழ் is old", "x²+y = 3.14 ✓ don't",
           "<|im_start|>user\nWhen does water boil?<|im_end|>\n<|im_start|>assistant\n", "a<|endoftext|>b<|im_end|>"]
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
N = 12
# (key bits, value bits, f32 window, midpoints): the window keeps the newest tokens' rows
# in f32 (llama.kv_window); 64 is longer than every prompt, so it must give the f32
# scores; midpoints (llama.kv_mid) keep each fewer-bit row around its midpoint
KV_SETTINGS = [(8, 8, 0, 1), (8, 4, 0, 1), (4, 4, 0, 0), (4, 4, 0, 1), (4, 4, 3, 0), (4, 4, 3, 1),
               (8, 4, 5, 1), (4, 4, 64, 1)]

# ------------------------------------------------------------------ reference tokenizer

def byte_chars():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    m = dict(zip(bs, (chr(c) for c in cs)))
    return [m[b] for b in range(256)]

def pattern(text):
    chars = set(text)
    esc = lambda cs: "".join(re.escape(c) for c in sorted(cs)) or "\\x00"
    L = esc(c for c in chars if unicodedata.category(c).startswith("L"))
    N = esc(c for c in chars if unicodedata.category(c).startswith("N"))
    return re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?[{L}]+| ?[{N}]+| ?[^\s{L}{N}]+|\s+(?!\S)|\s+")

QWEN_RX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA3_RX = QWEN_RX.replace(r"|\p{N}|", r"|\p{N}{1,3}|")

def pattern_v3(text, digits):
    r"""Llama 3's (digits 3) or Qwen2's (digits 1) pre-tokenizer regex, with \p{L} and
    \p{N} written out for the characters of `text` (Python's re has no \p{...})."""
    chars = set(text)
    esc = lambda cs: "".join(re.escape(c) for c in sorted(cs)) or "\\x00"
    L = esc(c for c in chars if unicodedata.category(c).startswith("L"))
    N = esc(c for c in chars if unicodedata.category(c).startswith("N"))
    return re.compile(rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n{L}{N}]?[{L}]+|[{N}]{{1,{digits}}}"
                      rf"| ?[^\s{L}{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

def pre_tokenize(text, steps):
    """The pieces of text after the pre-tokenizer steps (as llama.nn names them)."""
    pieces = [text]
    for step in steps:
        out = []
        for p in pieces:
            if step == "gpt2":
                out += pattern(p).findall(p)
            elif step in ("llama3", "qwen2"):
                out += pattern_v3(p, 3 if step == "llama3" else 1).findall(p)
            else:
                N = "".join(re.escape(c) for c in sorted(set(p)) if unicodedata.category(c).startswith("N")) or "\\x00"
                out += [x for x in re.split(f"([{N}]{'' if step == 'digit' else '+'})", p) if x]
        pieces = out
    return pieces

def encode_steps(text, vocab, ranks, steps, whole=False, start=(), special=SPECIAL):
    """encode() with other pre-tokenizer steps; whole: a piece in the vocabulary is one
    token (ignore_merges); start: ids put first."""
    bc = byte_chars()
    ids = list(start)
    for k, part in enumerate(re.split("(" + "|".join(re.escape(t) for t in special) + ")", text)):
        if k % 2 == 1:
            ids.append(vocab[part])
            continue
        for piece in pre_tokenize(part, steps):
            word = "".join(bc[b] for b in piece.encode("utf-8"))
            ids += [vocab[word]] if whole and word in vocab else [vocab[p] for p in bpe(word, ranks)]
    return ids

def bpe(word, ranks):
    parts = list(word)
    while len(parts) > 1:
        pairs = [(ranks.get((a, b)), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
        pairs = [p for p in pairs if p[0] is not None]
        if not pairs:
            break
        r = min(pairs)[0]
        a, b = [k for k, v in ranks.items() if v == r][0]
        out, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(parts[i])
                i += 1
        parts = out
    return parts

def encode(text, vocab, ranks):
    """Added tokens written in the text are their own ids; BPE for the rest."""
    bc = byte_chars()
    ids = []
    for k, part in enumerate(re.split("(" + "|".join(re.escape(t) for t in SPECIAL) + ")", text)):
        if k % 2 == 1:
            ids.append(vocab[part])
            continue
        for piece in pattern(part).findall(part):
            word = "".join(bc[b] for b in piece.encode("utf-8"))
            ids += [vocab[p] for p in bpe(word, ranks)]
    return ids

def train_bpe(text, merges):
    bc = byte_chars()
    words = {}
    for piece in pattern(text).findall(text):
        w = tuple(bc[b] for b in piece.encode("utf-8"))
        words[w] = words.get(w, 0) + 1
    out = []
    for _ in range(merges):
        counts = {}
        for w, n in words.items():
            for p in zip(w, w[1:]):
                counts[p] = counts.get(p, 0) + n
        if not counts:
            break
        best = max(sorted(counts), key=lambda p: counts[p])
        out.append(best)
        new = {}
        for w, n in words.items():
            ws, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                    ws.append(w[i] + w[i + 1])
                    i += 2
                else:
                    ws.append(w[i])
                    i += 1
            new[tuple(ws)] = new.get(tuple(ws), 0) + n
        words = new
    return out

# ------------------------------------------------------------------ reference model

def bf16(a):
    u = np.asarray(a, dtype="<f4").view("<u4").astype("uint64")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")

def save_file(path, w, f16=False):
    header, body = {}, b""
    for k, v in w.items():
        raw = v.astype("<f2").tobytes() if f16 else bf16(v).tobytes()
        header[k] = {"dtype": "F16" if f16 else "BF16", "shape": list(v.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)

def save_model(folder, cfg, w, shards=1, f16=False):
    """model.safetensors, or (shards > 1) model-0000i-of-0000n.safetensors and the index;
    BF16, or F16 (as MiniMind publishes its weights) with f16."""
    if f16:
        save_file(folder / "model.safetensors", w, f16=True)
        (folder / "config.json").write_text(json.dumps(cfg, indent=2))
        return {k: v.astype("<f2").astype("float32") for k, v in w.items()}
    if shards == 1:
        save_file(folder / "model.safetensors", w)
    else:
        names = list(w)
        index = {}
        for i in range(shards):
            file = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
            part = {k: w[k] for k in names[i::shards]}
            save_file(folder / file, part)
            index.update({k: file for k in part})
        (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    # the values the model really has: BF16 read back as f32
    return {k: (bf16(v).astype("uint32") << 16).view("<f4").reshape(v.shape) for k, v in w.items()}

def make_model(rng, V, tied, eos):
    d, H, KV, L, ff = 32, 4, 2, 2, 48
    hd = d // H
    cfg = {"architectures": ["LlamaForCausalLM"], "hidden_size": d, "intermediate_size": ff,
           "num_attention_heads": H, "num_key_value_heads": KV, "num_hidden_layers": L, "rms_norm_eps": 1e-5,
           "rope_theta": 10000.0, "vocab_size": V, "tie_word_embeddings": tied, "eos_token_id": eos,
           "max_position_embeddings": 256, "torch_dtype": "bfloat16"}
    r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
    w = {"model.embed_tokens.weight": r(V, d)}
    for l in range(L):
        p = f"model.layers.{l}."
        w[p + "input_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "self_attn.q_proj.weight"] = r(H * hd, d)
        w[p + "self_attn.k_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.v_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.o_proj.weight"] = r(d, H * hd)
        w[p + "post_attention_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "mlp.gate_proj.weight"] = r(ff, d)
        w[p + "mlp.up_proj.weight"] = r(ff, d)
        w[p + "mlp.down_proj.weight"] = r(d, ff)
    w["model.norm.weight"] = 1 + r(d) * 0.3
    if not tied:
        w["lm_head.weight"] = r(V, d)
    return cfg, w

def gguf_str(t):
    b = t.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def save_gguf(path, cfg, w, vocab, merges):
    """The model as llama.cpp's convert_hf_to_gguf.py writes it (F32 tensors): GGUF names,
    the q and k rows permuted in pairs for its rotary positions, settings and tokenizer
    in the metadata."""
    H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    def permute(a, n):
        return a.reshape(n, 2, a.shape[0] // n // 2, *a.shape[1:]).swapaxes(1, 2).reshape(a.shape)
    names = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    parts = {"input_layernorm.weight": "attn_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
             "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
             "self_attn.o_proj.weight": "attn_output.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight"}
    tensors = []
    for k, v in w.items():
        if k in names:
            g = names[k]
        else:
            l, part = k[len("model.layers."):].split(".", 1)
            g = f"blk.{l}.{parts[part]}"
            if part == "self_attn.q_proj.weight":
                v = permute(v, H)
            elif part == "self_attn.k_proj.weight":
                v = permute(v, KV)
        tensors.append((g, np.ascontiguousarray(v, dtype="<f4")))
    toks = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    kv = [("general.architecture", 8, gguf_str("llama")),
          ("llama.block_count", 4, struct.pack("<I", cfg["num_hidden_layers"])),
          ("llama.embedding_length", 4, struct.pack("<I", cfg["hidden_size"])),
          ("llama.attention.head_count", 4, struct.pack("<I", H)),
          ("llama.attention.head_count_kv", 4, struct.pack("<I", KV)),
          ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", cfg["rms_norm_eps"])),
          ("llama.rope.freq_base", 6, struct.pack("<f", cfg["rope_theta"])),
          ("tokenizer.ggml.model", 8, gguf_str("gpt2")),
          ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(toks)) + b"".join(gguf_str(t) for t in toks)),
          ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(toks))
           + b"".join(struct.pack("<i", 3 if t in SPECIAL else 1) for t in toks)),
          ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(gguf_str(f"{a} {b}") for a, b in merges)),
          ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", cfg["eos_token_id"]))]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, b in kv:
        out += gguf_str(k) + struct.pack("<I", t) + b
    blobs, at = [], 0
    for g, v in tensors:
        out += gguf_str(g) + struct.pack("<I", v.ndim) + b"".join(struct.pack("<Q", d) for d in reversed(v.shape))
        out += struct.pack("<IQ", 0, at)
        raw = v.tobytes()
        raw += b"\0" * (-len(raw) % 32)
        blobs.append(raw)
        at += len(raw)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + b"".join(blobs))

def key_pow2_scales(cfg, w, l, KV, hd):
    """llama.nn's key channel scales (decision 143) for layer l, [KV, 1, hd]: from the
    k_norm weight, or the k_proj row times the norm before it plus the bias; tied over
    each rotation pair (halves); the nearest power of two."""
    p = f"model.layers.{l}."
    gemma = cfg.get("model_type") in ("gemma", "gemma2", "gemma3_text")
    if p + "self_attn.k_norm.weight" in w:
        est = np.tile(np.abs(w[p + "self_attn.k_norm.weight"].astype("float32") + (1 if gemma else 0)), KV)
    elif p + "input_layernorm.weight" in w and (p + "self_attn.k_proj.weight" in w or p + "self_attn.qkv_proj.weight" in w):
        H = cfg["num_attention_heads"]
        W = (w[p + "self_attn.k_proj.weight"] if p + "self_attn.k_proj.weight" in w
             else w[p + "self_attn.qkv_proj.weight"][H * hd:H * hd + KV * hd]).astype("float32")
        g = w[p + "input_layernorm.weight"].astype("float32") + (1 if gemma else 0)
        est = np.sqrt((W * W) @ (g * g))
        if p + "self_attn.k_proj.bias" in w:
            est = est + np.abs(w[p + "self_attn.k_proj.bias"].astype("float32"))
    else:
        return np.ones((KV, 1, hd), "float32")
    est = est.reshape(KV, hd)
    n = int(hd * cfg.get("partial_rotary_factor", 1.0))   # only the first n channels turn
    big = np.concatenate([np.maximum(est[:, :n], np.roll(est[:, :n], n // 2, -1)), est[:, n:]], -1).astype("float64")
    out = np.where(big > 0, 2.0 ** np.floor(np.log(np.where(big > 0, big, 1)) / np.log(2.0) + 0.5), 1.0)
    return out.astype("float32").reshape(KV, 1, hd)


def key_scales(cfg, w, ids):
    """Each layer's keys' largest size per channel over ids (for forward()'s kv[4] = 4)."""
    got = []
    forward(cfg, w, ids, (0, 0, 0, 0, "collect", got))
    return got


def forward(cfg, w, ids, kv=(0, 0, 0, 0)):
    """The logits after the last id, the whole sequence at once, as transformers'
    LlamaForCausalLM computes them (and Gemma's and Gemma 2's models, as
    GemmaForCausalLM and Gemma2ForCausalLM do in float32). kv = (key bits, value bits):
    each token's key and value rows kept in 8 or 4 bits as llama.kv_bits() keeps them;
    kv[2] > 0: a query reads the rows of the newest kv[2] tokens (itself included) in f32,
    as llama.kv_window() keeps them; kv[3]: fewer-bit rows kept around their midpoints, as
    llama.kv_mid(true) keeps them. 8-bit keys are scaled by channel as llama.nn scales them
    (key_pow2_scales) unless kv[4] says otherwise ("none": not scaled).

    Gemma 3 (Gemma3ForCausalLM: q and k norms, two rotary bases), the sliding windows of
    Gemma 2, Gemma 3, Phi-3 and Mistral (local_layers()), Phi-3's long rope and
    partial_rotary_factor are followed too. cfg["_span"] (default: the ids' count) is how
    long the whole run gets, which chooses the long rope's factors."""
    d, H, KV = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd, T, eps = cfg.get("head_dim", d // H), len(ids), cfg["rms_norm_eps"]
    gemma = cfg.get("model_type") in ("gemma", "gemma2", "gemma3_text")
    gemma2 = cfg.get("model_type") in ("gemma2", "gemma3_text")
    if gemma:   # norms multiply by 1 + weight
        rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float64) + eps).astype(x.dtype) * (1 + g)
    else:
        rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float64) + eps).astype(x.dtype) * g
    cap = lambda x, c: np.tanh(x / c) * c if c else x
    act = ((lambda g: 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))) if gemma
           else (lambda g: g / (1 + np.exp(-g))))
    scale = cfg.get("query_pre_attn_scalar", hd) ** -0.5 if gemma else 1 / np.sqrt(hd)
    n_rot = int(hd * cfg.get("partial_rotary_factor", 1.0))
    def turns(inv, by=1.0):
        ang = np.outer(np.arange(T), inv)
        rest = np.zeros((T, hd - n_rot))
        return (np.concatenate([np.cos(ang) * by, np.cos(ang) * by, rest + 1], 1),
                np.concatenate([np.sin(ang) * by, np.sin(ang) * by, rest], 1))
    base = lambda theta: 1.0 / theta ** (np.arange(0, n_rot, 2) / n_rot)
    wide = turns(rope_scaling(cfg, base(cfg["rope_theta"]), cfg.get("_span", T)), long_rope_size(cfg))
    near_turns = turns(base(cfg["rope_local_base_freq"])) if cfg.get("rope_local_base_freq") else wide
    locals_ = local_layers(cfg)
    rot = lambda x: np.concatenate([-x[..., n_rot // 2:n_rot], x[..., :n_rot // 2], np.zeros_like(x[..., n_rot:])], -1)
    x = w["model.embed_tokens.weight"][ids]
    if gemma:
        x = x * np.float32(np.sqrt(d))
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        a = rms(x, w[p + "input_layernorm.weight"])
        bias = lambda n: w.get(p + f"self_attn.{n}_proj.bias", 0)     # Qwen2 has them
        q = (a @ w[p + "self_attn.q_proj.weight"].T + bias("q")).reshape(T, H, hd).transpose(1, 0, 2)
        k = (a @ w[p + "self_attn.k_proj.weight"].T + bias("k")).reshape(T, KV, hd).transpose(1, 0, 2)
        v = (a @ w[p + "self_attn.v_proj.weight"].T + bias("v")).reshape(T, KV, hd).transpose(1, 0, 2)
        if p + "self_attn.q_norm.weight" in w:   # Qwen3: each head's q and k normalised first
            q, k = rms(q, w[p + "self_attn.q_norm.weight"]), rms(k, w[p + "self_attn.k_norm.weight"])
        cos, sin = near_turns if locals_[l] else wide
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        mode = kv[4] if len(kv) > 4 else 0
        if mode == "collect":     # key_scales(): each channel's largest size, per layer
            kv[5].append(np.abs(k).max(1, keepdims=True))
        if mode == 5:
            # informative: centred by the prompt's mean, then the weights' scales (what
            # decision 143's next step would add)
            k = k - k.mean(1, keepdims=True)
        if mode in (1, 2):
            # informative only (check_real_model.py): each channel of a head's keys less
            # its mean over the prompt (the scores of one query all move by the same
            # amount, so attention is unchanged before rounding); kv[4] = 2 also divides
            # each channel by its largest size before the rows are rounded (scales that
            # the queries would carry)
            k = k - k.mean(1, keepdims=True)
        sc = np.abs(k).max(1, keepdims=True) + 1e-30 if mode == 2 else 1
        if (mode == 0 and kv[0] == 8) or mode == 5:
            sc = key_pow2_scales(cfg, w, l, KV, hd)   # as llama.nn scales 8-bit keys
        if mode in (3, 4):
            # scales only, the same for both channels of a rotation pair (so they could be
            # folded into the key and query weights, before the rotation): 3 from the prompt
            # itself, 4 from another text (kv[5], key_scales())
            big = np.abs(k).max(1, keepdims=True) if mode == 3 else kv[5][l]
            pair = np.maximum(big[..., :hd // 2], big[..., hd // 2:])
            sc = np.concatenate([pair, pair], -1) + 1e-30
        kq, vq = k, v
        rows = mid_rows if len(kv) > 3 and kv[3] else quantize_rows
        if kv[0]:
            kq = rows((k / sc).reshape(-1, hd), kv[0]).reshape(KV, T, hd) * sc
        if kv[1]:
            vq = rows(v.reshape(-1, hd), kv[1]).reshape(KV, T, hd)
        rep = lambda x: np.repeat(x, H // KV, 0)
        c = cfg.get("attn_logit_softcapping")
        near = np.zeros((T, T), bool)    # query i reads key j in f32
        if len(kv) > 2 and kv[2]:
            i, j = np.indices((T, T))
            near = j > i - kv[2]
        sq = cap(q @ rep(kq).transpose(0, 2, 1) * scale, c)
        sf = cap(q @ rep(k).transpose(0, 2, 1) * scale, c)
        att = np.where(near, sf, sq) + np.triu(np.full((T, T), -np.inf), 1)
        if locals_[l]:      # row i sees j only while i - j < sliding_window
            att = att + np.tril(np.full((T, T), -np.inf), -cfg["sliding_window"])
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = (np.where(near, att, 0) @ rep(v) + np.where(near, 0, att) @ rep(vq)).transpose(1, 0, 2).reshape(T, H * hd)
        if gemma2:
            x = x + rms(o @ w[p + "self_attn.o_proj.weight"].T, w[p + "post_attention_layernorm.weight"])
            b = rms(x, w[p + "pre_feedforward_layernorm.weight"])
        else:
            x = x + o @ w[p + "self_attn.o_proj.weight"].T
            b = rms(x, w[p + "post_attention_layernorm.weight"])
        if p + "mlp.gate.weight" in w:
            m = moe(cfg, w, p, b, act)
        else:
            g = b @ w[p + "mlp.gate_proj.weight"].T
            m = (act(g) * (b @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        x = x + (rms(m, w[p + "post_feedforward_layernorm.weight"]) if gemma2 else m)
    f = rms(x[-1], w["model.norm.weight"])
    out = w["lm_head.weight"] if "lm_head.weight" in w else w["model.embed_tokens.weight"]
    return cap(out @ f, cfg.get("final_logit_softcapping"))

def moe(cfg, w, p, b, act):
    """Qwen3-MoE's sparse MLP as transformers' Qwen3MoeSparseMoeBlock computes it: the
    router's softmax (float32), the top num_experts_per_tok experts of each token, their
    weights renormalised when norm_topk_prob, each expert's SwiGLU result times its weight
    added up in the experts' order."""
    logits = b @ w[p + "mlp.gate.weight"].T
    e = np.exp(logits - logits.max(-1, keepdims=True))
    probs = (e / e.sum(-1, keepdims=True)).astype("float32")
    k = min(cfg.get("num_experts_per_tok", 1), probs.shape[1])
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    wts = np.take_along_axis(probs, top, 1)
    if cfg.get("norm_topk_prob", False):
        wts = wts / wts.sum(1, keepdims=True)
    out = np.zeros_like(b)
    for x in range(probs.shape[1]):
        q = f"{p}mlp.experts.{x}."
        rows, slot = np.nonzero(top == x)
        if len(rows):
            h = b[rows]
            y = (act(h @ w[q + "gate_proj.weight"].T) * (h @ w[q + "up_proj.weight"].T)) @ w[q + "down_proj.weight"].T
            out[rows] += y * wts[rows, slot][:, None]
    return out


def local_layers(cfg):
    """For each layer, whether transformers gives it the sliding-window mask: layer_types,
    or what the model's configuration class fills in when config.json has none."""
    L, kind = cfg["num_hidden_layers"], cfg.get("model_type")
    if not cfg.get("sliding_window") or kind not in ("gemma2", "gemma3_text", "phi3", "mistral"):
        return [False] * L
    if cfg.get("layer_types"):
        return [t == "sliding_attention" for t in cfg["layer_types"]]
    if kind in ("phi3", "mistral"):
        return [True] * L
    if kind == "gemma2":
        return [bool((i + 1) % 2) for i in range(L)]
    return [bool((i + 1) % cfg.get("sliding_window_pattern", 6)) for i in range(L)]

def long_rope_size(cfg):
    """What Phi-3's long rope multiplies cos and sin by (1 for other models)."""
    sc = cfg.get("rope_scaling") or {}
    if sc.get("rope_type", sc.get("type")) not in ("longrope", "su"):
        return 1.0
    factor = cfg["max_position_embeddings"] / cfg["original_max_position_embeddings"]
    return np.sqrt(1 + np.log(factor) / np.log(cfg["original_max_position_embeddings"])) if factor > 1 else 1.0

def rope_scaling(cfg, inv, span=0):
    """The rotary frequencies after config.json's rope_scaling, as transformers works
    them out ("llama3": Llama 3.1/3.2; "linear"; "longrope": Phi-3, whose long factors
    serve a sequence of span tokens longer than the original context)."""
    sc = cfg.get("rope_scaling") or {}
    kind = sc.get("rope_type", sc.get("type"))
    if kind == "linear":
        return inv / sc["factor"]
    if kind in ("longrope", "su"):
        return inv / np.array(sc["long_factor" if span > cfg["original_max_position_embeddings"] else "short_factor"])
    if kind != "llama3":
        return inv
    factor, low, high = sc["factor"], sc.get("low_freq_factor", 1.0), sc.get("high_freq_factor", 4.0)
    old = sc.get("original_max_position_embeddings", 8192)
    wavelen = 2 * np.pi / inv
    out = np.where(wavelen > old / low, inv / factor, inv)
    smooth = (old / wavelen - low) / (high - low)
    medium = ~(wavelen < old / high) & ~(wavelen > old / low)
    return np.where(medium, (1 - smooth) * out / factor + smooth * out, out)

NUDGE = 0.0   # added before rounding: which way does a value exactly between two steps go (nudged)?

def nudged(run, right):
    """run()'s distance from Nunn's scores (right measures it). A key or value that lies between
    two 8-bit steps may round either way when the sums before it differ in their last digit,
    and the scores then move by 1e-4: so also with every value nudged by 1/5000 of a step
    (what an error of one part in 10^6 is for a value of 127 steps)."""
    global NUDGE
    best = None
    for NUDGE in (0.0, 2e-4, -2e-4):
        e = right(run())
        best = e if best is None else min(best, e)
        if best < 1e-4: break
    NUDGE = 0.0
    return best

def quantize_rows(a, bits=8):
    """quantize(a, bits, per_row: true) and back, as Nunn does it."""
    top = 127 if bits == 8 else 7
    a = a.astype("float32")
    big = np.abs(a).reshape(a.shape[0], -1).max(axis=1).astype("float64") / top
    big[big == 0] = 1.0
    s = big.astype("float32").reshape((a.shape[0],) + (1,) * (a.ndim - 1))
    q = np.clip(np.round(a / s + np.float32(NUDGE)), -top - 1, top)
    return q.astype("float32") * s

def mid_rows(a, bits=8):
    """Each row quantized around its midpoint and back, as llama.kv_mid(true) keeps it."""
    a = a.astype("float32")
    m = ((a.max(1).astype("float64") + a.min(1)) / 2).astype("float32")[:, None]
    return quantize_rows(a - m, bits) + m

def greedy(cfg, w, ids, n):
    ids, out = list(ids), []
    # (llama.nn chooses a long rope's factors once, for the prompt and its answer)
    cfg = dict(cfg, _span=len(ids) + n - 1)
    for _ in range(n):
        nxt = int(np.argmax(forward(cfg, w, ids)))
        out.append(nxt)
        ids.append(nxt)
        if nxt == cfg["eos_token_id"]:
            break
    return out

# ------------------------------------------------------------------ the comparison

def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(5)
    bc = byte_chars()
    merges = train_bpe(CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    for t in SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        models = {}
        for name, tied in (("tied", True), ("head", False)):
            folder = tmp / name
            folder.mkdir()
            cfg, w = make_model(rng, len(vocab), tied, eos)
            models[name] = (cfg, save_model(folder, cfg, w, 1 if tied else 2))
            save_gguf(tmp / f"{name}.gguf", cfg, models[name][1], vocab, merges)
            tk = dict(tokenizer)
            if not tied:   # the newer merges format: pairs
                tk["model"] = dict(tk["model"], merges=[[a, b] for a, b in merges])
            (folder / "tokenizer.json").write_text(json.dumps(tk, ensure_ascii=False), encoding="utf-8")
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", "var out = []"]
        for name in models:
            lines += [f'let m_{name} = llama.load("{tmp / name}")', f'let t_{name} = llama.tokenizer("{tmp / name}")']
            for p in PROMPTS:
                lit = json.dumps(p, ensure_ascii=False)
                lines += [f"print(llama.encode(t_{name}, {lit}))",
                          f"print(llama.decode(t_{name}, llama.encode(t_{name}, {lit})) == {lit})",
                          f"print(llama.run(m_{name}, llama.encode(t_{name}, {lit}), {N}))",
                          "out = []",
                          f"for x in llama.next_scores(m_{name}, llama.encode(t_{name}, {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))']
            lines.append(f'llama.use("{tmp / name}")')
            for p in PROMPTS:
                lines.append(f"print(llama.complete_line({json.dumps(p, ensure_ascii=False)}, {N}))")
            # sampling: only checked between the ways of running Nunn (same seed, same text)
            lines.append("llama.sampling(0.9, 8, 11)")
            for p in PROMPTS[:2]:
                lines.append(f"print(llama.complete_line({json.dumps(p, ensure_ascii=False)}, {N}))")
            lines.append("llama.sampling(0.0, 40, 1)")
            lines.append(f"print(llama.complete_turn({json.dumps(PROMPTS[6])}, {N}))")
            # several prompts at once (as the AI service runs waiting requests): each text
            # must be what it is alone
            many = [json.dumps(p, ensure_ascii=False) for p in PROMPTS[:6]]
            kinds = ["line", "turn", "line", "line", "turn", "line"]
            alone = ", ".join(f"llama.complete_{k}({p}, {N})" for p, k in zip(many, kinds))
            lines.append(f"print(llama.complete_many([{', '.join(many)}], {json.dumps(kinds)}, "
                         f"[{', '.join([str(N)] * 6)}]) == [{alone}])")
        # the same models with their matrices read in 8 bits, one scale per row
        # (and in 4 bits, stored two to a byte)
        for bits in (8, 4):
            for name in models:
                lines.append(f'let q{bits}_{name} = llama.load_bits("{tmp / name}", {bits})')
                for p in PROMPTS:
                    lit = json.dumps(p, ensure_ascii=False)
                    lines += ["out = []",
                              f"for x in llama.next_scores(q{bits}_{name}, llama.encode(t_{name}, {lit})) {{ push(out, text(x)) }}",
                              'print(join(out, " "))']
        # the key and value caches in fewer bits (llama.kv_bits)
        for kb, vb, kw, km in KV_SETTINGS:
            lines.append(f"llama.kv_bits({kb}, {vb})")
            lines.append(f"llama.kv_window({kw})")
            lines.append(f"llama.kv_mid({'true' if km else 'false'})")
            for name in models:
                for p in PROMPTS:
                    lit = json.dumps(p, ensure_ascii=False)
                    lines += ["out = []",
                              f"for x in llama.next_scores(m_{name}, llama.encode(t_{name}, {lit})) {{ push(out, text(x)) }}",
                              'print(join(out, " "))']
        lines.append("llama.kv_bits(0, 0)")
        lines.append("llama.kv_window(0)")
        lines.append("llama.kv_mid(true)")
        # the same models from GGUF files, as llama.cpp's converter writes them
        for name in models:
            lines.append(f'let gg_{name} = llama.load_gguf("{tmp / name}.gguf", 0)')
            for p in PROMPTS:
                lit = json.dumps(p, ensure_ascii=False)
                lines += [f"print(llama.encode(gg_{name}[1], {lit}))",
                          "out = []",
                          f"for x in llama.next_scores(gg_{name}[0], llama.encode(gg_{name}[1], {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))']
        prog = tmp / "llama_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "llama_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=900) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                first = next(i for i, (x, y) in enumerate(zip(o.splitlines() + [""], outs["interpreter"].splitlines() + [""]))
                             if x != y)
                print(f"DIFFER: {k} prints something else than the interpreter, from line {first + 1}:\n"
                      f"  {k}: {o.splitlines()[first:first + 2]}\n  interpreter: {outs['interpreter'].splitlines()[first:first + 2]}")
                bad += 1
        got = outs["interpreter"].splitlines()
        if len(got) != ((9 + len(KV_SETTINGS)) * len(PROMPTS) + 4) * len(models):
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        at = 0
        for name, (cfg, w) in models.items():
            for p in PROMPTS:
                ids = encode(p, vocab, ranks)
                cont = greedy(cfg, w, ids, N)
                scores = np.array([float(x) for x in got[at + 3].split()])
                err = float(np.abs(scores - forward(cfg, w, ids)).max())
                checks = [got[at] == json.dumps(ids).replace(",", ", ") or got[at] == str(ids),
                          got[at + 1] == "true", got[at + 2] == str(cont), err < 1e-4]
                ok = all(checks)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {name} {p!r}: {len(ids)} tokens, continues {cont[:6]}..., "
                      f"scores within {err:.1e}" + ("" if ok else f"  {checks} {got[at:at + 3]}"))
                at += 4
            # complete_line: the greedy text up to the first token holding a line break
            stops = {i for t, i in vocab.items() if "\u010a" in t}
            for p in PROMPTS:
                ids, cont = encode(p, vocab, ranks), []
                for _ in range(N):
                    nxt = int(np.argmax(forward(cfg, w, ids + cont)))
                    cont.append(nxt)
                    if nxt == cfg["eos_token_id"] or nxt in stops:
                        break
                inv = {i: t for t, i in vocab.items()}
                raw = bytes(bc.index(c) for i in cont if i != cfg["eos_token_id"] for c in inv[i])
                want = raw.decode("utf-8", errors="replace").split("\n")[0]
                ok = got[at] == want
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {name} complete_line {p!r}: {got[at]!r}" + ("" if ok else f" numpy: {want!r}"))
                at += 1
            print(f"     {name} sampled: {got[at]!r} {got[at + 1]!r}")
            at += 2
            # complete_turn: greedy up to the first added token
            ids, cont = encode(PROMPTS[6], vocab, ranks), []
            special_ids = {vocab[t] for t in SPECIAL}
            for _ in range(N):
                nxt = int(np.argmax(forward(cfg, w, ids + cont)))
                if nxt in special_ids:
                    break
                cont.append(nxt)
            inv = {i: t for t, i in vocab.items()}
            want = bytes(bc.index(c) for i in cont for c in inv[i]).decode("utf-8", errors="replace")
            ok = got[at] == want
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {name} complete_turn: {got[at]!r}" + ("" if ok else f" numpy: {want!r}"))
            at += 1
            ok = got[at] == "true"
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {name} complete_many: six prompts at once give each one's own text")
            at += 1
        # 8-bit weights: numpy with the same per-row quantization (each row's largest size
        # / 127 as its f32 scale, values rounded half to even), and how far the scores
        # move from the full-width model's
        for bits, (name, (cfg, w)) in [(b, m) for b in (8, 4) for m in models.items()]:
            wq = {k: quantize_rows(v, bits) if v.ndim >= 2 else v for k, v in w.items()}
            moved = 0.0
            for p in PROMPTS:
                ids = encode(p, vocab, ranks)
                scores = np.array([float(x) for x in got[at].split()])
                err = float(np.abs(scores - forward(cfg, wq, ids)).max())
                full = forward(cfg, w, ids)
                moved = max(moved, float(np.abs(scores - full).max() / np.abs(full).max()))
                ok = err < 1e-4
                bad += not ok
                if not ok:
                    print(f"DIFF {name} {bits}-bit {p!r}: scores differ from numpy's by {err:.1e}")
                at += 1
            print(f"ok   {name} {bits}-bit per-row weights: scores match numpy's; they move {moved:.1%} of the largest score "
                  f"from the full-width model's")
        # KV caches in 8 or 4 bits: numpy with each token's key and value rows quantized
        # the same way, and how far the scores move from the full-width cache's
        for kb, vb, kw, km in KV_SETTINGS:
            moved = 0.0
            for name, (cfg, w) in models.items():
                for p in PROMPTS:
                    ids = encode(p, vocab, ranks)
                    scores = np.array([float(x) for x in got[at].split()])
                    err = float(np.abs(scores - forward(cfg, w, ids, (kb, vb, kw, km))).max())
                    full = forward(cfg, w, ids)
                    moved = max(moved, float(np.abs(scores - full).max() / np.abs(full).max()))
                    ok = err < 1e-4
                    bad += not ok
                    if not ok:
                        print(f"DIFF {name} KV {kb}/{vb} bits, window {kw} {p!r}: scores differ from numpy's by {err:.1e}")
                    at += 1
            print(f"ok   KV cache with {kb}-bit keys and {vb}-bit values" + (f", newest {kw} in f32" if kw else "") + (", rows around midpoints" if km else "") + f": scores match numpy's; they move {moved:.2%} "
                  f"of the largest score from the f32 cache's")
        # GGUF: the same token ids, and scores within 1e-4 of numpy's (the attention adds
        # q's values in llama.cpp's order, so the last bits may differ)
        for name, (cfg, w) in models.items():
            worst = 0.0
            for p in PROMPTS:
                ids = encode(p, vocab, ranks)
                scores = np.array([float(x) for x in got[at + 1].split()])
                err = float(np.abs(scores - forward(cfg, w, ids)).max())
                worst = max(worst, err)
                ok = (got[at] == json.dumps(ids).replace(",", ", ") or got[at] == str(ids)) and err < 1e-4
                bad += not ok
                if not ok:
                    print(f"DIFF {name} GGUF {p!r}: ids {got[at]} want {ids}, scores within {err:.1e}")
                at += 2
            print(f"ok   {name} from a GGUF file: the same token ids, scores within {worst:.1e} of numpy's")
        # aios/ai/models.nn: the weights counted from config.json alone, and the choice
        (tmp / "models.nn").write_text((ROOT / "aios" / "ai" / "models.nn").read_text(encoding="utf-8"), encoding="utf-8")
        prog = tmp / "models_check.nn"
        prog.write_text("import models\n"
                        f'for m in models.installed("{tmp}") {{ print(m["name"], m["weights"]) }}\n'
                        f'print(models.choose("{tmp}", 1000000000.0)["name"])\n', encoding="utf-8")
        mruns = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                 "nunnc run": [str(NUNNC), "run", str(prog)]}
        mouts = {k: subprocess.run(c, capture_output=True, text=True, timeout=300) for k, c in mruns.items()}
        want = "".join(f"{name} {sum(x.size for x in w.values())}\n" for name, (cfg, w) in sorted(models.items()))
        want += max(models, key=lambda n: sum(x.size for x in models[n][1].values())) + "\n"
        for k, r in mouts.items():
            ok = r.stdout + r.stderr == want
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} models.nn ({k}): weights from config.json, largest chosen"
                  + ("" if ok else f"\n  got {r.stdout + r.stderr!r}\n  want {want!r}"))
        # the model router's needs (router.nn): two models kept loaded and switched with
        # select() give what each gives alone, and llama.CONF is the mean probability of the
        # tokens chosen, as numpy's softmax gives it
        rprog = tmp / "router_check.nn"
        rl = ["import llama", f'llama.use("{tmp / "tied"}")', "let a = llama.keep_loaded()",
              f'llama.use("{tmp / "head"}")', "let b = llama.keep_loaded()"]
        for p in PROMPTS[:4]:
            lit = json.dumps(p, ensure_ascii=False)
            for k in ("a", "b"):
                rl += [f"llama.select({k})", f"print(llama.run(llama.M[0], llama.encode(llama.T[0], {lit}), {N}))",
                       "print(llama.CONF[0])"]
        rprog.write_text("\n".join(rl) + "\n", encoding="utf-8")
        rout = subprocess.run([str(NUNNC), "run", str(rprog)], capture_output=True, text=True, timeout=600)
        rlines = rout.stdout.splitlines()
        worst, rbad = 0.0, 0
        at = 0
        for p in PROMPTS[:4]:
            ids = encode(p, vocab, ranks)
            for name in ("tied", "head"):
                cfg, w = models[name]
                gen = json.loads(rlines[at]) if at < len(rlines) else []
                probs = []
                for j in range(len(gen)):
                    sc = forward(cfg, w, ids + gen[:j]).astype(np.float64)
                    e = np.exp(sc - sc.max())
                    probs.append(e[gen[j]] / e.sum())
                    rbad += int(np.argmax(sc)) != gen[j]
                want = float(np.mean(probs)) if probs else 1.0
                got_c = float(rlines[at + 1]) if at + 1 < len(rlines) else -1.0
                worst = max(worst, abs(got_c - want))
                at += 2
        ok = rout.returncode == 0 and rbad == 0 and worst < 1e-4
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} two models kept loaded, switched with select(): greedy tokens as numpy's, "
              f"confidence (llama.CONF) within {worst:.1e}" + ("" if ok else "\n" + rout.stdout[-1500:] + rout.stderr[-1500:]))
        bad += check_variants(tmp, native, vocab, merges, ranks, eos, rng)
        bad += check_sentencepiece(tmp, native, rng)
        bad += check_utf8(tmp)
    print(f"{len(PROMPTS) * 2} prompts on 2 models, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)

NUMBER_PROMPTS = ["In 2026, 1234567 people paid $3.99 each!", "IT'S they'RE We'Ll", "line1\n\n  line2\r\n\tend  ",
                  "(hello) [world]... ¿qué? x²³", "a xyzzy b xyzzy2", "  \n\n", "தமிழ் 42"]

def check_variants(tmp, native, vocab, merges, ranks, eos, rng):
    """Other tokenizers of the Hugging Face layout: Qwen2's pattern (with a model that
    has query/key/value biases, as Qwen2 models do), Llama 3's pattern with
    ignore_merges and <|begin_of_text|> put first, and GPT-2's pattern after Digits
    (each digit apart), as SmolLM's tokenizer has it."""
    bad = 0
    bc = byte_chars()
    prompts = PROMPTS + NUMBER_PROMPTS
    pre = lambda rx: {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": rx}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}
    whole_word = "".join(bc[b] for b in " xyzzy".encode())   # only ignore_merges makes it one token
    v3 = dict(vocab)
    v3.setdefault(whole_word, len(v3))
    v3["<|begin_of_text|>"] = len(v3)
    variants = {
        "qwen2": (vocab, pre(QWEN_RX), {"type": "ByteLevel"}, False, ["qwen2"], [], SPECIAL),
        "llama3": (v3, pre(LLAMA3_RX), {"type": "TemplateProcessing", "single": [
            {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]},
            True, ["llama3"], [v3["<|begin_of_text|>"]], SPECIAL + ["<|begin_of_text|>"]),
        "digits": (vocab, {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": True},
                   {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}]}, None, False, ["digit", "gpt2"], [], SPECIAL),
    }
    lines = ["import llama", "var out = []"]
    qwen = None
    phi = None
    gemma = None
    for name, (voc, pre_tok, post, whole, steps, start, special) in variants.items():
        folder = tmp / ("tok_" + name)
        folder.mkdir()
        tk = {"version": "1.0", "added_tokens": [{"id": voc[t], "content": t, "special": True} for t in special],
              "pre_tokenizer": pre_tok, "post_processor": post,
              "model": {"type": "BPE", "vocab": voc, "merges": [f"{a} {b}" for a, b in merges], "ignore_merges": whole}}
        (folder / "tokenizer.json").write_text(json.dumps(tk, ensure_ascii=False), encoding="utf-8")
        lines.append(f'let t_{name} = llama.tokenizer("{folder}")')
        for p in prompts:
            lit = json.dumps(p, ensure_ascii=False)
            lines += [f"print(llama.encode(t_{name}, {lit}))"]
        if name == "qwen2":
            cfg, w = make_model(rng, len(voc), True, eos)
            for l in range(cfg["num_hidden_layers"]):
                for n, size in (("q", 32), ("k", 16), ("v", 16)):
                    w[f"model.layers.{l}.self_attn.{n}_proj.bias"] = rng.standard_normal(size).astype("float32") * 0.3
            cfg["architectures"] = ["Qwen2ForCausalLM"]
            # and Llama 3.1's rotary scaling, with an original context short enough that
            # these prompts reach every kind of pair (kept, blended, slowed)
            cfg["rope_scaling"] = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                   "original_max_position_embeddings": 64}
            qwen = (cfg, save_model(folder, cfg, w))
            lines.append(f'let m_qwen = llama.load("{folder}")')
            # Phi-3's layout: q, k and v in one matrix (qkv_proj), gate and up in another
            # (gate_up_proj); numpy runs the same weights unfused
            pcfg, pw = make_model(rng, len(voc), False, eos)
            pcfg["architectures"] = ["Phi3ForCausalLM"]
            fused = dict(pw)
            for l in range(pcfg["num_hidden_layers"]):
                a = f"model.layers.{l}."
                fused[a + "self_attn.qkv_proj.weight"] = np.concatenate(
                    [fused.pop(a + f"self_attn.{n}_proj.weight") for n in "qkv"])
                fused[a + "mlp.gate_up_proj.weight"] = np.concatenate(
                    [fused.pop(a + "mlp.gate_proj.weight"), fused.pop(a + "mlp.up_proj.weight")])
            (tmp / "phi3").mkdir()
            save_model(tmp / "phi3", pcfg, fused)
            phi = (pcfg, {k: (bf16(v).astype("uint32") << 16).view("<f4").reshape(v.shape) for k, v in pw.items()})
            lines.append(f'let m_phi = llama.load("{tmp / "phi3"}")')
            # Gemma 2's layout: norms as offsets from 1, scaled embeddings, GELU (tanh),
            # norms after attention and MLP too, queries scaled by query_pre_attn_scalar,
            # soft-capped attention and output scores (small caps, so they matter here)
            gcfg, gw = make_model(rng, len(voc), True, eos)
            gcfg.update({"architectures": ["Gemma2ForCausalLM"], "model_type": "gemma2", "head_dim": 16,
                         "query_pre_attn_scalar": 24, "attn_logit_softcapping": 2.0, "final_logit_softcapping": 3.0,
                         "hidden_activation": "gelu_pytorch_tanh"})
            grng = np.random.default_rng(17)
            for l in range(gcfg["num_hidden_layers"]):
                a = f"model.layers.{l}."
                gw[a + "self_attn.q_proj.weight"] = (grng.standard_normal((4 * 16, 32)) * 0.3).astype("float32")
                gw[a + "self_attn.k_proj.weight"] = (grng.standard_normal((2 * 16, 32)) * 0.3).astype("float32")
                gw[a + "self_attn.v_proj.weight"] = (grng.standard_normal((2 * 16, 32)) * 0.3).astype("float32")
                gw[a + "self_attn.o_proj.weight"] = (grng.standard_normal((32, 4 * 16)) * 0.3).astype("float32")
                for n in ("pre_feedforward_layernorm", "post_feedforward_layernorm"):
                    gw[a + n + ".weight"] = (grng.standard_normal(32) * 0.3).astype("float32")
                for n in ("input_layernorm", "post_attention_layernorm"):
                    gw[a + n + ".weight"] -= 1     # offsets from 1
            gw["model.norm.weight"] -= 1
            (tmp / "gemma2").mkdir()
            gemma = (gcfg, save_model(tmp / "gemma2", gcfg, gw))
            lines.append(f'let m_gemma = llama.load("{tmp / "gemma2"}")')
            for p in prompts[:4] + NUMBER_PROMPTS[:1]:
                lit = json.dumps(p, ensure_ascii=False)
                lines += ["out = []", f"for x in llama.next_scores(m_qwen, llama.encode(t_qwen2, {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))', f"print(llama.run(m_qwen, llama.encode(t_qwen2, {lit}), 6))"]
                lines += ["out = []", f"for x in llama.next_scores(m_phi, llama.encode(t_qwen2, {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))', f"print(llama.run(m_phi, llama.encode(t_qwen2, {lit}), 6))"]
                lines += ["out = []", f"for x in llama.next_scores(m_gemma, llama.encode(t_qwen2, {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))', f"print(llama.run(m_gemma, llama.encode(t_qwen2, {lit}), 6))"]
    prog = tmp / "tok_check.nn"
    prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
    runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
            "nunnc run": [str(NUNNC), "run", str(prog)]}
    if native:
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "tok_check")], check=True, capture_output=True)
        runs["native"] = [str(tmp / "tok_check")]
    outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=900) for k, c in runs.items()}
    outs = {k: r.stdout + r.stderr for k, r in outs.items()}
    for k, o in outs.items():
        if o != outs["interpreter"]:
            print(f"DIFFER: {k} prints something else than the interpreter (tokenizer variants)")
            bad += 1
    got = outs["interpreter"].splitlines()
    if len(got) != 3 * len(prompts) + 6 * 5:
        print("the tokenizer-variant program failed:\n" + outs["interpreter"][-3000:])
        return bad + 1
    at = 0
    for name, (voc, pre_tok, post, whole, steps, start, special) in variants.items():
        wrong = 0
        for p in prompts:
            ids = encode_steps(p, voc, ranks, steps, whole, start, special)
            if got[at] != str(ids):
                wrong += 1
                print(f"DIFF {name} {p!r}:\n  nunn:      {got[at]}\n  reference: {ids}")
            at += 1
        bad += wrong
        print(f"{'ok  ' if not wrong else 'DIFF'} tokenizer {name}: {len(prompts)} prompts, ids "
              f"{'as the reference' if not wrong else 'differ'}")
        if name == "qwen2":
            cfg, w = qwen
            for p in prompts[:4] + NUMBER_PROMPTS[:1]:
                ids = encode_steps(p, voc, ranks, steps)
                err = float(np.abs(np.array([float(x) for x in got[at].split()]) - forward(cfg, w, ids)).max())
                cont = greedy(cfg, w, ids, 6)
                ok = err < 1e-4 and got[at + 1] == str(cont)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} Qwen2-style model (q/k/v biases, Llama 3 rope scaling) {p!r}: scores within {err:.1e}, "
                      f"continues {got[at + 1]}" + ("" if ok else f" numpy: {cont}"))
                at += 2
                pcfg, pw = phi
                err = float(np.abs(np.array([float(x) for x in got[at].split()]) - forward(pcfg, pw, ids)).max())
                cont = greedy(pcfg, pw, ids, 6)
                ok = err < 1e-4 and got[at + 1] == str(cont)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} Phi-3-style model (fused qkv and gate_up) {p!r}: scores within {err:.1e}, "
                      f"continues {got[at + 1]}" + ("" if ok else f" numpy: {cont}"))
                at += 2
                gcfg, gw = gemma
                want = forward(gcfg, gw, ids)
                err = float(np.abs(np.array([float(x) for x in got[at].split()]) - want).max())
                cont = greedy(gcfg, gw, ids, 6)
                ok = err < 1e-4 and got[at + 1] == str(cont)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} Gemma 2-style model (soft caps, extra norms, GELU) {p!r}: scores within "
                      f"{err:.1e} (all within +-{np.abs(want).max():.2f} of the cap 3), continues {got[at + 1]}"
                      + ("" if ok else f" numpy: {cont}"))
                at += 2
    return bad

def nunn_text(s):
    """A Nunn expression for the text s (char(n) for control characters, quotes and
    backslashes: a literal has only the escapes \\n \\t \\r)."""
    parts, cur = [], ""
    for c in s:
        if ord(c) < 32 or c in '"\\':
            parts += [json.dumps(cur, ensure_ascii=False), f"char({ord(c)})"]
            cur = ""
        else:
            cur += c
    return " + ".join(parts + [json.dumps(cur, ensure_ascii=False)])

def check_utf8(tmp):
    """llama.from_utf8 (decoding token bytes) against Python's decode("utf-8",
    errors="replace") on random byte strings full of broken, overlong and surrogate
    sequences."""
    rng = random.Random(3)
    cases = []
    for _ in range(1500):
        pool = [rng.randint(0, 255) for _ in range(4)] + [0x80, 0xBF, 0xC0, 0xC2, 0xE0, 0xED, 0xEF, 0xF0, 0xF4,
                                                          0xF5, 0xFF, 0x9F, 0xA0, 0x8F, 0x90, 0x41]
        cases.append([rng.choice(pool) for _ in range(rng.randint(0, 8))])
    cases += [list(t.encode("utf-8")) for t in ["héllo", "தமிழ்", "😀x", "\uffff", "\U0010ffff", "\ud7ff"]]
    prog = tmp / "utf8_check.nn"
    prog.write_text("import llama\n" + "".join(f"print(llama.from_utf8({c}) == {nunn_text(bytes(c).decode('utf-8', errors='replace'))})\n"
                                                for c in cases), encoding="utf-8")
    bad = 0
    for how, cmd in {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py")], "nunnc run": [str(NUNNC), "run"]}.items():
        out = subprocess.run(cmd + [str(prog)], capture_output=True, text=True, timeout=600).stdout.split("\n")
        wrong = [cases[i] for i in range(len(cases)) if i >= len(out) or out[i] != "true"]
        bad += bool(wrong)
        print(f"{'ok  ' if not wrong else 'DIFF'} from_utf8 ({how}): {len(cases)} byte strings decoded as Python decodes them"
              + ("" if not wrong else f"; differ: {wrong[:5]}"))
    return bad

# ------------------------------------------------------------------ SentencePiece-style BPE

SP_SPECIAL = ["<unk>", "<s>", "</s>"]

def sp_pieces(seg, mode, prefix):
    t = seg.replace(" ", "\u2581")
    if prefix:
        t = "\u2581" + t
    if mode == "whole":
        return [t]
    return [x for x in re.split("(?=\u2581)", t) if x]

def bpe_parts(parts, ranks):
    parts = list(parts)
    while len(parts) > 1:
        found = [(ranks[(a, b)], i) for i, (a, b) in enumerate(zip(parts, parts[1:])) if (a, b) in ranks]
        if not found:
            break
        r, _ = min(found)
        a, b = next(m for m, k in ranks.items() if k == r)
        out, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(parts[i])
                i += 1
        parts = out
    return parts

def encode_sp(text, vocab, ranks, mode, prepend):
    """Llama 2 / TinyLlama tokenization: added tokens apart, then per text between them
    spaces as "▁" (and one before it: each text for "always", the very start for
    "first"), cut before each "▁" for mode "words", BPE over characters, a character
    not in the vocabulary as its bytes (<0xXX>); <s> first."""
    ids = [vocab["<s>"]]
    for k, seg in enumerate(re.split("(" + "|".join(re.escape(t) for t in SP_SPECIAL) + ")", text)):
        if k % 2 == 1:
            ids.append(vocab[seg])
            continue
        if not seg:
            continue
        for piece in sp_pieces(seg, mode, prepend == "always" or (prepend == "first" and k == 0)):
            parts = []
            for c in piece:
                parts += [c] if c in vocab else [f"<0x{b:02X}>" for b in c.encode("utf-8")]
            ids += [vocab[x] for x in bpe_parts(parts, ranks)]
    return ids

def decode_sp(ids, inv, strip=True):
    raw = b""
    for i in ids:
        t = inv[i]
        if re.fullmatch(r"<0x[0-9A-F]{2}>", t):
            raw += bytes([int(t[3:5], 16)])
        else:
            raw += t.replace("\u2581", " ").encode("utf-8")
    out = raw.decode("utf-8", errors="replace")
    return out[1:] if strip and out.startswith(" ") else out

def train_sp(text, merges):
    words = {}
    for w in sp_pieces(text.replace("\n", " "), "words", True):
        words[tuple(w)] = words.get(tuple(w), 0) + 1
    out = []
    for _ in range(merges):
        counts = {}
        for w, n in words.items():
            for p in zip(w, w[1:]):
                counts[p] = counts.get(p, 0) + n
        if not counts:
            break
        best = max(sorted(counts), key=lambda p: counts[p])
        out.append(best)
        new = {}
        for w, n in words.items():
            ws, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                    ws.append(w[i] + w[i + 1])
                    i += 2
                else:
                    ws.append(w[i])
                    i += 1
            new[tuple(ws)] = new.get(tuple(ws), 0) + n
        words = new
    return out

def check_sentencepiece(tmp, native, rng):
    """SentencePiece-style BPE as Llama 2, TinyLlama and Mistral publish it in
    tokenizer.json: the normalizer form (Prepend "▁" + Replace " " -> "▁", the whole text
    one piece) and the Metaspace form (cut before each "▁", "▁" only at the very start),
    byte fallback, <s> put first by the post-processor, a decoder that drops the first
    space; and a model using it through use()/complete_line()."""
    bad = 0
    merges = train_sp(CORPUS, 250)
    chars = sorted({c for c in CORPUS.replace("\n", " ").replace(" ", "\u2581")} - set("✓²³தமிழ்"))
    vocab = {t: i for i, t in enumerate(SP_SPECIAL)}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for c in chars:
        vocab.setdefault(c, len(vocab))
    merges = [m for m in merges if all(x in vocab or len(x) > 1 for x in m)]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    ranks = {m: i for i, m in enumerate(merges)}
    inv = {i: t for t, i in vocab.items()}
    prompts = PROMPTS[:6] + NUMBER_PROMPTS + ["Hi</s>there <s> x", "  two  spaces ✓ x²"]
    post = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                                                      {"Sequence": {"id": "A", "type_id": 0}}]}
    model = {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges], "byte_fallback": True,
             "fuse_unk": True, "unk_token": "<unk>"}
    decoder = {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
               {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]}
    gemma_decoder = {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                     {"type": "ByteFallback"}, {"type": "Fuse"}]}
    forms = {
        "sp_normalizer": ("whole", "always", {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u2581"}, {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}]},
            None, decoder),
        "sp_metaspace": ("words", "first", None, {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first",
                                                  "split": True}, decoder),
        # Gemma: spaces written "▁" but none put in front, and none dropped when decoding
        "sp_gemma": ("whole", "never", {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
                     {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
                     gemma_decoder),
    }
    lines = ["import llama", "var out = []"]
    for name, (mode, prepend, norm, pre, dec) in forms.items():
        folder = tmp / name
        folder.mkdir()
        tk = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in SP_SPECIAL],
              "normalizer": norm, "pre_tokenizer": pre, "post_processor": post, "decoder": dec, "model": model}
        (folder / "tokenizer.json").write_text(json.dumps(tk, ensure_ascii=False), encoding="utf-8")
        lines.append(f'let t_{name} = llama.tokenizer("{folder}")')
        for p in prompts:
            lit = json.dumps(p, ensure_ascii=False)
            lines += [f"print(llama.encode(t_{name}, {lit}))", f'print(replace(replace(llama.decode(t_{name}, llama.encode(t_{name}, {lit})), "\\n", "<NL>"), "\\r", "<CR>"))']
    # a model with the normalizer-form tokenizer, used as the service uses it
    folder = tmp / "sp_normalizer"
    cfg, w = make_model(rng, len(vocab), True, vocab["</s>"])
    w = save_model(folder, cfg, w)
    (folder / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{% for m in messages %}<|user|>...<|assistant|>{% endfor %}"}))
    lines.append(f'llama.use("{folder}")')
    for p in PROMPTS[:4]:
        lines.append(f"print(llama.complete_line({json.dumps(p, ensure_ascii=False)}, 10))")
    lines.append('print(llama.chat_model(), llama.chat_prompt("Be brief.", "Hi?") == "<|system|>\\nBe brief.</s>\\n<|user|>\\nHi?</s>\\n<|assistant|>\\n")')
    prog = tmp / "sp_check.nn"
    prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
    runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
            "nunnc run": [str(NUNNC), "run", str(prog)]}
    if native:
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "sp_check")], check=True, capture_output=True)
        runs["native"] = [str(tmp / "sp_check")]
    outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=900) for k, c in runs.items()}
    outs = {k: r.stdout + r.stderr for k, r in outs.items()}
    for k, o in outs.items():
        if o != outs["interpreter"]:
            print(f"DIFFER: {k} prints something else than the interpreter (SentencePiece)")
            bad += 1
    got = outs["interpreter"].split("\n")
    if len(got) < 4 * len(prompts) + 5:
        print("the SentencePiece program failed:\n" + outs["interpreter"][-3000:])
        return bad + 1
    at = 0
    for name, (mode, prepend, norm, pre, dec) in forms.items():
        wrong = 0
        for p in prompts:
            ids = encode_sp(p, vocab, ranks, mode, prepend)
            back = decode_sp(ids, inv, strip=dec is decoder).replace("\n", "<NL>").replace("\r", "<CR>")
            if got[at] != str(ids) or got[at + 1] != back:
                wrong += 1
                print(f"DIFF {name} {p!r}:\n  nunn:      {got[at]} {got[at + 1]!r}\n  reference: {ids} {decode_sp(ids, inv)!r}")
            at += 2
        bad += wrong
        print(f"{'ok  ' if not wrong else 'DIFF'} tokenizer {name}: {len(prompts)} prompts, ids and decoded text "
              f"{'as the reference' if not wrong else 'differ'}")
    newline = {vocab["<0x0A>"]}
    for p in PROMPTS[:4]:
        ids, cont = encode_sp(p, vocab, ranks, "whole", "always"), []
        for _ in range(10):
            nxt = int(np.argmax(forward(cfg, w, ids + cont)))
            cont.append(nxt)
            if nxt == vocab["</s>"] or nxt in newline:
                break
        kept = [i for i in cont if i != vocab["</s>"]]
        want = decode_sp(kept, inv, strip=False).split("\n")[0]
        ok = got[at] == want
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} SentencePiece model complete_line {p!r}: {got[at]!r}" + ("" if ok else f" numpy: {want!r}"))
        at += 1
    ok = got[at] == "true true"
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} chat form from tokenizer_config.json's template (Zephyr): {got[at]}")
    return bad

if __name__ == "__main__":
    main()
