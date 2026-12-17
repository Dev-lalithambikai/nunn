#!/usr/bin/env python3
"""MiniMind's PyTorch checkpoints run by aios/ai/llama.nn (model.pth in a model's folder,
decision 136), against numpy.

MiniMind publishes its weights as .pth files (torch.save of a state_dict, written here
with the stand-in torch of tests/compare_pth.py, so the bytes are pickle's own):

- "old": the names of MiniMind's model.py before its 2025 rewrite (tok_embeddings,
  layers.N.attention.wq/wk/wv/wo, attention_norm, ffn_norm, feed_forward.w1/w2/w3, norm,
  output), output tied to tok_embeddings (one tensor under two names), f32. The
  reference is that model.py's forward pass written out here in numpy: rotary positions
  on pairs (2i, 2i+1) as complex numbers (torch.view_as_complex), x + attention, then
  + w2(silu(w1 x) * w3 x). The same weights saved as model.safetensors in Hugging Face's
  layout (names mapped, query and key rows permuted as Hugging Face's Llama conversion
  does) must give exactly the same scores, at full width and in 8 and 4 bits.
- "new": Hugging Face's names (MiniMind's model after the rewrite, and MiniMind-3's
  .pth files), f16 as MiniMind's training scripts save them, lm_head a second tensor of
  the embedding's storage (as state_dict() gives tied weights). The reference is
  tests/compare_llama.py's (transformers' Llama formulas).

For each prompt: the token ids, the next-token scores (to 1e-4) and the greedy
continuation. The interpreter, `nunnc run` and (with --native) a native build must
print the same.

    python3 tests/compare_minimind.py [--native]
"""
import collections, json, pathlib, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as ref  # noqa: E402
import compare_pth as pth  # noqa: E402  (installs the stand-in torch modules)

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["The Sun is a star.", "Water boils at 100 degrees", "தமிழ் is old",
           "<|im_start|>user\nWhen does water boil?<|im_end|>\n<|im_start|>assistant\n"]
N = 10
D, H, KV, L, FF = 32, 4, 2, 2, 64
HD = D // H


def bf16_round(a):
    return (ref.bf16(a).astype("uint32") << 16).view("<f4").reshape(a.shape)


def minimind_forward(cfg, w, ids):
    """The scores after the last id as MiniMind's model.py (MiniMindLM, 2025-02) computes
    them, in float64."""
    T, eps = len(ids), cfg["rms_norm_eps"]
    freqs = 1.0 / (cfg["rope_theta"] ** (np.arange(0, HD, 2)[: HD // 2] / HD))
    pos = np.exp(1j * np.outer(np.arange(T), freqs))                      # pos_cis [T, hd/2]
    rms = lambda x, g: g * (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps))

    def rope(x):                                                          # x [T, heads, hd]
        c = x.reshape(T, x.shape[1], HD // 2, 2)
        z = (c[..., 0] + 1j * c[..., 1]) * pos[:, None, :]
        return np.stack([z.real, z.imag], -1).reshape(x.shape)
    g = {k: v.astype("float64") for k, v in w.items()}
    h = g["tok_embeddings.weight"][ids]
    for l in range(L):
        p = f"layers.{l}."
        a = rms(h, g[p + "attention_norm.weight"])
        q = rope((a @ g[p + "attention.wq.weight"].T).reshape(T, H, HD))
        k = rope((a @ g[p + "attention.wk.weight"].T).reshape(T, KV, HD))
        v = (a @ g[p + "attention.wv.weight"].T).reshape(T, KV, HD)
        k, v = np.repeat(k, H // KV, 1), np.repeat(v, H // KV, 1)       # repeat_kv
        s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(HD) + np.triu(np.full((T, T), -np.inf), 1)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("htu,uhd->thd", s, v).reshape(T, H * HD)
        h = h + o @ g[p + "attention.wo.weight"].T
        b = rms(h, g[p + "ffn_norm.weight"])
        x1 = b @ g[p + "feed_forward.w1.weight"].T
        h = h + ((x1 / (1 + np.exp(-x1))) * (b @ g[p + "feed_forward.w3.weight"].T)) @ g[p + "feed_forward.w2.weight"].T
    return g["output.weight"] @ rms(h[-1], g["norm.weight"])


def greedy(fwd, cfg, w, ids, n, eos):
    ids, out = list(ids), []
    for _ in range(n):
        nxt = int(np.argmax(fwd(cfg, w, ids)))
        out.append(nxt)
        ids.append(nxt)
        if nxt == eos:
            break
    return out


def to_hf(old, heads=H, kv_heads=KV, hd=HD):
    """The old names' weights in Hugging Face's layout: names mapped, and each head's query
    and key rows from pairs (2i, 2i+1) to halves (i, hd/2 + i), as Hugging Face's
    convert_llama_weights_to_hf.py permutes Meta's Llama weights (check_real_model.py
    uses it for a real MiniMind checkpoint)."""
    perm = lambda m, n: m.reshape(n, hd // 2, 2, -1).transpose(0, 2, 1, 3).reshape(m.shape)
    names = {"tok_embeddings.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
             "output.weight": "lm_head.weight"}
    parts = {"attention.wq": "self_attn.q_proj", "attention.wk": "self_attn.k_proj", "attention.wv": "self_attn.v_proj",
             "attention.wo": "self_attn.o_proj", "attention_norm": "input_layernorm",
             "ffn_norm": "post_attention_layernorm", "feed_forward.w1": "mlp.gate_proj",
             "feed_forward.w2": "mlp.down_proj", "feed_forward.w3": "mlp.up_proj"}
    out = {}
    for k, v in old.items():
        if k in names:
            out[names[k]] = v
            continue
        _, l, rest = k.split(".", 2)
        part = rest.rsplit(".", 1)[0]
        if part == "attention.wq":
            v = perm(v, heads)
        elif part == "attention.wk":
            v = perm(v, kv_heads)
        out[f"model.layers.{l}.{parts[part]}.weight"] = v
    return out


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(136)
    bc = ref.byte_chars()
    merges = ref.train_bpe(ref.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    ranks = {m: i for i, m in enumerate(merges)}
    for t in ref.SPECIAL:
        vocab[t] = len(vocab)
    V, eos = len(vocab), vocab["<|im_end|>"]
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in ref.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    # config.json as MiniMind's Hugging Face-format repositories give it (no
    # tie_word_embeddings: the checkpoints hold lm_head / output themselves)
    cfg = {"architectures": ["MiniMindForCausalLM"], "model_type": "minimind", "hidden_size": D,
           "intermediate_size": FF, "num_attention_heads": H, "num_key_value_heads": KV, "num_hidden_layers": L,
           "rms_norm_eps": 1e-5, "rope_theta": 1e6, "vocab_size": V, "eos_token_id": eos, "bos_token_id": vocab["<|im_start|>"],
           "max_position_embeddings": 256, "hidden_act": "silu"}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        def folder(name, files):
            f = tmp / name
            f.mkdir()
            (f / "config.json").write_text(json.dumps(cfg, indent=2))
            (f / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
            files(f)
            return f
        # the old layout, f32 holding BF16 values (so the safetensors copy is exact)
        r = lambda *s: bf16_round(rng.standard_normal(s).astype("float32") * 0.3)
        old = {"tok_embeddings.weight": r(V, D)}
        for l in range(L):
            p = f"layers.{l}."
            old.update({p + "attention.wq.weight": r(H * HD, D), p + "attention.wk.weight": r(KV * HD, D),
                        p + "attention.wv.weight": r(KV * HD, D), p + "attention.wo.weight": r(D, H * HD),
                        p + "attention_norm.weight": bf16_round(1 + r(D) * 0.3),
                        p + "ffn_norm.weight": bf16_round(1 + r(D) * 0.3),
                        p + "feed_forward.w1.weight": r(FF, D), p + "feed_forward.w2.weight": r(D, FF),
                        p + "feed_forward.w3.weight": r(FF, D)})
        old["norm.weight"] = bf16_round(1 + r(D) * 0.3)
        old["output.weight"] = old["tok_embeddings.weight"]

        def save_old(f):
            sd, ts = collections.OrderedDict(), {}
            for i, (k, v) in enumerate(old.items()):
                if k == "output.weight":
                    sd[k] = ts["tok_embeddings.weight"]      # the same tensor: pickled once, then by memo
                    continue
                ts[k] = pth.T(pth.Storage("FloatStorage", str(i), v.ravel()), 0, v.shape)
                sd[k] = ts[k]
            pth.save(f / "model.pth", sd)
        f_old = folder("old", save_old)
        f_st = folder("old_st", lambda f: ref.save_file(f / "model.safetensors", to_hf(old)))
        # the new layout, f16, lm_head a second tensor of the embedding's storage
        r16 = lambda *s: (rng.standard_normal(s) * 0.3).astype("<f2").astype("float32")
        new = {"model.embed_tokens.weight": r16(V, D)}
        for l in range(L):
            p = f"model.layers.{l}."
            new.update({p + "self_attn.q_proj.weight": r16(H * HD, D), p + "self_attn.k_proj.weight": r16(KV * HD, D),
                        p + "self_attn.v_proj.weight": r16(KV * HD, D), p + "self_attn.o_proj.weight": r16(D, H * HD),
                        p + "input_layernorm.weight": (1 + r16(D) * 0.3).astype("<f2").astype("float32"),
                        p + "post_attention_layernorm.weight": (1 + r16(D) * 0.3).astype("<f2").astype("float32"),
                        p + "mlp.gate_proj.weight": r16(FF, D), p + "mlp.up_proj.weight": r16(FF, D),
                        p + "mlp.down_proj.weight": r16(D, FF)})
        new["model.norm.weight"] = (1 + r16(D) * 0.3).astype("<f2").astype("float32")
        new["lm_head.weight"] = new["model.embed_tokens.weight"]

        def save_new(f):
            sd = collections.OrderedDict()
            emb = pth.Storage("HalfStorage", "0", new["model.embed_tokens.weight"].ravel())
            for i, (k, v) in enumerate(new.items()):
                st = emb if k in ("model.embed_tokens.weight", "lm_head.weight") else pth.Storage("HalfStorage", str(i + 1), v.ravel())
                sd[k] = pth.T(st, 0, v.shape)
            pth.save(f / "model.pth", sd)
        f_new = folder("new", save_new)
        for m in ("llama.nn", "checked.nn"):
            (tmp / m).write_text((ROOT / "aios" / "ai" / m).read_text(encoding="utf-8"), encoding="utf-8")
        scores = lambda m, t, lit: ["out = []", f"for x in llama.next_scores({m}, llama.encode({t}, {lit})) {{ push(out, text(x)) }}",
                                    'print(join(out, " "))']
        lines = ["import llama", "var out = []"]
        for name, f in (("old", f_old), ("new", f_new)):
            lines += [f'let m_{name} = llama.load("{f}")', f'let t_{name} = llama.tokenizer("{f}")']
            for p in PROMPTS:
                lit = json.dumps(p, ensure_ascii=False)
                lines += [f"print(llama.encode(t_{name}, {lit}))", f"print(llama.run(m_{name}, llama.encode(t_{name}, {lit}), {N}))"]
                lines += scores(f"m_{name}", f"t_{name}", lit)
        # the old checkpoint and its Hugging Face-layout copy: the same scores, also in 8 and 4 bits
        for bits in (0, 8, 4):
            for name, f in (("pth", f_old), ("st", f_st)):
                lines.append(f'let q{bits}_{name} = llama.load_bits("{f}", {bits})')
                for p in PROMPTS:
                    lines += scores(f"q{bits}_{name}", "t_old", json.dumps(p, ensure_ascii=False))
        prog = tmp / "minimind_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "minimind_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=900) for k, c in runs.items()}
        outs = {k: o.stdout + o.stderr for k, o in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                first = next(i for i, (x, y) in enumerate(zip(o.splitlines() + [""], outs["interpreter"].splitlines() + [""]))
                             if x != y)
                print(f"DIFFER: {k} prints something else than the interpreter, from line {first + 1}:\n"
                      f"  {k}: {o.splitlines()[first:first + 2]}\n  interpreter: {outs['interpreter'].splitlines()[first:first + 2]}")
                bad += 1
        got = outs["interpreter"].splitlines()
        if len(got) != 2 * 3 * len(PROMPTS) + 6 * len(PROMPTS):
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        at = 0
        for name, fwd, w in (("old", minimind_forward, old), ("new", ref.forward, new)):
            for p in PROMPTS:
                ids = ref.encode(p, vocab, ranks)
                cont = greedy(fwd, cfg, w, ids, N, eos)
                err = float(np.abs(np.array([float(x) for x in got[at + 2].split()]) - fwd(cfg, w, ids)).max())
                checks = [got[at] == str(ids), got[at + 1] == str(cont), err < 1e-4]
                ok = all(checks)
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {name} layout {p[:24]!r}: {len(ids)} tokens, continues {cont[:5]}..., "
                      f"scores within {err:.1e}" + ("" if ok else f"  {checks} {got[at:at + 2]}"))
                at += 3
        for bits in (0, 8, 4):
            a, b = got[at:at + len(PROMPTS)], got[at + len(PROMPTS):at + 2 * len(PROMPTS)]
            ok = a == b
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} old layout {bits or 'full'}{' bits' if bits else ' width'}: model.pth gives "
                  f"exactly the scores of its Hugging Face-layout model.safetensors")
            at += 2 * len(PROMPTS)
    print("compare_minimind:", "all agree" if not bad else f"{bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
