#!/usr/bin/env python3
"""Mixture-of-experts models (Qwen3-MoE: MiniMind-3-MoE, Qwen3-30B-A3B; decision 116) in
aios/ai/llama.nn against numpy.

Two random models in the Hugging Face layout of Qwen3MoeForCausalLM (each MoE layer's
router mlp.gate and experts mlp.experts.N.{gate,up,down}_proj):
  - MiniMind-3-MoE's choices: 4 experts, each token through 1 (top-1), router weight kept
    as the softmax gives it (norm_topk_prob false), no shared expert, every layer MoE;
  - Qwen3-30B-A3B's choices, smaller: 6 experts, top 2, weights renormalised to add up to
    1, and a dense first layer (mlp_only_layers) beside the MoE ones.
compare_qwen3.check holds each prompt's scores (within 1e-4), greedy text and 8-bit scores
(numpy with the same per-row quantization) against compare_llama.forward, whose moe() follows transformers' Qwen3MoeSparseMoeBlock,
and needs a prompt sent through the layers 3 rows at a time to give the same bits, and
the model with each expert in a file of its own (llama.split_experts), run with 1 expert
kept in memory (expert offload), to give the same bits too. Last, a Qwen3-MoE model in
llama.cpp's GGUF layout (qwen3moe: stacked experts) gives numpy's scores (decision 126).

    python3 tests/compare_moe.py [--native]
"""
import hashlib, json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_qwen3 as q3


def moe_maker(E, k, norm, dense_layers, ff=32):
    def make(rng, V, eos):
        cfg, w = q3.make(rng, V, eos)
        cfg.update({"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "num_experts": E,
                    "num_experts_per_tok": k, "norm_topk_prob": norm, "moe_intermediate_size": ff,
                    "decoder_sparse_step": 1, "mlp_only_layers": dense_layers})
        d = cfg["hidden_size"]
        r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
        for l in range(cfg["num_hidden_layers"]):
            if l in dense_layers:
                continue
            p = f"model.layers.{l}.mlp."
            for part in ("gate_proj", "up_proj", "down_proj"):
                del w[p + part + ".weight"]
            w[p + "gate.weight"] = r(E, d) * 3   # a router that prefers clearly
            for e in range(E):
                w[f"{p}experts.{e}.gate_proj.weight"] = r(ff, d)
                w[f"{p}experts.{e}.up_proj.weight"] = r(ff, d)
                w[f"{p}experts.{e}.down_proj.weight"] = r(d, ff)
        return cfg, w
    return make


def main():
    native = "--native" in sys.argv
    bad = 0
    for label, make, seed in [("a MiniMind-3-MoE-shaped model (4 experts, top-1)", moe_maker(4, 1, False, []), 41),
                              ("a Qwen3-MoE model (6 experts, top-2, renormalised, dense first layer)",
                               moe_maker(6, 2, True, [0]), 43)]:
        b, _ = q3.check(make, label, native, seed, split=True)
        bad += b
    bad += tampered_expert()
    bad += gguf_moe(native)
    sys.exit(1 if bad else 0)


def save_gguf_moe(path, cfg, w, vocab, merges):
    """A Qwen3-MoE model as llama.cpp's converter writes it (arch qwen3moe, F32 tensors):
    each layer's experts stacked in one tensor of three sizes, the router ffn_gate_inp,
    each head's q and k norms; settings and tokenizer in the metadata."""
    import struct
    cl = q3.cl
    names = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    parts = {"input_layernorm.weight": "attn_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
             "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
             "self_attn.o_proj.weight": "attn_output.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
             "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
             "mlp.gate.weight": "ffn_gate_inp.weight"}
    tensors = []
    for k, v in w.items():
        if ".mlp.experts." in k:
            continue
        if k in names:
            g = names[k]
        else:
            l, part = k[len("model.layers."):].split(".", 1)
            g = f"blk.{l}.{parts[part]}"
        tensors.append((g, np.ascontiguousarray(v, dtype="<f4")))
    E = cfg["num_experts"]
    for l in range(cfg["num_hidden_layers"]):
        for hf, gg in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
            stack = np.stack([w[f"model.layers.{l}.mlp.experts.{e}.{hf}.weight"] for e in range(E)])
            tensors.append((f"blk.{l}.{gg}.weight", np.ascontiguousarray(stack, dtype="<f4")))
    toks = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    u = lambda x: struct.pack("<I", x)
    a = "qwen3moe."
    kv = [("general.architecture", 8, cl.gguf_str("qwen3moe")),
          (a + "block_count", 4, u(cfg["num_hidden_layers"])), (a + "embedding_length", 4, u(cfg["hidden_size"])),
          (a + "attention.head_count", 4, u(cfg["num_attention_heads"])),
          (a + "attention.head_count_kv", 4, u(cfg["num_key_value_heads"])),
          (a + "attention.key_length", 4, u(cfg["head_dim"])), (a + "attention.value_length", 4, u(cfg["head_dim"])),
          (a + "attention.layer_norm_rms_epsilon", 6, struct.pack("<f", cfg["rms_norm_eps"])),
          (a + "rope.freq_base", 6, struct.pack("<f", cfg["rope_theta"])),
          (a + "expert_count", 4, u(E)), (a + "expert_used_count", 4, u(cfg["num_experts_per_tok"])),
          (a + "expert_feed_forward_length", 4, u(cfg["moe_intermediate_size"])),
          ("tokenizer.ggml.model", 8, cl.gguf_str("gpt2")),
          ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(toks)) + b"".join(cl.gguf_str(t) for t in toks)),
          ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(toks))
           + b"".join(struct.pack("<i", 3 if t in cl.SPECIAL else 1) for t in toks)),
          ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(cl.gguf_str(f"{x} {y}") for x, y in merges)),
          ("tokenizer.ggml.eos_token_id", 4, u(cfg["eos_token_id"]))]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, b in kv:
        out += cl.gguf_str(k) + struct.pack("<I", t) + b
    blobs, at = [], 0
    for g, v in tensors:
        out += cl.gguf_str(g) + struct.pack("<I", v.ndim) + b"".join(struct.pack("<Q", d) for d in reversed(v.shape))
        out += struct.pack("<IQ", 0, at)
        raw = v.tobytes()
        raw += b"\0" * (-len(raw) % 32)
        blobs.append(raw)
        at += len(raw)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + b"".join(blobs))


def gguf_moe(native):
    """A Qwen3-MoE model (6 experts, top 2, renormalised, every layer MoE) in llama.cpp's
    GGUF layout (decision 126): llama.load_gguf() splits each layer's stacked experts
    into their matrices; the scores after each prompt = compare_llama.forward on the
    Hugging Face weights (within 1e-4), in the interpreter, nunnc run (and native); in 8
    bits the greedy next token is numpy's too."""
    cl = q3.cl
    rng = np.random.default_rng(47)
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(cl.byte_chars())}
    for x, y in merges:
        vocab.setdefault(x + y, len(vocab))
    eos = len(vocab)
    for t in cl.SPECIAL:
        vocab[t] = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    cfg, w = moe_maker(6, 2, True, [])(rng, len(vocab), eos)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((cl.ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        save_gguf_moe(tmp / "moe.gguf", cfg, w, vocab, merges)
        prompts = cl.PROMPTS[:3]
        lines = ["import llama", f'let both = llama.load_gguf("{tmp / "moe.gguf"}", 0)', "let m = both[0]", "let t = both[1]",
                 f'let eight = llama.load_gguf("{tmp / "moe.gguf"}", 8)[0]', "var out = []"]
        for p in prompts:
            lit = json.dumps(p, ensure_ascii=False)
            lines += [f"print(llama.encode(t, {lit}))", "out = []",
                      f"for x in llama.next_scores(m, llama.encode(t, {lit})) {{ push(out, text(x)) }}", 'print(join(out, " "))',
                      f"print(argmax(llama.next_scores(eight, llama.encode(t, {lit}))))"]
        prog = tmp / "gguf_moe.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(cl.ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(q3.NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "gguf_moe"
            subprocess.run([str(q3.NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                bad += 1
                print(f"DIFF: {k} prints otherwise than the interpreter:\n{o[-1500:]}")
        got = outs["interpreter"].splitlines()
        if len(got) != 3 * len(prompts):
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            return bad + 1
        for i, p in enumerate(prompts):
            ids = cl.encode(p, vocab, ranks)
            want = cl.forward(cfg, w, ids)
            mine = np.array([float(x) for x in got[3 * i + 1].split()])
            err = float(np.abs(mine - want).max() / max(1.0, np.abs(want).max()))
            near = np.sort(want)[-2:]
            eight_ok = int(got[3 * i + 2]) == int(np.argmax(want)) or near[1] - near[0] < 0.05 * max(1.0, abs(near[1]))
            ok = got[3 * i] == str(ids) and err < 1e-4 and eight_ok
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} GGUF qwen3moe {p[:30]!r}: scores within {err:.1e} of numpy's, "
                  f"8-bit greedy {'the same' if eight_ok else 'differs'}")
    return bad


def tampered_expert():
    """An expert file is read only as it was signed: with the hashes the service gives
    checked.nn after the signature check, an expert file changed afterwards is refused
    when a token is first routed to it (the run stops; nothing of it is used)."""
    cl = q3.cl
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((cl.ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "m").mkdir()
        (tmp / "s").mkdir()
        vocab = {c: i for i, c in enumerate(cl.byte_chars())}
        cfg, w = moe_maker(4, 1, False, [])(np.random.default_rng(5), len(vocab), 0)
        cl.save_model(tmp / "m", cfg, w)
        tok = {"version": "1.0", "added_tokens": [], "pre_tokenizer": {"type": "ByteLevel"},
               "model": {"type": "BPE", "vocab": vocab, "merges": []}}
        (tmp / "m" / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
        split = tmp / "split.nn"
        split.write_text(f'import llama\nprint(llama.split_experts("{tmp / "m"}", "{tmp / "s"}"))\n', encoding="utf-8")
        subprocess.run([str(q3.NUNNC), "run", str(split)], check=True, capture_output=True)
        hashes = {str(f): hashlib.sha512(f.read_bytes()).hexdigest() for f in sorted((tmp / "s").iterdir())}
        prog = tmp / "run.nn"
        prog.write_text("import llama\nimport checked\n" + f"checked.expect(from_json({json.dumps(json.dumps(hashes))}))\n"
                        f'let m = llama.load("{tmp / "s"}")\nprint(llama.next_scores(m, [1, 2, 3])[0])\n', encoding="utf-8")
        before = subprocess.run([str(q3.NUNNC), "run", str(prog)], capture_output=True, text=True)
        f = tmp / "s" / "expert-0-0.safetensors"
        data = bytearray(f.read_bytes())
        data[-1] ^= 1
        f.write_bytes(bytes(data))
        after = {k: subprocess.run(c + [str(prog)], capture_output=True, text=True)
                 for k, c in {"interpreter": [sys.executable, str(cl.ROOT / "interpreter" / "nunn.py")],
                              "nunnc run": [str(q3.NUNNC), "run"]}.items()}
        ok = before.returncode == 0 and all(r.returncode != 0 and "SHA-512" in r.stderr + r.stdout for r in after.values())
        print(f"{'ok  ' if ok else 'DIFF'} a signed expert file changed after the check is refused when first routed "
              f"({before.returncode}, {[r.returncode for r in after.values()]})")
        if not ok:
            print(before.stderr[-500:], [r.stderr[-500:] + r.stdout[-300:] for r in after.values()])
        return 0 if ok else 1


if __name__ == "__main__":
    main()
