#!/usr/bin/env python3
"""Qwen3-family models (Qwen3ForCausalLM: Qwen3-0.6B and MiniMind-3, decision 114) in
aios/ai/llama.nn against numpy.

Random models in the Hugging Face layout with what Qwen3 adds to the Llama layout: each
head's query and key normalised (RMSNorm, q_norm and k_norm) before the rotation, and a
head_dim set apart from hidden_size / heads (MiniMind-3: 768 wide, 8 heads of 96, 4
key/value heads; here 48 wide, 4 heads of 16, 2 key/value heads), tied embeddings, F16
weights as MiniMind-3 publishes them. Each
prompt's last scores must be numpy's within 1e-4 and its greedy continuation the same, as
published (f32) and with 8-bit matrices (llama.load_bits) within 1e-4 of numpy with the
same per-row quantization; interpreter, `nunnc run` and (with --native) a native build print the same.

    python3 tests/compare_qwen3.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl

ROOT = cl.ROOT
NUNNC = cl.NUNNC
N = 10
PROMPTS = ["The Sun is a star.", "Water boils at 100 degrees", "x²+y = 3.14 ✓", "தமிழ் is old"]


def make(rng, V, eos):
    d, H, KV, L, ff, hd = 48, 4, 2, 3, 64, 16
    cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": d, "intermediate_size": ff,
           "num_attention_heads": H, "num_key_value_heads": KV, "head_dim": hd, "num_hidden_layers": L,
           "rms_norm_eps": 1e-6, "rope_theta": 1e6, "vocab_size": V, "tie_word_embeddings": True,
           "eos_token_id": eos, "max_position_embeddings": 32768, "torch_dtype": "float16"}
    r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
    w = {"model.embed_tokens.weight": r(V, d)}
    for l in range(L):
        p = f"model.layers.{l}."
        w[p + "input_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "self_attn.q_proj.weight"] = r(H * hd, d)
        w[p + "self_attn.k_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.v_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.o_proj.weight"] = r(d, H * hd)
        w[p + "self_attn.q_norm.weight"] = 1 + r(hd) * 0.5
        w[p + "self_attn.k_norm.weight"] = 1 + r(hd) * 0.5
        # one rotation pair of key channels far larger than the rest, as Qwen3's are
        # (what keys scaled by channel are for, decision 143)
        w[p + "self_attn.k_norm.weight"][[3, 3 + hd // 2]] *= 24
        w[p + "post_attention_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "mlp.gate_proj.weight"] = r(ff, d)
        w[p + "mlp.up_proj.weight"] = r(ff, d)
        w[p + "mlp.down_proj.weight"] = r(d, ff)
    w["model.norm.weight"] = 1 + r(d) * 0.3
    return cfg, w


def main():
    native = "--native" in sys.argv
    bad, ways = check(make, "a Qwen3-shaped model", native, 31, kv=True)
    sys.exit(1 if bad else 0)


def check(make, label, native, seed, split=False, kv=False):
    """make(rng, vocab size, eos) -> (config.json, weights): the model is saved in the
    Hugging Face layout and run by the interpreter, nunnc run and (native) a native build;
    each prompt's scores and greedy text are held against compare_llama.forward, and the
    scores with the prompt sent through the layers 3 rows at a time (prefill_chunk) must
    be the same to the last bit. With split, the model is also copied with each expert in a
    file of its own (llama.split_experts) and run reading experts as they are routed,
    keeping 1 in memory (expert_cache): the same bits again. With kv, the scores with 8/8
    and 4/4-bit key/value caches (keys scaled by channel, decision 143) must be numpy's
    with the same rounding. Prints a line a prompt and gives (differ, ways)."""
    rng = np.random.default_rng(seed)
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    added = cl.SPECIAL + ["<tool_call>", "</tool_call>", "<think>", "</think>"]
    for t in added:
        vocab[t] = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": t in cl.SPECIAL} for t in added],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "m").mkdir()
        cfg, w = make(rng, len(vocab), eos)
        # the values the file holds: F16 as MiniMind-3 publishes them (llama.nn computes
        # them in f32 as numpy does), BF16 for the others
        w = cl.save_model(tmp / "m", cfg, w, f16=cfg.get("torch_dtype") == "float16")
        (tmp / "m" / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", f'let m = llama.load("{tmp / "m"}")', f'let e = llama.load_bits("{tmp / "m"}", 8)',
                 f'let tok = llama.tokenizer("{tmp / "m"}")', "var out = []"]
        per = 5
        if split:
            per = 6
            (tmp / "s").mkdir()
            lines += [f'print(llama.split_experts("{tmp / "m"}", "{tmp / "s"}"))',
                      f'let sp = llama.load("{tmp / "s"}")', "llama.expert_cache(1)"]
        if kv:
            per += 2
        for p in PROMPTS:
            lit = json.dumps(p, ensure_ascii=False)
            lines += [f"let ids_{len(lines)} = llama.encode(tok, {lit})"]
            v = lines[-1].split()[1]
            lines += [f"print({v})", "out = []", f"for x in llama.next_scores(m, {v}) {{ push(out, text(x)) }}",
                      'print(join(out, " "))', f"print(llama.run(m, {v}, {N}))",
                      "out = []", f"for x in llama.next_scores(e, {v}) {{ push(out, text(x)) }}", 'print(join(out, " "))',
                      "llama.prefill_chunk(3)", "out = []", f"for x in llama.next_scores(m, {v}) {{ push(out, text(x)) }}",
                      'print(join(out, " "))', "llama.prefill_chunk(256)"]
            if split:
                lines += ["out = []", f"for x in llama.next_scores(sp, {v}) {{ push(out, text(x)) }}", 'print(join(out, " "))']
            if kv:
                for kb, vb in ((8, 8), (4, 4)):
                    lines += [f"llama.kv_bits({kb}, {vb})", "out = []", f"for x in llama.next_scores(m, {v}) {{ push(out, text(x)) }}",
                              'print(join(out, " "))']
                lines += ["llama.kv_bits(0, 0)"]
        if split:
            lines += ['print(llama.expert_stats()["reads"])']
        # a chat model with <tool_call>: agents may ask it for tool calls, and a turn does
        # not end at the call's tokens (decision 120)
        lines += [f'llama.use("{tmp / "m"}")', "print(llama.tool_calls(), keys(llama.turn_stops()))",
                  'print(find(llama.chat_prompt("", "Hi"), "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n") >= 0)']
        prog = tmp / "qwen3_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "qwen3_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        for k, r in outs.items():
            if r.returncode != 0:
                print(f"{k}: failed\n{r.stdout[-1000:]}{r.stderr[-2000:]}")
                sys.exit(1)
            if r.stdout != outs["interpreter"].stdout:
                print(f"DIFFER: {k} prints something else than the interpreter")
                bad += 1
        got = outs["interpreter"].stdout.splitlines()
        # a model that thinks (it has <think>) is asked with thinking off (decision 146)
        ok = got[-1] == "true"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} a thinking model is asked with an empty thought first")
        got = got[:-1]
        want_stops = f"true {[vocab[t] for t in cl.SPECIAL]}"
        ok = got[-1] == want_stops
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} tool calls: <tool_call> found, turns stop only at the other added (not <think>) "
              f"tokens ({got[-1]}{'' if ok else ', want ' + want_stops})")
        got = got[:-1]
        if split:
            experts = sum(1 for k in w if k.endswith("experts.0.gate_proj.weight")) * cfg["num_experts"]
            reads = int(got[-1])
            ok = got[0] == str(experts) and reads >= experts
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} experts split into {got[0]} files (want {experts}), "
                  f"{reads} expert reads with 1 kept in memory")
            got = got[1:-1]
        for i, p in enumerate(PROMPTS):
            ids = cl.encode(p, vocab, ranks)
            g = got[per * i:per * i + per]
            want = cl.forward(cfg, w, ids)
            s = np.array([float(x) for x in g[1].split()])
            s8 = np.array([float(x) for x in g[3].split()])
            scale = max(1.0, np.abs(want).max())
            # 8-bit matrices: numpy with the same per-row quantization (compare_llama's)
            want8 = cl.forward(cfg, {k: cl.quantize_rows(v) if v.ndim >= 2 else v for k, v in w.items()}, ids)
            err, err8 = np.abs(s - want).max() / scale, np.abs(s8 - want8).max() / scale
            cont = cl.greedy(cfg, w, ids, N)
            ok = g[0] == str(ids) and err < 1e-4 and g[2] == str(cont) and err8 < 1e-4 and g[4] == g[1] and (not split or g[5] == g[1])
            kv_note = ""
            if kv:
                for j, (kb, vb) in enumerate(((8, 8), (4, 4))):
                    sk = np.array([float(x) for x in g[per - 2 + j].split()])
                    e = cl.nudged(lambda: cl.forward(cfg, w, ids, (kb, vb, 0, 1)), lambda x: np.abs(sk - x).max() / scale)
                    moved = np.abs(sk - want).max() / scale
                    plain = np.abs(cl.forward(cfg, w, ids, (kb, vb, 0, 1, "none")) - want).max() / scale
                    ok = ok and e < 1e-4
                    kv_note += f"; KV {kb}/{vb} within {e:.1e} of numpy's, moves {moved:.1%} ({plain:.1%} unscaled)"
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {p!r}: scores within {err:.1e} (8-bit {err8:.1e}){kv_note}, greedy "
                  f"{'the same' if g[2] == str(cont) else g[2] + ' want ' + str(cont)}"
                  f"{'' if g[4] == g[1] else ', CHUNKED PROMPT GIVES OTHER SCORES'}"
                  f"{', experts read from their files: the same bits' if split and g[5] == g[1] else ''}"
                  f"{', EXPERTS READ FROM FILES GIVE OTHER SCORES' if split and g[5] != g[1] else ''}")
    print(f"{len(PROMPTS)} prompts on {label}, {len(runs)} ways of running Nunn: {bad} differ")
    return bad, len(runs)


if __name__ == "__main__":
    main()
