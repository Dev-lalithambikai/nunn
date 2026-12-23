#!/usr/bin/env python3
"""Gemma 3, sliding-window attention and Phi-3's long rope (decision 180) in
aios/ai/llama.nn against numpy, on small random models in the Hugging Face layout:

- Gemma 3 (Gemma3ForCausalLM): Gemma 2's extra norms without its soft caps, a norm on each
  head's query and key, local layers (a window of 5 tokens here, 512 in Gemma 3 270M) that
  turn by a rotary base of their own, a global layer every third (sixth in the real ones);
- Gemma 2 with a window shorter than the prompts;
- Phi-3 with "longrope" (the 128k models): an original context of 10 tokens, so prompts
  fall on both sides of it and use both lists of factors, and a sliding window;
- Phi-4-mini's layout: the same with partial_rotary_factor 0.75 and tied embeddings.

compare_qwen3.check() holds scores, 8-bit weights, 8- and 4-bit caches and greedy text
against numpy, and chunked prompts to the same bits. On top, for each model: scores with
paged caches and with an f32 window against numpy; several prompts at once, a reused start
and speculation must give what a prompt gives alone (a cache kept from a run of another
length within 1e-5: attention then sums over another number of hidden zeros). Interpreter, `nunnc run` and (with
--native) a native build print the same.

    python3 tests/compare_gemma3.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_qwen3 as q3

ROOT, NUNNC = cl.ROOT, cl.NUNNC


def base(rng, V, eos, kind, tied, hd=16, norms=()):
    """A small Llama-layout model with head_dim hd and the named norms on top."""
    d, H, KV, L, ff = 48, 4, 2, 3, 64
    cfg = {"model_type": kind, "hidden_size": d, "intermediate_size": ff, "num_attention_heads": H,
           "num_key_value_heads": KV, "head_dim": hd, "num_hidden_layers": L, "rms_norm_eps": 1e-6,
           "rope_theta": 10000.0, "vocab_size": V, "tie_word_embeddings": tied, "eos_token_id": eos,
           "max_position_embeddings": 4096, "torch_dtype": "bfloat16"}
    r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
    w = {"model.embed_tokens.weight": r(V, d)}
    for l in range(L):
        p = f"model.layers.{l}."
        for n in ("input_layernorm", "post_attention_layernorm") + tuple(norms):
            w[p + n + ".weight"] = 1 + r(hd if n.startswith("self_attn") else d) * 0.3
        for n, rows in (("q", H), ("k", KV), ("v", KV)):
            w[p + f"self_attn.{n}_proj.weight"] = r(rows * hd, d)
        w[p + "self_attn.o_proj.weight"] = r(d, H * hd)
        w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"] = r(ff, d), r(ff, d)
        w[p + "mlp.down_proj.weight"] = r(d, ff)
    w["model.norm.weight"] = 1 + r(d) * 0.3
    if not tied:
        w["lm_head.weight"] = r(V, d)
    return cfg, w


def gemma(rng, V, eos, kind, norms, **more):
    cfg, w = base(rng, V, eos, kind, True, norms=("pre_feedforward_layernorm", "post_feedforward_layernorm") + norms)
    for k in w:
        if k.endswith("norm.weight"):
            w[k] = w[k] - 1     # Gemma keeps them as offsets from 1
    cfg.update({"query_pre_attn_scalar": 24, "hidden_activation": "gelu_pytorch_tanh", **more})
    return cfg, w


def gemma3(rng, V, eos):
    return gemma(rng, V, eos, "gemma3_text", ("self_attn.q_norm", "self_attn.k_norm"), architectures=["Gemma3ForCausalLM"],
                 rope_theta=1e6, rope_local_base_freq=10000.0, rope_scaling={"rope_type": "linear", "factor": 8.0},
                 sliding_window=5, attn_logit_softcapping=None, final_logit_softcapping=None,
                 layer_types=["sliding_attention", "sliding_attention", "full_attention"])


def gemma2(rng, V, eos):
    return gemma(rng, V, eos, "gemma2", (), architectures=["Gemma2ForCausalLM"], sliding_window=4,
                 attn_logit_softcapping=2.0, final_logit_softcapping=3.0)


def phi3(rng, V, eos):
    cfg, w = base(rng, V, eos, "phi3", False)
    cfg.update({"architectures": ["Phi3ForCausalLM"], "original_max_position_embeddings": 10, "sliding_window": 7,
                "rope_scaling": {"type": "longrope", "short_factor": [1.0 + 0.05 * i for i in range(8)],
                                 "long_factor": [1.1 + 1.7 * i for i in range(8)]}})
    return cfg, w


def phi4(rng, V, eos):
    cfg, w = base(rng, V, eos, "phi3", True)
    cfg.update({"architectures": ["Phi3ForCausalLM"], "original_max_position_embeddings": 10, "sliding_window": None,
                "partial_rotary_factor": 0.75,
                "rope_scaling": {"type": "longrope", "short_factor": [1.0] * 6,
                                 "long_factor": [1.0, 1.2, 2.0, 4.0, 8.0, 16.0]}})
    return cfg, w


def fused(w):
    """Phi-3's layout: q, k and v in one matrix, gate and up in another."""
    w = dict(w)
    for k in [k for k in w if k.endswith("self_attn.q_proj.weight")]:
        a = k[:-len("self_attn.q_proj.weight")]
        w[a + "self_attn.qkv_proj.weight"] = np.concatenate([w.pop(a + f"self_attn.{n}_proj.weight") for n in "qkv"])
        w[a + "mlp.gate_up_proj.weight"] = np.concatenate([w.pop(a + f"mlp.{n}_proj.weight") for n in ("gate", "up")])
    return w


def also(make, label, native, seed):
    """The rest of the engine on the same kind of model: see the top of this file."""
    rng = np.random.default_rng(seed)
    V, eos, bad = 90, 89, 0
    short, long = [int(x) for x in rng.integers(0, 80, 6)], [int(x) for x in rng.integers(0, 80, 23)]
    # (fewer-bit rows are only comparable when no value lies within float rounding of a half
    # step: Gemma 3 with seed 190 has one 2e-6 from it, and numpy's own scores then move by
    # 6e-4 when its weights move by 6e-8)
    settings = [(0, 0, 0, 1), (8, 8, 0, 1), (8, 4, 3, 1), (4, 4, 9, 0)]     # kv bits, f32 window, midpoints
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for name in ("m", "d"):
            (tmp / name).mkdir()
            cfg, w = make(rng, V, eos)
            if name == "d":
                # a draft that is the model but for a little noise, so that some guesses hold
                w = {k: v + rng.standard_normal(v.shape).astype("float32") * 0.02 for k, v in real.items()}
            saved = cl.save_model(tmp / name, cfg, w)
            if name == "m":
                real = saved
        if cfg["model_type"] == "phi3":     # as published: fused matrices, the same numbers
            cl.save_model(tmp / "m", cfg, fused(real))
        w = real
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "pages").mkdir()
        show = lambda ids: ["out = []", f"for x in llama.next_scores(m, {ids}) {{ push(out, text(x)) }}", 'print(join(out, " "))']
        lines = ["import llama", f'let m = llama.load("{tmp / "m"}")', f'let d = llama.load("{tmp / "d"}")', "var out = []"]
        for kb, vb, kw, mid in settings:
            lines += [f"llama.kv_bits({kb}, {vb})", f"llama.kv_window({kw})", f"llama.kv_mid({'true' if mid else 'false'})"]
            for ids in (short, long):
                lines += show(ids)
                lines += [f'llama.kv_paging(4, "{tmp / "pages"}")'] + show(ids) + ['llama.kv_paging(0, "")']
        lines += ["llama.kv_bits(0, 0)", "llama.kv_window(0)", "print(llama.page_error() == \"\", len(files(\"" + str(tmp / "pages") + "\")))"]
        # a reused start: the long prompt's caches used for prompts that begin as it does
        # (whether the answer passes the original context or not)
        starts = [(long[:16] + short, 0), (long[:8], 2), (long[:8] + short[:1], 8), (long, 6)]
        lines += [f"let whole = llama.run_all(m, [{', '.join(str(a) for a, _ in starts)}], {[n for _, n in starts]}, [{{}}, {{}}, {{}}, {{}}])"]
        for keep_n in (0, 5):
            for of in (long, long[:9]):
                lines += ["llama.keep_caches(true)", f"let k{keep_n}_{len(of)} = llama.run_all(m, [{of}], [{keep_n}], [{{}}])",
                          f"let c{keep_n}_{len(of)} = llama.take_kept()", "llama.keep_caches(false)"]
                for i, (ids, n) in enumerate(starts):
                    same = 0
                    while same < min(len(ids), len(of)) and ids[same] == of[same]:
                        same += 1
                    v = f"c{keep_n}_{len(of)}"
                    lines += [f"llama.set_reuse([[{same}, {v}[0][1], {v}[0][2]]])",
                              f"let r{keep_n}_{len(of)}_{i} = llama.run_all(m, [{ids}], [{n}], [{{}}])[0]",
                              f"print(r{keep_n}_{len(of)}_{i}[0] == whole[{i}][0], "
                              f"max(abs(r{keep_n}_{len(of)}_{i}[1] - whole[{i}][1])))"]
        # each prompt alone = all at once; and with a draft model guessing
        for i, (ids, n) in enumerate(starts):
            lines += [f"let a{i} = llama.run_all(m, [{ids}], [{n}], [{{}}])[0]",
                      f"print(a{i}[0] == whole[{i}][0], max(abs(a{i}[1] - whole[{i}][1])))"]
        lines += [f"let plain = llama.run(m, {short}, 14)", "print(plain)", "llama.speculate(d, 3)",
                  f"print(llama.run(m, {short}, 14) == plain)", 'print(llama.SPEC["rounds"] > 0, llama.SPEC["kept"])']
        prog = tmp / "also.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "also")], check=True, capture_output=True)
            runs["native"] = [str(tmp / "also")]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        for k, r in outs.items():
            if r.returncode != 0:
                print(f"{k}: failed\n{r.stdout[-1000:]}{r.stderr[-2000:]}")
                return 1
            if r.stdout != outs["interpreter"].stdout:
                print(f"DIFFER: {k} prints something else than the interpreter ({label})")
                bad += 1
        got = outs["interpreter"].stdout.splitlines()
        worst = 0.0
        for i, kv in enumerate(settings):
            for j, ids in enumerate((short, long)):
                want = cl.forward(cfg, w, ids, kv)
                for g in got[4 * i + 2 * j:4 * i + 2 * j + 2]:
                    worst = max(worst, np.abs(np.array([float(x) for x in g.split()]) - want).max() / max(1.0, np.abs(want).max()))
        got = got[4 * len(settings):]
        ok = worst < 1e-4 and got[0] == "true 0"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {label}: caches of 4 settings, whole and paged, within {worst:.1e} of numpy's")
        n = 5 * len(starts)
        moved = [float(g.split()[1]) for g in got[1:n + 1]]
        ok = all(g.startswith("true ") for g in got[1:n + 1]) and max(moved[:-len(starts)]) < 1e-5 and not any(moved[-len(starts):])
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {label}: prompts run together give the same bits, reused starts within {max(moved):.1e}"
              + ("" if ok else f" {got[1:n + 1]}"))
        cont = cl.greedy(cfg, w, short, 14)
        ok = got[n + 1] == str(cont) and got[n + 2] == "true" and got[n + 3].startswith("true ") and got[n + 3] != "true 0"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {label}: a 14-token answer past the window is numpy's; speculation writes the same "
              f"({got[n + 3].split()[1]} guesses kept)" + ("" if ok else f" {got[n + 1:]} want {cont}"))
    return bad


def main():
    native = "--native" in sys.argv
    bad = 0
    for i, (make, label) in enumerate(((gemma3, "a Gemma 3-shaped model"), (gemma2, "a Gemma 2 model with a short window"),
                                       (phi3, "a Phi-3 model with long rope"), (phi4, "a Phi-4-mini-shaped model"))):
        bad += q3.check(make, label, native, 180 + i, kv=True)[0]
        bad += also(make, label, native, 200 + i)
    print(f"compare_gemma3: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
