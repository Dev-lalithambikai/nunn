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
against compare_llama.forward, whose moe() follows transformers' Qwen3MoeSparseMoeBlock,
and needs a prompt sent through the layers 3 rows at a time to give the same bits, and
the model with each expert in a file of its own (llama.split_experts), run with 1 expert
kept in memory (expert offload), to give the same bits too.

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
        # 8-bit matrices can tip a token to another expert where two score alike, so
        # their scores are held to 1e-1 here (the same first token is still needed)
        b, _ = q3.check(make, label, native, seed, tol8=1e-1, split=True)
        bad += b
    bad += tampered_expert()
    sys.exit(1 if bad else 0)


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
