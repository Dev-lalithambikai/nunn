#!/usr/bin/env python3
"""Mixture-of-experts models (Qwen3-MoE: MiniMind-3-MoE, Qwen3-30B-A3B; decision 115) in
aios/ai/llama.nn against numpy.

Two random models in the Hugging Face layout of Qwen3MoeForCausalLM (each MoE layer's
router mlp.gate and experts mlp.experts.N.{gate,up,down}_proj):
  - MiniMind-3-MoE's choices: 4 experts, each token through 1 (top-1), router weight kept
    as the softmax gives it (norm_topk_prob false), no shared expert, every layer MoE;
  - Qwen3-30B-A3B's choices, smaller: 6 experts, top 2, weights renormalised to add up to
    1, and a dense first layer (mlp_only_layers) beside the MoE ones.
compare_qwen3.check holds each prompt's scores (within 1e-4), greedy text and 8-bit scores
against compare_llama.forward, whose moe() follows transformers' Qwen3MoeSparseMoeBlock,
and needs a prompt sent through the layers 3 rows at a time to give the same bits.

    python3 tests/compare_moe.py [--native]
"""
import pathlib, sys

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
        b, _ = q3.check(make, label, native, seed, tol8=1e-1)
        bad += b
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
