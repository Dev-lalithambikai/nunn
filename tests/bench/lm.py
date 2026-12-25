"""A Llama-family model in numpy: lm.py FOLDER IDS N BITS [--project]

The formulas of tests/compare_llama.py's forward(), the project's numpy model, with what
anyone who wants speed adds: each layer keeps its keys and values (a KV cache), and
everything stays in f32. --project runs forward() itself, which works out the whole text
again for every token (it is a checker, not made to be fast). BITS 8 rounds the weights to
8 bits a row as llama.nn does (to check its answers; no faster here). Prints what lm.nn
prints."""
import json
import pathlib
import sys
import time

import numpy as np

import tensors


def rms(x, g, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g


class Model:
    def __init__(self, folder):
        cfg = self.cfg = json.loads((folder / "config.json").read_text())
        self.w = tensors.read(folder / "model.safetensors")
        self.H, self.KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg["hidden_size"] // self.H
        self.eps = np.float32(cfg["rms_norm_eps"])
        self.inv = 1.0 / cfg["rope_theta"] ** (np.arange(0, self.hd, 2) / self.hd)

    def start(self, ctx):
        n = self.cfg["num_hidden_layers"]
        self.k = np.zeros((n, self.KV, ctx, self.hd), "f4")
        self.v = np.zeros((n, self.KV, ctx, self.hd), "f4")
        self.at = 0

    def step(self, ids):
        """The scores after the last of ids, which go behind the tokens already read."""
        w, H, KV, hd, eps = self.w, self.H, self.KV, self.hd, self.eps
        n, a0 = len(ids), self.at
        a1 = self.at = a0 + n
        ang = np.outer(np.arange(a0, a1), self.inv)
        ang = np.concatenate([ang, ang], 1)
        cos, sin = np.cos(ang).astype("f4"), np.sin(ang).astype("f4")
        half = hd // 2
        turn = lambda x: x * cos + np.concatenate([-x[..., half:], x[..., :half]], -1) * sin
        hide = np.triu(np.full((n, a1), -np.inf, "f4"), a0 + 1) if n > 1 else 0
        x = w["model.embed_tokens.weight"][ids]
        for l in range(self.cfg["num_hidden_layers"]):
            p = f"model.layers.{l}."
            a = rms(x, w[p + "input_layernorm.weight"], eps)
            q = turn((a @ w[p + "self_attn.q_proj.weight"].T).reshape(n, H, hd).transpose(1, 0, 2))
            self.k[l, :, a0:a1] = turn((a @ w[p + "self_attn.k_proj.weight"].T).reshape(n, KV, hd).transpose(1, 0, 2))
            self.v[l, :, a0:a1] = (a @ w[p + "self_attn.v_proj.weight"].T).reshape(n, KV, hd).transpose(1, 0, 2)
            # the heads that share a key head go together: [KV, H / KV, n, hd]
            q = q.reshape(KV, H // KV, n, hd)
            att = q @ self.k[l, :, None, :a1].swapaxes(-1, -2) * np.float32(1 / np.sqrt(hd)) + hide
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = (att @ self.v[l, :, None, :a1]).reshape(H, n, hd).transpose(1, 0, 2).reshape(n, H * hd)
            x = x + o @ w[p + "self_attn.o_proj.weight"].T
            b = rms(x, w[p + "post_attention_layernorm.weight"], eps)
            g = b @ w[p + "mlp.gate_proj.weight"].T
            x = x + (g / (1 + np.exp(-g)) * (b @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        return w["model.embed_tokens.weight"] @ rms(x[-1], w["model.norm.weight"], eps)

    def run(self, ids, n):
        self.start(len(ids) + n)
        out, new = [], ids
        while True:
            out.append(int(np.argmax(self.step(new))))
            if len(out) == n or out[-1] == self.cfg["eos_token_id"]:
                return out
            new = out[-1:]


def main():
    m = Model(pathlib.Path(sys.argv[1]))
    ids = [int(x) for x in open(sys.argv[2]).read().split()]
    n = int(sys.argv[3])
    run = m.run
    if "--project" in sys.argv or sys.argv[4] == "8":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        import compare_llama as ref
        if sys.argv[4] == "8":
            m.w = {k: ref.quantize_rows(v) if v.ndim >= 2 else v for k, v in m.w.items()}
        if "--project" in sys.argv:
            run = lambda ids, n: ref.greedy(m.cfg, m.w, ids, n)
    t0 = time.perf_counter()
    run(ids, 1)
    t1 = time.perf_counter()
    out = run(ids, n)
    t2 = time.perf_counter()
    print("first", t1 - t0)
    print("all", t2 - t1)
    print("ids", out)


main()
