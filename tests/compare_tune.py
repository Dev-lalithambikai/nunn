#!/usr/bin/env python3
"""LoRA fine-tuning of Llama-family models (aios/ai/tune.nn, decision 122) against numpy.

Four small random models in f64, written as Hugging Face folders: Llama with grouped-
query attention (untied output), Qwen2 (q/k/v biases, tied embeddings), Qwen3 (each
head's q and k normed) and Qwen3-MoE (a dense first layer, then a router and 4 experts,
each token through 2, weights renormalised: the gradient flows through the experts and
the router). Random adapters (A and B both nonzero, so every path carries
weight) on q_proj, v_proj, o_proj, gate_proj and down_proj. Checked in the interpreter,
`nunnc run` and (with --native) a native build:

  - tune.logits(): every position's scores = compare_llama.forward() on that prefix
    (transformers' LlamaForCausalLM / Qwen2 / Qwen3, with the adapters added in);
  - tune.grads(): the weighted loss = numpy's, and the adapters' gradients = central
    finite differences of numpy's loss (relative 1e-6);
  - tune.merged(): the weights with the adapters added in = numpy's;
  - tune.load_bits(folder, 8) (frozen matrices in 8 bits per row, QLoRA's idea): scores
    and gradients = numpy's on the same 8-bit weights;
  - the three runs write the same bits;
  - end to end: aios-tune --answers teaches a small random chat model (BF16, ChatML) one
    note, and llama.nn, loading the folder it wrote, then answers with it (not before),
    also when trained on 8-bit frozen weights (--bits 8); the published model with
    llama.add_adapter() gives the merged model's scores exactly, and answers on 8-bit
    weights too.
A mutation check makes sure the comparison can fail.

    python3 tests/compare_tune.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
from compare_train import save_f64, load, rel

ROOT = cl.ROOT
NUNNC = cl.NUNNC
TARGETS = ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")
RANK, SCALE = 2, 1.5
V, T = 23, 7


def make(rng, kind):
    d, H, KV, L, ff = 16, 4, 2, 2, 24
    hd = d // H
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": d, "intermediate_size": ff,
           "num_attention_heads": H, "num_key_value_heads": KV, "num_hidden_layers": L, "rms_norm_eps": 1e-5,
           "rope_theta": 10000.0, "vocab_size": V, "tie_word_embeddings": kind == "qwen2", "eos_token_id": 0,
           "max_position_embeddings": 64}
    if kind != "llama":
        cfg["model_type"] = kind
    if kind == "qwen3moe":
        cfg.update({"model_type": "qwen3_moe", "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": True,
                    "moe_intermediate_size": 12, "mlp_only_layers": [0]})
    r = lambda *s: rng.standard_normal(s) * 0.4
    w = {"model.embed_tokens.weight": r(V, d)}
    for l in range(L):
        p = f"model.layers.{l}."
        w[p + "input_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "self_attn.q_proj.weight"] = r(H * hd, d)
        w[p + "self_attn.k_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.v_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.o_proj.weight"] = r(d, H * hd)
        if kind == "qwen2":
            for n, o in (("q", H * hd), ("k", KV * hd), ("v", KV * hd)):
                w[p + f"self_attn.{n}_proj.bias"] = r(o)
        if kind in ("qwen3", "qwen3moe"):
            w[p + "self_attn.q_norm.weight"] = 1 + r(hd) * 0.3
            w[p + "self_attn.k_norm.weight"] = 1 + r(hd) * 0.3
        w[p + "post_attention_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "mlp.gate_proj.weight"] = r(ff, d)
        w[p + "mlp.up_proj.weight"] = r(ff, d)
        w[p + "mlp.down_proj.weight"] = r(d, ff)
        if kind == "qwen3moe" and l > 0:
            # a mixture-of-experts layer: a router and 4 experts (each token through 2)
            for part in ("gate_proj", "up_proj", "down_proj"):
                del w[p + "mlp." + part + ".weight"]
            w[p + "mlp.gate.weight"] = r(4, d) * 3
            for e in range(4):
                w[p + f"mlp.experts.{e}.gate_proj.weight"] = r(12, d)
                w[p + f"mlp.experts.{e}.up_proj.weight"] = r(12, d)
                w[p + f"mlp.experts.{e}.down_proj.weight"] = r(d, 12)
    w["model.norm.weight"] = 1 + r(d) * 0.3
    if not cfg["tie_word_embeddings"]:
        w["lm_head.weight"] = r(V, d)
    return cfg, w


def moe64(cfg, w, p, b, act):
    """compare_llama.moe() without its float32 router probabilities (this test is in f64)."""
    logits = b @ w[p + "mlp.gate.weight"].T
    e = np.exp(logits - logits.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    k = cfg["num_experts_per_tok"]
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


cl.moe = moe64


def name(l, t):
    return f"model.layers.{l}." + ("mlp." if t in ("gate_proj", "up_proj", "down_proj") else "self_attn.") + t + ".weight"


def with_adapters(w, lo):
    out = dict(w)
    for k in lo:
        if k.endswith(".A"):
            base = k[:-2]
            out[base] = w[base] + (lo[k] @ lo[base + ".B"] * SCALE).T
    return out


def all_logits(cfg, w, ids):
    return np.stack([cl.forward(cfg, w, ids[:t + 1]) for t in range(len(ids))])


def loss_of(cfg, w, X, Y, wts):
    s = all_logits(cfg, w, X)
    z = s - s.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return -(lp[np.arange(len(X)), Y] * wts).sum() / wts.sum()


def check(kind, rng, tmp, native):
    cfg, w = make(rng, kind)
    folder = tmp / kind
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(cfg))
    save_f64(folder / "model.safetensors", w)
    lo = {}
    for l in range(cfg["num_hidden_layers"]):
        for t in TARGETS:
            if name(l, t) not in w:
                continue
            W = w[name(l, t)]
            lo[name(l, t) + ".A"] = rng.standard_normal((W.shape[1], RANK)) * 0.3
            lo[name(l, t) + ".B"] = rng.standard_normal((RANK, W.shape[0])) * 0.3
    save_f64(folder / "lora.safetensors", lo)
    X = rng.integers(0, V, T).tolist()
    Y = rng.integers(0, V, T).tolist()
    wts = [float(x) for x in rng.integers(0, 3, T)]
    wts[-1] = 1.0
    out = folder / "out"
    prog = tmp / f"tune_{kind}.nn"
    prog.write_text(f"""import tune
let m = tune.load("{folder}")
let lo = read("{folder}/lora.safetensors")
write("{out}-logits.safetensors", {{"s": tune.logits(m, lo, {SCALE}, {X})}})
let r = tune.grads(m, lo, {SCALE}, {X}, {Y}, {wts}, {sum(wts)})
var g = r[1]
g["loss"] = tensor([r[0]])
write("{out}-grads.safetensors", g)
write("{out}-merged.safetensors", tune.merged(m, lo, {SCALE}))
let m8 = tune.load_bits("{folder}", 8)
write("{out}-logits8.safetensors", {{"s": tune.logits(m8, lo, {SCALE}, {X})}})
let r8 = tune.grads(m8, lo, {SCALE}, {X}, {Y}, {wts}, {sum(wts)})
write("{out}-grads8.safetensors", r8[1])
print("done")
""", encoding="utf-8")
    runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
            "nunnc run": [str(NUNNC), "run", str(prog)]}
    if native:
        exe = tmp / f"tune_{kind}"
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
        runs["native"] = [str(exe)]

    merged = with_adapters(w, lo)
    # the frozen matrices in 8 bits per row (tune.load_bits), as read(quantize: 8) keeps them
    w8 = {k: (cl.quantize_rows(v).astype("float64") if v.ndim >= 2 else v) for k, v in w.items()}
    want_logits8 = all_logits(cfg, with_adapters(w8, lo), X)
    want_logits = all_logits(cfg, merged, X)
    Xa, Ya, Wa = np.array(X), np.array(Y), np.array(wts)
    want_loss = loss_of(cfg, merged, Xa, Ya, Wa) * Wa.sum()     # grads() gives the summed loss
    # finite differences on a sample of each adapter's values
    picks, picks8 = {}, {}
    for k in lo:
        flat = rng.choice(lo[k].size, min(6, lo[k].size), replace=False)
        nums = []
        for f in flat:
            h = 1e-5
            plus, minus = {a: b.copy() for a, b in lo.items()}, {a: b.copy() for a, b in lo.items()}
            plus[k].flat[f] += h
            minus[k].flat[f] -= h
            nums.append((loss_of(cfg, with_adapters(w, plus), Xa, Ya, Wa)
                         - loss_of(cfg, with_adapters(w, minus), Xa, Ya, Wa)) / (2 * h))
        picks[k] = (flat, np.array(nums))
        nums8 = []
        for f in flat[:2]:
            h = 1e-5
            plus, minus = {a: b.copy() for a, b in lo.items()}, {a: b.copy() for a, b in lo.items()}
            plus[k].flat[f] += h
            minus[k].flat[f] -= h
            nums8.append((loss_of(cfg, with_adapters(w8, plus), Xa, Ya, Wa)
                          - loss_of(cfg, with_adapters(w8, minus), Xa, Ya, Wa)) / (2 * h))
        picks8[k] = (flat[:2], np.array(nums8))

    bad, bits = 0, {}
    for run, cmd in runs.items():
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=tmp)
        if r.stdout.strip() != "done":
            print(f"FAIL {kind} {run}: the program failed:\n{(r.stdout + r.stderr)[-3000:]}")
            bad += 1
            continue
        got_s = load(pathlib.Path(f"{out}-logits.safetensors"))["s"]
        got_g = load(pathlib.Path(f"{out}-grads.safetensors"))
        got_m = load(pathlib.Path(f"{out}-merged.safetensors"))
        got_s8 = load(pathlib.Path(f"{out}-logits8.safetensors"))["s"]
        got_g8 = load(pathlib.Path(f"{out}-grads8.safetensors"))
        grad8 = 0.0
        for k, (flat, nums) in picks8.items():
            got = got_g8[k].reshape(-1)[flat] if k in got_g8 else np.full(len(flat), np.inf)
            grad8 = max(grad8, float(np.abs(got - nums).max() / max(1e-6, np.abs(nums).max())))
        bits[run] = b"".join(pathlib.Path(f"{out}-{f}.safetensors").read_bytes()
                             for f in ("logits", "grads", "merged", "logits8", "grads8"))
        grad_err = 0.0
        for k, (flat, nums) in picks.items():
            if k not in got_g:
                grad_err = np.inf
                continue
            got = got_g[k].reshape(-1)[flat]
            grad_err = max(grad_err, float(np.abs(got - nums).max() / max(1e-6, np.abs(nums).max())))
        errs = {"logits": rel(got_s, want_logits), "loss": rel(got_g["loss"][0], want_loss),
                "gradients": grad_err, "merged": max(rel(got_m[k], merged[k]) for k in merged),
                "8-bit logits": rel(got_s8, want_logits8), "8-bit gradients": grad8}
        limits = {"logits": 1e-12, "loss": 1e-12, "gradients": 1e-6, "merged": 1e-14,
                  "8-bit logits": 1e-12, "8-bit gradients": 1e-6}
        ok = all(errs[k] <= limits[k] for k in errs)
        print(f"{'ok  ' if ok else 'FAIL'} {kind} {run}: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))
        bad += not ok
        if run == "interpreter":
            k = name(1, "v_proj") + ".A"   # (every kind has it)
            flat, nums = picks[k]
            worse = got_g[k].reshape(-1)[flat].copy()
            worse[0] += 1e-4 * np.abs(nums).max()
            if float(np.abs(worse - nums).max() / np.abs(nums).max()) <= limits["gradients"]:
                print("FAIL mutation: a changed gradient was not caught")
                bad += 1
    if len(set(bits.values())) > 1:
        print(f"FAIL {kind}: the runs wrote different bits")
        bad += 1
    return bad


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(21)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for name_ in ("llama.nn", "checked.nn", "train.nn", "tune.nn"):
            (tmp / name_).write_text((ROOT / "aios" / "ai" / name_).read_text(encoding="utf-8"), encoding="utf-8")
        for kind in ("llama", "qwen2", "qwen3", "qwen3moe"):
            bad += check(kind, rng, tmp, native)
        bad += end_to_end(tmp)
    print("compare_tune: " + ("all agree" if not bad else f"{bad} problems"))
    sys.exit(1 if bad else 0)


def end_to_end(tmp):
    """aios-tune teaches a small random chat model (BF16, ChatML tokenizer) one note's
    answer; afterwards llama.nn, loading the folder it wrote, answers with it."""
    rng = np.random.default_rng(5)
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in cl.SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in cl.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    model = tmp / "chat"
    model.mkdir()
    cfg, w = cl.make_model(rng, len(vocab), True, eos)
    cl.save_model(model, cfg, w)
    (model / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
    (tmp / "own_notes.txt").write_text("The owner's cat is called Tilu.|What is the cat called?|Tilu.\n", encoding="utf-8")
    out = tmp / "chat-tuned"
    out8 = tmp / "chat-tuned8"
    for o, extra in ((out, []), (out8, ["--bits", "8"])):
        r = subprocess.run([str(NUNNC), "run", str(ROOT / "aios" / "ai" / "aios-tune.nn"), str(model), str(tmp / "own_notes.txt"),
                            str(o), "--answers", "--steps", "60", "--batch", "1", "--rank", "4", "--rate", "0.03",
                            "--targets", "q_proj,v_proj,o_proj,down_proj"] + extra, capture_output=True, text=True, timeout=1800)
        print("  " + "\n  ".join((r.stdout + r.stderr).strip().splitlines()[-2:]))
    prog = tmp / "ask_tuned.nn"
    prog.write_text(f"""import llama
let ask = "What is the cat called?"
let note = "Answer briefly, using this note: The owner's cat is called Tilu."
for f in ["{model}", "{out}", "{out8}"] {{
    llama.use(f)
    print(llama.complete_turn(llama.chat_prompt(note, ask), 8))
}}
llama.use("{out}")
let whole = llama.next_scores(llama.M[0], [1, 2, 3, 4])
// the published model with the adapters added as it loads (aios-ai --adapter)
llama.use("{model}")
print(llama.add_adapter("{out}/lora.safetensors"), llama.next_scores(llama.M[0], [1, 2, 3, 4]) == whole)
print(llama.complete_turn(llama.chat_prompt(note, ask), 8))
llama.use_bits("{model}", 8)
print(llama.add_adapter("{out}/lora.safetensors"), llama.complete_turn(llama.chat_prompt(note, ask), 8))
""", encoding="utf-8")
    r = subprocess.run([str(NUNNC), "run", str(prog)], capture_output=True, text=True, timeout=600, cwd=tmp)
    got = r.stdout.splitlines()
    ok = len(got) == 6 and got[1] == "Tilu." and got[2] == "Tilu." and got[0] != "Tilu."
    print(f"{'ok  ' if ok else 'FAIL'} end to end: before {got[0]!r}, after {got[1]!r}, after with 8-bit frozen weights {got[2]!r}"
          if len(got) == 6 else f"FAIL end to end:\n{(r.stdout + r.stderr)[-2000:]}")
    ok2 = len(got) == 6 and got[3] == "8 true" and got[4] == "Tilu." and got[5] == "8 Tilu."
    print(f"{'ok  ' if ok2 else 'FAIL'} adapters added as the published model loads (llama.add_adapter): the same scores "
          f"as the merged model, the answer {got[4]!r}; on its 8-bit weights {got[5]!r}" if len(got) == 6
          else f"FAIL end to end:\n{(r.stdout + r.stderr)[-2000:]}")
    return 0 if ok and ok2 else 1


if __name__ == "__main__":
    main()
