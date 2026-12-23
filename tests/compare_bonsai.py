#!/usr/bin/env python3
"""Bonsai models (PrismML's ternary Qwen3.5 / Qwen3.8) in aios/ai/llama.nn against numpy.

Small random models are written here as GGUF files the way Bonsai's are published:
general.architecture "qwen35" (layers of gated delta-net linear attention, and every
full_attention_interval-th layer gated full attention with partial rotary positions),
the linear weights ternary in Q2_0, PQ2_0 or PTQ1_0 blocks, and stored in a
Hadamard-rotated basis described by prism.hadamard.* metadata:

    W_stored = W · (1/sqrt(n)) S H      (block by block along each row; n the block size,
                                          S the ±1 signs of the input width, H Sylvester's)

so a runtime must feed each rotated weight (1/sqrt(n)) H S x. The reference below never
rotates anything: it turns every stored matrix back to W = W_stored · (1/sqrt(n)) H S
once and runs the plain model, as transformers' Qwen3.5 text model computes it (value
heads read key heads tiled, as llama.cpp's converter orders them). So the check covers
the ternary decoding, the rotation of every input width, the embedding's inverse
rotation, tied and separate output matrices, a weight left unrotated, the hybrid layers
and their per-prompt states, and several prompts at once (each must equal itself alone).

    python3 tests/compare_bonsai.py [--native]
"""
import json, pathlib, struct, subprocess, sys, tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_llama import CORPUS, SPECIAL, train_bpe, byte_chars, encode, gguf_str  # noqa: E402
from compare_gguf import pack_ternary  # noqa: E402

PROMPTS = ["The Sun is a star.", "Water boils at 100 degrees", "a b c d e f g h i j k l m n o p"]
N = 8
TYPES = {"F32": 0, "Q2_0": 42, "PQ2_0": 142, "PTQ1_0": 143}
GROUP = {"Q2_0": 64, "PQ2_0": 128, "PTQ1_0": 128}

# dim, layers, interval, heads, kv heads, head size, rotary values, key heads, value heads,
# key = value size, conv taps, MLP width, Hadamard block
CFG = dict(dim=128, layers=4, every=2, heads=4, kv=2, hd=32, rot=8, kh=2, vh=4, dk=32, taps=4, ffn=256, block=64,
           eps=1e-6, theta=1e7)


def hadamard(n):
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def unrotate(m, signs, n):
    """W = W_stored · (1/sqrt(n)) H S, block by block along each row."""
    rows, width = m.shape
    blocks = m.astype(np.float64).reshape(rows, width // n, n) @ hadamard(n)
    return (blocks.reshape(rows, width) * signs[width]).astype(np.float32)


def ternary(rng, kind, rows, cols):
    """(raw bytes, the f32 values they decode to)"""
    per = GROUP[kind]
    raw, vals = b"", []
    for _ in range(rows * cols // per):
        d = np.float16(rng.uniform(0.02, 0.12))
        codes = list(rng.integers(0, 4 if kind == "Q2_0" else 3, per))
        raw += pack_ternary(kind, codes, d)
        vals += [np.float32(c - 1) * np.float32(d) for c in codes]
    return raw, np.array(vals, dtype=np.float32).reshape(rows, cols)


def make(rng, kind, tied, rotated_embd, plain, n_vocab):
    """Writes nothing; gives (tensors {gguf name: (kind, raw, f32 values)}, signs, rotated names)."""
    c = CFG
    d, hd, H, KV, vh, dk, kh = c["dim"], c["hd"], c["heads"], c["kv"], c["vh"], c["dk"], c["kh"]
    t = {}
    def lin(name, rows, cols, k=kind):
        if plain:
            v = rng.normal(0, 0.08, (rows, cols)).astype(np.float32)
            t[name] = ("F32", v.tobytes(), v)
        else:
            raw, v = ternary(rng, k, rows, cols)
            t[name] = (k, raw, v)
    def f32(name, v):
        v = np.asarray(v, dtype=np.float32)
        t[name] = ("F32", v.tobytes(), v)
    if rotated_embd and not plain:
        lin("token_embd.weight", n_vocab, d)
    else:
        f32("token_embd.weight", rng.normal(0, 0.5, (n_vocab, d)))
    for l in range(c["layers"]):
        p = f"blk.{l}."
        f32(p + "attn_norm.weight", 1 + rng.normal(0, 0.1, d))
        f32(p + "post_attention_norm.weight", 1 + rng.normal(0, 0.1, d))
        if (l + 1) % c["every"] == 0:
            lin(p + "attn_q.weight", 2 * H * hd, d)
            lin(p + "attn_k.weight", KV * hd, d)
            lin(p + "attn_v.weight", KV * hd, d)
            lin(p + "attn_output.weight", d, H * hd)
            f32(p + "attn_q_norm.weight", 1 + rng.normal(0, 0.1, hd))
            f32(p + "attn_k_norm.weight", 1 + rng.normal(0, 0.1, hd))
        else:
            conv = 2 * kh * dk + vh * dk
            lin(p + "attn_qkv.weight", conv, d)
            lin(p + "attn_gate.weight", vh * dk, d)
            f32(p + "ssm_beta.weight", rng.normal(0, 0.1, (vh, d)))
            f32(p + "ssm_alpha.weight", rng.normal(0, 0.1, (vh, d)))
            f32(p + "ssm_conv1d.weight", rng.normal(0, 0.4, (conv, c["taps"])))
            f32(p + "ssm_dt.bias", rng.normal(0, 0.5, vh))
            f32(p + "ssm_a", -np.exp(rng.normal(0, 0.5, vh)))
            f32(p + "ssm_norm.weight", 1 + rng.normal(0, 0.1, dk))
            lin(p + "ssm_out.weight", d, vh * dk)
        lin(p + "ffn_gate.weight", c["ffn"], d)
        lin(p + "ffn_up.weight", c["ffn"], d)
        lin(p + "ffn_down.weight", d, c["ffn"])
    f32("output_norm.weight", 1 + rng.normal(0, 0.1, d))
    if not tied:
        lin("output.weight", n_vocab, d, "PQ2_0" if not plain else kind)
    signs = {w: rng.choice([-1.0, 1.0], w).astype(np.float32) for w in sorted({d, H * hd, vh * dk, c["ffn"]})}
    rotated = [] if plain else [k for k, (kk, _, _) in t.items() if kk != "F32" and k != "token_embd.weight"]
    if not plain and not tied:
        rotated.remove("blk.0.ffn_down.weight")   # a ternary weight the file leaves in the plain basis
    return t, signs, rotated


def write_gguf(path, t, signs, rotated, rotated_embd, vocab, merges, eos, sign_type, grouped=False):
    c = CFG
    toks = [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    u32 = lambda v: struct.pack("<I", v)
    def arr(et, items, pack):
        return struct.pack("<IQ", et, len(items)) + b"".join(pack(x) for x in items)
    kv = [("general.architecture", 8, gguf_str("qwen35")),
          ("qwen35.block_count", 4, u32(c["layers"])), ("qwen35.embedding_length", 4, u32(c["dim"])),
          ("qwen35.feed_forward_length", 4, u32(c["ffn"])), ("qwen35.attention.head_count", 4, u32(c["heads"])),
          ("qwen35.attention.head_count_kv", 4, u32(c["kv"])), ("qwen35.attention.key_length", 4, u32(c["hd"])),
          ("qwen35.attention.value_length", 4, u32(c["hd"])), ("qwen35.rope.dimension_count", 4, u32(c["rot"])),
          ("qwen35.rope.freq_base", 6, struct.pack("<f", c["theta"])),
          ("qwen35.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", c["eps"])),
          ("qwen35.full_attention_interval", 4, u32(c["every"])), ("qwen35.ssm.conv_kernel", 4, u32(c["taps"])),
          ("qwen35.ssm.state_size", 4, u32(c["dk"])), ("qwen35.ssm.group_count", 4, u32(c["kh"])),
          ("qwen35.ssm.time_step_rank", 4, u32(c["vh"])), ("qwen35.ssm.inner_size", 4, u32(c["vh"] * c["dk"])),
          ("tokenizer.ggml.model", 8, gguf_str("gpt2")),
          ("tokenizer.ggml.tokens", 9, arr(8, toks, gguf_str)),
          ("tokenizer.ggml.token_type", 9, arr(5, toks, lambda x: struct.pack("<i", 3 if x in SPECIAL else 1))),
          ("tokenizer.ggml.merges", 9, arr(8, [f"{a} {b}" for a, b in merges], gguf_str)),
          ("tokenizer.ggml.eos_token_id", 4, u32(eos))]
    if rotated:
        widths = sorted(signs)
        values = [float(x) for w in widths for x in signs[w]]
        sv = arr(1, values, lambda x: struct.pack("<b", int(x))) if sign_type == "i8" else arr(6, values, lambda x: struct.pack("<f", x))
        kv += [("prism.hadamard.version", 4, u32(1)), ("prism.hadamard.block_size", 4, u32(c["block"])),
               ("prism.hadamard.axis", 8, gguf_str("input-last-dimension")),
               ("prism.hadamard.sign_mode", 8, gguf_str("explicit")),
               ("prism.hadamard.sign_widths", 9, arr(4, widths, u32)), ("prism.hadamard.sign_values", 9, sv),
               ("prism.hadamard.weight_names", 9, arr(8, rotated, gguf_str)),
               ("prism.hadamard.inverse_weight_names", 9, arr(8, ["token_embd.weight"] if rotated_embd else [], gguf_str))]
        if grouped:
            kv.append(("prism.hadamard.gdn_v_grouped", 7, b"\x01"))
    out = b"GGUF" + struct.pack("<IQQ", 3, len(t), len(kv))
    for k, ty, b in kv:
        out += gguf_str(k) + struct.pack("<I", ty) + b
    blobs, at = [], 0
    for name, (kind, raw, v) in t.items():
        out += gguf_str(name) + struct.pack("<I", v.ndim) + b"".join(struct.pack("<Q", x) for x in reversed(v.shape))
        out += struct.pack("<IQ", TYPES[kind], at)
        blobs.append(raw + b"\0" * (-len(raw) % 32))
        at += len(blobs[-1])
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + b"".join(blobs))


def plain_weights(t, signs, rotated, rotated_embd, grouped=False):
    """Every matrix in the model's own basis. With gdn_v_grouped, ssm_out was rotated with
    its value heads grouped (head k * rep + j reads key head k) while the file and the
    reference keep them tiled (head k + kh * j): its columns are put back in tiled order."""
    w = {}
    kh, vh, dk = CFG["kh"], CFG["vh"], CFG["dk"]
    for name, (_, _, v) in t.items():
        if name in rotated or (name == "token_embd.weight" and rotated_embd):
            w[name] = unrotate(v, signs, CFG["block"])
            if grouped and name.endswith("ssm_out.weight"):
                g = w[name].reshape(-1, vh, dk)
                w[name] = np.stack([g[:, (h % kh) * (vh // kh) + h // kh] for h in range(vh)], 1).reshape(-1, vh * dk)
        else:
            w[name] = v
    return w


def forward(w, ids):
    """The logits after each id in turn (float64), the reference model."""
    c = CFG
    eps, hd, H, KV, rot = c["eps"], c["hd"], c["heads"], c["kv"], c["rot"]
    kh, vh, dk, taps = c["kh"], c["vh"], c["dk"], c["taps"]
    rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g
    silu = lambda x: x / (1 + np.exp(-x))
    sig = lambda x: 1 / (1 + np.exp(-x))
    T = len(ids)
    x = w["token_embd.weight"][ids].astype(np.float64)
    inv = 1.0 / c["theta"] ** (np.arange(0, rot, 2) / rot)
    ang = np.outer(np.arange(T), inv)
    cos, sin = np.cos(np.concatenate([ang, ang], 1)), np.sin(np.concatenate([ang, ang], 1))
    def rope(q):   # q [heads, T, hd]: rotate_half on the first rot values
        r, rest = q[..., :rot], q[..., rot:]
        half = np.concatenate([-r[..., rot // 2:], r[..., :rot // 2]], -1)
        return np.concatenate([r * cos + half * sin, rest], -1)
    for l in range(c["layers"]):
        p = f"blk.{l}."
        a = rms(x, w[p + "attn_norm.weight"])
        if (l + 1) % c["every"] == 0:
            qg = (a @ w[p + "attn_q.weight"].T).reshape(T, H, 2 * hd)
            q, gate = qg[..., :hd], qg[..., hd:]
            q = rms(q, w[p + "attn_q_norm.weight"]).transpose(1, 0, 2)
            k = rms((a @ w[p + "attn_k.weight"].T).reshape(T, KV, hd), w[p + "attn_k_norm.weight"]).transpose(1, 0, 2)
            v = (a @ w[p + "attn_v.weight"].T).reshape(T, KV, hd).transpose(1, 0, 2)
            q, k = rope(q), rope(k)
            k, v = np.repeat(k, H // KV, 0), np.repeat(v, H // KV, 0)
            att = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + np.triu(np.full((T, T), -np.inf), 1)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = (att @ v).transpose(1, 0, 2) * sig(gate)
            mix = o.reshape(T, H * hd) @ w[p + "attn_output.weight"].T
        else:
            qkv = a @ w[p + "attn_qkv.weight"].T
            z = (a @ w[p + "attn_gate.weight"].T).reshape(T, vh, dk)
            beta = sig(a @ w[p + "ssm_beta.weight"].T)
            g = w[p + "ssm_a"] * np.logaddexp(0, a @ w[p + "ssm_alpha.weight"].T + w[p + "ssm_dt.bias"])
            cw = w[p + "ssm_conv1d.weight"]
            padded = np.concatenate([np.zeros((taps - 1, qkv.shape[1])), qkv])
            conv = silu(np.stack([(padded[t:t + taps] * cw.T).sum(0) for t in range(T)]))
            q = conv[:, :kh * dk].reshape(T, kh, dk)
            k = conv[:, kh * dk:2 * kh * dk].reshape(T, kh, dk)
            v = conv[:, 2 * kh * dk:].reshape(T, vh, dk)
            l2 = lambda u: u / np.sqrt((u * u).sum(-1, keepdims=True) + 1e-6)
            q, k = l2(q) / np.sqrt(dk), l2(k)
            o = np.zeros((T, vh, dk))
            for h in range(vh):
                S = np.zeros((dk, dk))
                for t in range(T):
                    kk, qq = k[t, h % kh], q[t, h % kh]
                    S = S * np.exp(g[t, h])
                    S = S + np.outer(kk, (v[t, h] - kk @ S) * beta[t, h])
                    o[t, h] = qq @ S
            o = rms(o, w[p + "ssm_norm.weight"]) * silu(z)
            mix = o.reshape(T, vh * dk) @ w[p + "ssm_out.weight"].T
        x = x + mix
        b = rms(x, w[p + "post_attention_norm.weight"])
        x = x + (silu(b @ w[p + "ffn_gate.weight"].T) * (b @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
    f = rms(x, w["output_norm.weight"])
    return f @ w.get("output.weight", w["token_embd.weight"]).T


def greedy(w, ids, n, eos):
    out = []
    for _ in range(n):
        nxt = int(np.argmax(forward(w, ids + out)[-1]))
        out.append(nxt)
        if nxt == eos:
            break
    return out


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(7)
    merges = train_bpe(CORPUS, 200)
    vocab = {ch: i for i, ch in enumerate(byte_chars())}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for s in SPECIAL:
        vocab[s] = len(vocab)
    vocab_rows = len(vocab) + (-len(vocab) % 128)   # rows padded, as published models pad
    ranks = {m: i for i, m in enumerate(merges)}
    # name: (ternary kind, tied, embedding rotated, plain F32 model without rotation, sign type,
    # ssm_out rotated with grouped value heads (prism.hadamard.gdn_v_grouped))
    models = {"ptq1_tied": ("PTQ1_0", True, True, False, "i8", False),
              "q2_head": ("Q2_0", False, False, False, "f32", True),
              "plain": ("F32", True, False, True, "i8", False)}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        refs = {}
        for name, (kind, tied, remb, plain, st, grp) in models.items():
            t, signs, rotated = make(rng, kind, tied, remb, plain, vocab_rows)
            write_gguf(tmp / f"{name}.gguf", t, signs, rotated, remb, vocab, merges, eos, st, grp)
            refs[name] = plain_weights(t, signs, rotated, remb, grp)
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", "var out = []"]
        for name in models:
            lines.append(f'let g_{name} = llama.load_gguf("{tmp / name}.gguf", 0)')
            for p in PROMPTS:
                lit = json.dumps(p)
                lines += [f"print(llama.encode(g_{name}[1], {lit}))",
                          "out = []",
                          f"for x in llama.next_scores(g_{name}[0], llama.encode(g_{name}[1], {lit})) {{ push(out, text(x)) }}",
                          'print(join(out, " "))',
                          f"print(llama.run(g_{name}[0], llama.encode(g_{name}[1], {lit}), {N}))"]
            ids = ", ".join(f"llama.encode(g_{name}[1], {json.dumps(p)})" for p in PROMPTS)
            alone = ", ".join(f"llama.run(g_{name}[0], llama.encode(g_{name}[1], {json.dumps(p)}), {N})" for p in PROMPTS)
            lines.append(f"var many_{name} = []")
            lines.append(f"for r in llama.run_all(g_{name}[0], [{ids}], [{', '.join([str(N)] * len(PROMPTS))}], "
                         f"[{', '.join(['{}'] * len(PROMPTS))}]) {{ push(many_{name}, r[0]) }}")
            lines.append(f"print(many_{name} == [{alone}])")
            # ternary weights kept in their 2 bits (read(..., quantize: 2); other tensors as
            # they are): in a fraction of the memory, scores that differ from the full-width
            # ones only by the order their products are added in (decision 149)
            lines.append(f'let h_{name} = llama.load_gguf("{tmp / name}.gguf", 2)')
            lines.append(f"var gap_{name} = 0.0")
            for pi, p in enumerate(PROMPTS):
                lit, v = json.dumps(p), f"{name}_{pi}"
                lines += [f"let a_{v} = llama.next_scores(h_{name}[0], llama.encode(g_{name}[1], {lit}))",
                          f"let b_{v} = llama.next_scores(g_{name}[0], llama.encode(g_{name}[1], {lit}))",
                          f"gap_{name} = max(gap_{name}, max(abs(a_{v} - b_{v})) / max(abs(b_{v})))"]
            lines.append(f"print(gap_{name})")
            # (and with the 2-bit weights too: several prompts at once, a product of
            # several columns, each the same as alone, one column at a time)
            ids_h = ", ".join(f"llama.encode(g_{name}[1], {json.dumps(p)})" for p in PROMPTS)
            alone_h = ", ".join(f"llama.run(h_{name}[0], llama.encode(g_{name}[1], {json.dumps(p)}), {N})" for p in PROMPTS)
            lines.append(f"var many_h_{name} = []")
            lines.append(f"for r in llama.run_all(h_{name}[0], [{ids_h}], [{', '.join([str(N)] * len(PROMPTS))}], "
                         f"[{', '.join(['{}'] * len(PROMPTS))}]) {{ push(many_h_{name}, r[0]) }}")
            lines.append(f"print(many_h_{name} == [{alone_h}])")
            lines.append(f"print(sizeof(g_{name}[0].w), sizeof(h_{name}[0].w))")
        prog = tmp / "bonsai_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "bonsai_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                a, b = o.splitlines() + [""], outs["interpreter"].splitlines() + [""]
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) - 1)
                print(f"DIFFER: {k} prints something else than the interpreter, from line {first + 1}:\n"
                      f"  {k}: {a[first:first + 2]}\n  interpreter: {b[first:first + 2]}")
                bad += 1
        got = outs["interpreter"].splitlines()
        if len(got) != (3 * len(PROMPTS) + 4) * len(models):
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        at = 0
        for name, (kind, tied, remb, plain, st, grp) in models.items():
            w = refs[name]
            worst = 0.0
            for p in PROMPTS:
                ids = encode(p, vocab, ranks)
                scores = np.array([float(x) for x in got[at + 1].split()])
                want = forward(w, ids)[-1]
                err = float(np.abs(scores - want).max() / max(1.0, np.abs(want).max()))
                worst = max(worst, err)
                cont = greedy(w, ids, N, eos)
                ok = got[at] == str(ids) and err < 1e-4 and got[at + 2] == str(cont)
                bad += not ok
                if not ok:
                    print(f"DIFF {name} {p!r}: ids {got[at]} want {ids}; scores within {err:.1e}; "
                          f"greedy {got[at + 2]} want {cont}")
                at += 3
            ok = got[at] == "true"
            gap = float(got[at + 1])
            two = gap < 1e-5 and got[at + 2] == "true"
            sizes = got[at + 3]
            bad += (not ok) + (not two)
            at += 4
            print(f"{'ok  ' if ok and two and worst < 1e-4 else 'DIFF'} {name} ({kind}{', rotated' if not plain else ''}"
                  f"{', tied' if tied else ''}{', grouped value heads' if grp else ''}): scores within {worst:.1e} of numpy's (relative), greedy text the same, "
                  f"{'several prompts at once each the same as alone' if ok else 'PROMPTS AT ONCE DIFFER FROM ALONE'}, "
                  f"{'weights in 2 bits give scores within ' if two else 'WEIGHTS IN 2 BITS DIFFER (or prompts at once differ), '}{gap:.1e} of full width, prompts at once the same "
                  f"(weights {' '.join(sizes.split()[:2])} -> {' '.join(sizes.split()[2:])})")
        bad += service_folder(tmp, tmp / "ptq1_tied.gguf")
    print(f"{len(PROMPTS)} prompts on {len(models)} Qwen3.5 models, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)


def service_folder(tmp, gguf):
    """A GGUF model in a folder of models, as the founder's USB image carries Bonsai
    (decision 145): model.gguf and the aios-model.json tools/gguf_size.py writes, signed
    with aios-sign; the AI service (aios-ai, built natively) must choose it, check its
    signature, keep its ternary matrices in 2 bits and answer. Gives 1 if not."""
    import shutil
    folder = tmp / "models" / "bonsai-test"
    folder.mkdir(parents=True)
    shutil.copy(gguf, folder / "model.gguf")
    subprocess.run([sys.executable, str(ROOT / "tools" / "gguf_size.py"), str(folder / "model.gguf")], check=True, capture_output=True)
    for name, src in (("aios-sign", ROOT / "aios" / "lotus" / "aios-sign.nn"), ("aios-ai", ROOT / "aios" / "ai" / "aios-ai.nn")):
        subprocess.run([str(NUNNC), "build", str(src), "-o", str(tmp / name)], check=True, capture_output=True)
    keys = tmp / "keys"
    keys.mkdir()
    subprocess.run([str(tmp / "aios-sign"), "keygen", str(tmp / "owner")], check=True, capture_output=True)
    shutil.copy(tmp / "owner.pub", keys / "owner.pub")
    subprocess.run([str(tmp / "aios-sign"), "model", str(folder), str(tmp / "owner.key")], check=True, capture_output=True)
    ai = tmp / "ai"
    (ai / "ask").mkdir(parents=True)
    (ai / "ask" / "1.txt").write_text("The Sun is a star.\n")
    notes = tmp / "notes.txt"
    notes.write_text("The Sun is a star.\n")
    r = subprocess.run([str(tmp / "aios-ai"), str(ai), str(tmp / "models"), str(notes), "--once", "--keys", str(keys), "--no-router"],
                       capture_output=True, text=True, timeout=600)
    answer = (ai / "answers" / "1.txt").read_text() if (ai / "answers" / "1.txt").exists() else ""
    ok = ("chose bonsai-test" in r.stdout and "signatures checked" in r.stdout and "ternary matrices in 2 bits" in r.stdout
          and answer.strip() != "")
    print(f"{'ok  ' if ok else 'DIFF'} a GGUF model folder in the service: chosen, signature checked, ternary in 2 bits, "
          f"answered {answer.strip()[:40]!r}" + ("" if ok else f"\n{r.stdout[-1500:]}{r.stderr[-1500:]}"))
    return 0 if ok else 1


if __name__ == "__main__":
    main()
