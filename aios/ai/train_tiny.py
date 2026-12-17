#!/usr/bin/env python3
"""Trains AIOS's tiny built-in language model and saves it as aios/ai/tiny.safetensors.

The model is a small decoder-only transformer, the shape of GPT and Llama, kept small
enough to read, run in the interpreter and check exactly:

    characters -> embedding + position -> L × [RMSNorm -> attention (H heads, causal)
    -> residual -> RMSNorm -> MLP (ReLU) -> residual] -> RMSNorm -> logits

Every weight matrix is stored as [inputs, outputs], so in Nunn a layer is `x · W`.
Training is plain numpy with gradients written out by hand (no outside packages) and
Adam; it is deterministic (fixed seed). The weights are saved as BF16, which Nunn
loads as f32. The vocabulary (the characters, by Unicode number) is the I32 tensor
"vocab", and "heads" (a single I32) is the number of attention heads.

It learns aios/ai/notes.txt (lines of fact|question|answer) in two forms: the fact
alone, and the block "Note: fact / Question: question / Answer: answer" that
aios/ai/rag.nn writes after finding the note for a question.

Usage: python3 aios/ai/train_tiny.py [steps]       (some minutes on two cores)
       python3 aios/ai/train_tiny.py --check        (compare the gradients with finite differences)
"""
import json, pathlib, struct, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
NOTES = HERE / "notes.txt"
OUT = HERE / "tiny.safetensors"

D, L, H, FF, CTX = 64, 2, 4, 192, 176
EPS = 1e-5

def init(V, rng, d=D, layers=L, ff=FF, ctx=CTX):
    s = 0.02
    p = {"embed": rng.standard_normal((V, d)) * s, "position": rng.standard_normal((ctx, d)) * s}
    for l in range(layers):
        p[f"l{l}.norm1"] = np.ones(d)
        for w in "qkvo":
            p[f"l{l}.w{w}"] = rng.standard_normal((d, d)) * s
        p[f"l{l}.norm2"] = np.ones(d)
        p[f"l{l}.up"] = rng.standard_normal((d, ff)) * s
        p[f"l{l}.down"] = rng.standard_normal((ff, d)) * s / np.sqrt(2 * layers)
    p["norm"] = np.ones(d)
    p["out"] = rng.standard_normal((d, V)) * s
    return p

def rms_fwd(x, g):
    r = np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return x / r * g, (x, r, g)

def rms_bwd(dy, cache):
    x, r, g = cache
    n = x / r
    dg = (dy * n).reshape(-1, x.shape[-1]).sum(0)
    dn = dy * g
    dx = (dn - n * (dn * n).mean(-1, keepdims=True)) / r
    return dx, dg

def forward(p, X, Y=None, layers=L, heads=H, weights=None):
    """X, Y: (B, T) character ids. Gives the loss and the gradients (when Y is given).
    weights (B, T): a weight for each position's loss (answer-only training); the loss is
    then the weighted mean (aios/ai/train.nn's grads_w, checked by tests/compare_train.py)."""
    B, T = X.shape
    d = p["embed"].shape[1]
    hd = d // heads
    h = p["embed"][X] + p["position"][:T]
    caches = []
    mask = np.triu(np.full((T, T), -1e9), 1)
    for l in range(layers):
        a, c1 = rms_fwd(h, p[f"l{l}.norm1"])
        q, k, v = (a @ p[f"l{l}.w{w}"] for w in "qkv")
        split = lambda z: z.reshape(B, T, heads, hd).transpose(0, 2, 1, 3)
        qh, kh, vh = split(q), split(k), split(v)
        att = qh @ kh.transpose(0, 1, 3, 2) / np.sqrt(hd) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        oh = att @ vh
        o = oh.transpose(0, 2, 1, 3).reshape(B, T, d)
        h = h + o @ p[f"l{l}.wo"]
        b, c2 = rms_fwd(h, p[f"l{l}.norm2"])
        u = b @ p[f"l{l}.up"]
        r = np.maximum(u, 0)
        h = h + r @ p[f"l{l}.down"]
        caches.append((c1, a, qh, kh, vh, att, o, c2, b, u, r))
    f, cf = rms_fwd(h, p["norm"])
    logits = f @ p["out"]
    if Y is None:
        return logits
    z = logits - logits.max(-1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(-1, keepdims=True)
    n = B * T
    nll = -np.log(prob.reshape(n, -1)[np.arange(n), Y.reshape(-1)])
    loss = nll.mean() if weights is None else (nll * weights.reshape(-1)).sum() / weights.sum()
    # ---- backward
    g = {k: np.zeros_like(v) for k, v in p.items()}
    dl = prob.copy().reshape(n, -1)
    dl[np.arange(n), Y.reshape(-1)] -= 1
    if weights is None:
        dl = dl.reshape(B, T, -1) / n
    else:
        dl = (dl * weights.reshape(n, 1)).reshape(B, T, -1) / weights.sum()
    g["out"] = f.reshape(n, d).T @ dl.reshape(n, -1)
    dh, g["norm"] = rms_bwd(dl @ p["out"].T, cf)
    for l in reversed(range(layers)):
        c1, a, qh, kh, vh, att, o, c2, b, u, r = caches[l]
        g[f"l{l}.down"] = r.reshape(n, -1).T @ dh.reshape(n, d)
        du = (dh @ p[f"l{l}.down"].T) * (u > 0)
        g[f"l{l}.up"] = b.reshape(n, d).T @ du.reshape(n, -1)
        db, g[f"l{l}.norm2"] = rms_bwd(du @ p[f"l{l}.up"].T, c2)
        dh = dh + db
        g[f"l{l}.wo"] = o.reshape(n, d).T @ dh.reshape(n, d)
        do = (dh @ p[f"l{l}.wo"].T).reshape(B, T, heads, hd).transpose(0, 2, 1, 3)
        datt = do @ vh.transpose(0, 1, 3, 2)
        dvh = att.transpose(0, 1, 3, 2) @ do
        ds = att * (datt - (datt * att).sum(-1, keepdims=True)) / np.sqrt(hd)
        dqh = ds @ kh
        dkh = ds.transpose(0, 1, 3, 2) @ qh
        join = lambda z: z.transpose(0, 2, 1, 3).reshape(B, T, d)
        da = np.zeros_like(a)
        for w, dz in zip("qkv", (dqh, dkh, dvh)):
            dz = join(dz)
            g[f"l{l}.w{w}"] = a.reshape(n, d).T @ dz.reshape(n, d)
            da += dz @ p[f"l{l}.w{w}"].T
        dx, g[f"l{l}.norm1"] = rms_bwd(da, c1)
        dh = dh + dx
    np.add.at(g["embed"], X.reshape(-1), dh.reshape(n, d))
    g["position"][:T] = dh.sum(0)
    return loss, g

def gradient_check():
    rng = np.random.default_rng(1)
    p = init(7, rng, d=8, layers=2, ff=12, ctx=5)
    for k in p:
        p[k] = p[k] * 20 if k not in ("norm",) and "norm" not in k else p[k] + rng.standard_normal(p[k].shape) * 0.1
    X = rng.integers(0, 7, (2, 5))
    Y = rng.integers(0, 7, (2, 5))
    _, g = forward(p, X, Y, layers=2, heads=2)
    worst = 0
    for k in p:
        for idx in [tuple(rng.integers(0, s) for s in p[k].shape) for _ in range(4)]:
            old = p[k][idx]
            p[k][idx] = old + 1e-5
            lp = forward(p, X, Y, layers=2, heads=2)[0]
            p[k][idx] = old - 1e-5
            lm = forward(p, X, Y, layers=2, heads=2)[0]
            p[k][idx] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[k][idx]) / max(1e-6, abs(num) + abs(g[k][idx])))
    print("largest relative gradient error:", worst)
    return worst < 1e-4

def bf16(a):
    """Round to bfloat16 (to nearest, ties to even), as u16 bits."""
    u = np.asarray(a, dtype="<f4").view("<u4").astype("uint64")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2")

def save(p, vocab, path):
    header, body = {}, b""
    items = [(k, "BF16", bf16(v).tobytes(), list(v.shape)) for k, v in p.items()]
    items.append(("vocab", "I32", np.array(vocab, dtype="<i4").tobytes(), [len(vocab)]))
    items.append(("heads", "I32", np.array(H, dtype="<i4").tobytes(), []))
    for k, dt, raw, shape in items:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    header["__metadata__"] = {"model": "aios-tiny", "layers": str(L), "heads": str(H), "context": str(CTX),
                              "made_by": "aios/ai/train_tiny.py"}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)

def main():
    if "--check" in sys.argv:
        sys.exit(0 if gradient_check() else 1)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    blocks = []
    for line in NOTES.read_text(encoding="utf-8").splitlines():
        fact, question, answer = line.split("|")
        blocks.append(f"Note: {fact}\nQuestion: {question}\nAnswer: {answer}\n")
        blocks.append(fact + "\n")
    text = "".join(blocks) * 2
    vocab = sorted(set(text))
    ids = np.array([vocab.index(c) for c in text])
    starts_at, at = [], 0
    for b in blocks:
        starts_at.append(at)
        at += len(b)
    rng = np.random.default_rng(7)
    p = init(len(vocab), rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    B, lr = 24, 3e-3
    for step in range(1, steps + 1):
        starts = [starts_at[i] for i in rng.integers(0, len(starts_at), B)]   # windows start at a block
        X = np.stack([ids[i:i + CTX] for i in starts])
        Y = np.stack([ids[i + 1:i + CTX + 1] for i in starts])
        loss, g = forward(p, X, Y)
        rate = lr * min(1, step / 100) * (0.1 + 0.9 * (1 - step / steps))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.99 * s[k] + 0.01 * g[k] ** 2
            p[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.99 ** step)) + 1e-8)
        if step % 250 == 0 or step == 1:
            print(f"step {step}: loss {loss:.3f}", flush=True)
    save(p, [ord(c) for c in vocab], OUT)
    print(f"saved {OUT} ({OUT.stat().st_size} bytes, {sum(v.size for v in p.values())} weights, "
          f"{len(vocab)} characters)")

if __name__ == "__main__":
    main()
