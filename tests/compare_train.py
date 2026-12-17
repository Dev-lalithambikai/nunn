#!/usr/bin/env python3
"""Training in Nunn (aios/ai/train.nn, decision 121) against train_tiny.py's numpy.

A small random model of the tiny model's shape (weights scaled up, as train_tiny.py's
gradient check does, so every path carries weight) and a batch of random sequences.
Checked, in the interpreter, `nunnc run` and (with --native) a native build:

  - train.init() after seed(n) gives exactly numpy's default_rng(n) weights;
  - train.logits() = numpy's forward() scores;
  - train.batch_grads(): the loss and every gradient = numpy's (relative 1e-9);
  - five Adam steps with train.rate_at(): how far each weight moved = numpy's loop;
  - answer-only weights (batch_grads_w): the weighted loss and its gradients;
  - LoRA adapters on three matrices: the adapters' gradients through the merged weights;
  - DPO (dpo_grads) on one preference pair against the starting weights: loss and gradients;
  - the three runs write the same bits.
A mutation check makes sure the comparison can fail: a gradient with one value changed
is caught.

    python3 tests/compare_train.py [--native]
"""
import json, pathlib, struct, subprocess, sys, tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "aios" / "ai"))
import train_tiny as tt

V, D, L, H, FF, CTX = 11, 16, 2, 4, 24, 12
B, T = 3, 10
STEPS = 5
LORA = ("l0.wq", "l1.wv", "l1.up")
PROMPT, GOOD, BAD = [1, 4, 2, 9], [3, 3, 7], [5, 0, 10, 2, 6]


def save_f64(path, w):
    header, body = {}, b""
    for k, v in w.items():
        raw = np.asarray(v, dtype="<f8").tobytes()
        header[k] = {"dtype": "F64", "shape": list(np.shape(v)), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)


def load(path):
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    out = {}
    for k, m in header.items():
        if k == "__metadata__":
            continue
        a, b = m["data_offsets"]
        dt = {"F64": "<f8", "F32": "<f4", "I32": "<i4", "I64": "<i8"}[m["dtype"]]
        out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], dtype=dt).reshape(m["shape"])
    return out


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / max(1e-12, np.abs(b).max()))


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(3)
    p = tt.init(V, rng, d=D, layers=L, ff=FF, ctx=CTX)
    for k in p:
        p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.1 if "norm" in k else p[k] * 20
    X = rng.integers(0, V, (B, T))
    Y = rng.integers(0, V, (B, T))
    W = rng.integers(0, 2, (B, T)).astype(float)        # answer-only weights
    W[0, 0] = 1
    lora = {}
    for k in LORA:
        lora[k + ".A"] = rng.standard_normal((p[k].shape[0], 3))
        lora[k + ".B"] = rng.standard_normal((3, p[k].shape[1]))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        save_f64(tmp / "start.safetensors", p)
        save_f64(tmp / "lora.safetensors", lora)
        for f in ("train.nn", "llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        xs, ys = json.dumps(X.tolist()), json.dumps(Y.tolist())
        prog = tmp / "train_check.nn"
        prog.write_text(f"""import train
seed(5)
write("{tmp}/init.safetensors", train.init({V}, {D}, {L}, {FF}, {CTX}))
let p = train.weights(read("{tmp}/start.safetensors"))
write("{tmp}/logits.safetensors", {{"s": train.logits(p, {json.dumps(X[0].tolist())}, {H})}})
let r = train.batch_grads(p, {xs}, {ys}, {H})
var g = r[1]
g["loss"] = tensor([r[0]])
write("{tmp}/grads.safetensors", g)
var a = train.adam(p)
var step = 1
while step <= {STEPS} {{
    let gs = train.batch_grads(a.p, {xs}, {ys}, {H})
    a = train.adam_step(a, gs[1], train.rate_at(0.003, step, {STEPS}))
    step = step + 1
}}
write("{tmp}/adam.safetensors", a.p)
let rw = train.batch_grads_w(p, {xs}, {ys}, {json.dumps(W.tolist())}, {H})
var gw = rw[1]
gw["loss"] = tensor([rw[0]])
write("{tmp}/sft.safetensors", gw)
let lo = read("{tmp}/lora.safetensors")
let rl = train.batch_grads(train.lora_merge(p, lo, 0.5), {xs}, {ys}, {H})
write("{tmp}/lora_grads.safetensors", train.lora_grads(rl[1], lo, 0.5))
let rd = train.dpo_grads(a.p, p, {PROMPT}, {GOOD}, {BAD}, {H}, 0.5)
var gd = rd[1]
gd["loss"] = tensor([rd[0]])
write("{tmp}/dpo.safetensors", gd)
print("done")
""", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "train_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]

        # numpy's answers
        want_init = tt.init(V, np.random.default_rng(5), d=D, layers=L, ff=FF, ctx=CTX)
        want_logits = tt.forward(p, X[:1], layers=L, heads=H)[0]
        want_loss, want_g = tt.forward(p, X, Y, layers=L, heads=H)
        q = {k: v.copy() for k, v in p.items()}
        m = {k: np.zeros_like(v) for k, v in q.items()}
        s = {k: np.zeros_like(v) for k, v in q.items()}
        for step in range(1, STEPS + 1):
            _, g = tt.forward(q, X, Y, layers=L, heads=H)
            rate = 0.003 * min(1, step / 100) * (0.1 + 0.9 * (1 - step / STEPS))
            for k in q:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.99 * s[k] + 0.01 * g[k] ** 2
                q[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.99 ** step)) + 1e-8)

        want_sft_loss, want_sft = tt.forward(p, X, Y, layers=L, heads=H, weights=W)
        merged = {k: (v + lora[k + ".A"] @ lora[k + ".B"] * 0.5 if k in LORA else v) for k, v in p.items()}
        _, gm = tt.forward(merged, X, Y, layers=L, heads=H)
        want_lora = {}
        for k in LORA:
            want_lora[k + ".A"] = gm[k] @ lora[k + ".B"].T * 0.5
            want_lora[k + ".B"] = lora[k + ".A"].T @ gm[k] * 0.5

        def answer(w, ans):
            ids = PROMPT + ans
            x, y = np.array([ids[:-1]]), np.array([ids[1:]])
            m = np.array([[1.0 if t >= len(PROMPT) - 1 else 0.0 for t in range(len(ids) - 1)]])
            loss, g = tt.forward(w, x, y, layers=L, heads=H, weights=m)
            return loss * m.sum(), {k: v * m.sum() for k, v in g.items()}   # summed, not mean
        lg, gg = answer(q, GOOD)
        lb, gb = answer(q, BAD)
        z = 0.5 * ((answer(p, GOOD)[0] - lg) - (answer(p, BAD)[0] - lb))
        want_dpo_loss = np.log1p(np.exp(-z))
        want_dpo = {k: (gg[k] - gb[k]) * 0.5 / (1 + np.exp(z)) for k in gg}

        bits = {}
        for name, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=tmp)
            if r.stdout.strip() != "done":
                print(f"FAIL {name}: the program failed:\n{(r.stdout + r.stderr)[-3000:]}")
                bad += 1
                continue
            got_init = load(tmp / "init.safetensors")
            got_logits = load(tmp / "logits.safetensors")["s"]
            got_g = load(tmp / "grads.safetensors")
            got_adam = load(tmp / "adam.safetensors")
            got_sft = load(tmp / "sft.safetensors")
            got_lora = load(tmp / "lora_grads.safetensors")
            got_dpo = load(tmp / "dpo.safetensors")
            bits[name] = b"".join((tmp / f).read_bytes() for f in
                                  ("init.safetensors", "logits.safetensors", "grads.safetensors", "adam.safetensors",
                                   "sft.safetensors", "lora_grads.safetensors", "dpo.safetensors"))
            errs = {
                "init": max(rel(got_init[k], want_init[k]) for k in want_init),
                "logits": rel(got_logits, want_logits),
                "loss": rel(got_g["loss"][0], want_loss),
                "gradients": max(rel(got_g[k], want_g[k]) for k in want_g),
                "adam": max(rel(got_adam[k] - p[k], q[k] - p[k]) for k in q),   # the moves
                "sft": max([rel(got_sft["loss"][0], want_sft_loss)] + [rel(got_sft[k], want_sft[k]) for k in want_sft]),
                "lora": max(rel(got_lora[k], want_lora[k]) for k in want_lora),
                "dpo": max([rel(got_dpo["loss"][0], want_dpo_loss)] + [rel(got_dpo[k], want_dpo[k]) for k in want_dpo]),
            }
            limits = {"init": 0.0, "logits": 1e-12, "loss": 1e-12, "gradients": 1e-9, "adam": 1e-9,
                      "sft": 1e-9, "lora": 1e-9, "dpo": 1e-9}
            missing = (set(want_g) - set(got_g)) | (set(want_lora) - set(got_lora)) | (set(want_dpo) - set(got_dpo))
            ok = not missing and all(errs[k] <= limits[k] for k in errs)
            print(f"{'ok  ' if ok else 'FAIL'} {name}: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items())
                  + (f"; missing {sorted(missing)}" if missing else ""))
            bad += not ok
            if name == "interpreter":
                # the check can fail: one gradient value off by 1e-6 of the largest
                k = "l1.wk"
                worse = got_g[k].copy()
                worse.flat[7] += 1e-6 * np.abs(want_g[k]).max()
                if rel(worse, want_g[k]) <= limits["gradients"]:
                    print("FAIL mutation: a changed gradient was not caught")
                    bad += 1
        if len(set(bits.values())) > 1:
            print("FAIL: the runs wrote different bits: " + ", ".join(bits))
            bad += 1
    bad += bpe_check(native)
    print("compare_train: " + ("all agree" if not bad else f"{bad} problems"))
    sys.exit(1 if bad else 0)


def bpe_check(native):
    """train.train_bpe() learns exactly compare_llama.train_bpe()'s 300 merges from the
    notes, and the tokenizer.json train.tokenizer_json() writes encodes text as
    compare_llama.encode() does with them (added tokens too)."""
    sys.path.insert(0, str(ROOT / "tests"))
    import compare_llama as cl
    want = cl.train_bpe(cl.CORPUS, 300)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("train.nn", "llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "corpus.txt").write_text(cl.CORPUS, encoding="utf-8")
        (tmp / "tok").mkdir()
        prompts = cl.PROMPTS
        prog = tmp / "bpe_check.nn"
        prog.write_text("import train\nimport llama\n"
                        f'let ms = train.train_bpe(read("{tmp / "corpus.txt"}"), 300)\n'
                        "for m in ms { print(m[0] + \" \" + m[1]) }\n"
                        f'write("{tmp / "tok" / "tokenizer.json"}", train.tokenizer_json(ms, {json.dumps(cl.SPECIAL)}))\n'
                        f'let tok = llama.tokenizer("{tmp / "tok"}")\n'
                        + "".join(f"print(llama.encode(tok, {json.dumps(p, ensure_ascii=False)}))\n" for p in prompts),
                        encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "bpe_check")], check=True, capture_output=True)
            runs["native"] = [str(tmp / "bpe_check")]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800, cwd=tmp) for k, c in runs.items()}
        vocab = {c: i for i, c in enumerate(cl.byte_chars())}
        for a, b in want:
            vocab.setdefault(a + b, len(vocab))
        for t in cl.SPECIAL:
            vocab[t] = len(vocab)
        ranks = {m: i for i, m in enumerate(want)}
        expect = [f"{a} {b}" for a, b in want] + [str(cl.encode(p, vocab, ranks)) for p in prompts]
        for k, r in outs.items():
            got = r.stdout.splitlines()
            ok = got == expect
            bad += not ok
            first = next((i for i, (x, y) in enumerate(zip(got + [""] * len(expect), expect)) if x != y), None)
            print(f"{'ok  ' if ok else 'FAIL'} tokenizer training {k}: 300 merges and {len(prompts)} encodings as "
                  "compare_llama's" + ("" if ok else f"; first difference at line {first}: {got[first:first + 1]} vs "
                                       f"{expect[first:first + 1]}\n{r.stderr[-800:]}"))
    return bad


if __name__ == "__main__":
    main()
