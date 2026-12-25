#!/usr/bin/env python3
"""Pictures for a language model (aios/ai/vision.nn, decision 183) against numpy: a small
random SigLIP encoder and MiniMind-V projector (F16 .safetensors and a .pth-shaped set of
names) in front of a small random Qwen3-shaped model.

For PNG pictures of several shapes (colour, grey, with alpha; larger and smaller than the
encoder's size): the resized picture (numpy's and, when Pillow is installed, Pillow's
within a level and a half of 255), the encoder's output, the projected vectors, the model's
scores with the picture in place of the <|image_pad|> run and its greedy answer. Then what
must not cross from one picture to the next: a run with a picture leaves nothing for the
prefix cache and takes nothing from it, and the run after it has no picture.
Interpreter, `nunnc run` and (with --native) a native build must print the same.

    python3 tests/compare_vision.py [--native]
"""
import json, pathlib, struct, subprocess, sys, tempfile, zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_qwen3 as q3

ROOT, NUNNC = cl.ROOT, cl.NUNNC
N = 8


def png(path, a):
    kind = {1: 0, 3: 2, 4: 6}[a.shape[2]]
    raw = b"".join(b"\0" + r.tobytes() for r in a)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", a.shape[1], a.shape[0], 8, kind, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def triangle(n_in, n_out):
    """Pillow's BILINEAR as a matrix, from the filter's definition."""
    step = n_in / n_out
    wide = max(step, 1.0)
    centre = (np.arange(n_out)[:, None] + 0.5) * step
    w = np.maximum(0, 1 - np.abs((np.arange(n_in)[None] + 0.5 - centre) / wide))
    return w / w.sum(1, keepdims=True)


def prepared(a, size):
    """[3, size, size], -1 to 1."""
    x = a.astype("float64") / 255
    x = np.repeat(x, 3, 2) if a.shape[2] == 1 else x[:, :, :3]
    x = triangle(a.shape[0], size) @ x.transpose(2, 0, 1) @ triangle(a.shape[1], size).T
    return x * 2 - 1


def norm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + eps) * w + b


def gelu(x):        # exact, from the error function
    from math import erf
    return x * 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))


def encoder(cfg, w, px):
    """SiglipVisionModel's last_hidden_state for one picture [3, size, size]."""
    s, d, H = cfg["patch_size"], cfg["hidden_size"], cfg["num_attention_heads"]
    n = cfg["image_size"] // s
    p = "vision_model."
    squares = px.reshape(3, n, s, n, s).transpose(1, 3, 0, 2, 4).reshape(n * n, 3 * s * s)
    x = squares @ w[p + "embeddings.patch_embedding.weight"].reshape(d, -1).T + w[p + "embeddings.patch_embedding.bias"]
    x = x + w[p + "embeddings.position_embedding.weight"]
    for l in range(cfg["num_hidden_layers"]):
        q = f"{p}encoder.layers.{l}."
        lin = lambda y, k: y @ w[q + k + ".weight"].T + w[q + k + ".bias"]
        a = norm(x, w[q + "layer_norm1.weight"], w[q + "layer_norm1.bias"], cfg["layer_norm_eps"])
        heads = lambda k: lin(a, "self_attn." + k).reshape(n * n, H, d // H).transpose(1, 0, 2)
        att = heads("q_proj") @ heads("k_proj").transpose(0, 2, 1) / np.sqrt(d // H)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        x = x + lin((att @ heads("v_proj")).transpose(1, 0, 2).reshape(n * n, d), "self_attn.out_proj")
        b = lin(norm(x, w[q + "layer_norm2.weight"], w[q + "layer_norm2.bias"], cfg["layer_norm_eps"]), "mlp.fc1")
        b = 0.5 * b * (1 + np.tanh(np.sqrt(2 / np.pi) * (b + 0.044715 * b ** 3)))
        x = x + lin(b, "mlp.fc2")
    return norm(x, w[p + "post_layernorm.weight"], w[p + "post_layernorm.bias"], cfg["layer_norm_eps"])


def projected(w, x, p="vision_proj.mlp."):
    x = norm(x, w[p + "0.weight"], w[p + "0.bias"], 1e-5)
    return gelu(x @ w[p + "1.weight"].T + w[p + "1.bias"]) @ w[p + "3.weight"].T + w[p + "3.bias"]


def with_picture(w, V):
    """The language model's weights with the picture's vectors as extra words: a run of ids
    len(vocabulary), + 1, ... then stands for the picture."""
    E = w["model.embed_tokens.weight"]
    out = dict(w)
    out["lm_head.weight"] = w.get("lm_head.weight", E)
    out["model.embed_tokens.weight"] = np.concatenate([E, V.astype(E.dtype)])
    return out


def random_vision(rng, d_out):
    cfg = {"hidden_size": 24, "intermediate_size": 40, "num_hidden_layers": 2, "num_attention_heads": 3, "image_size": 32,
           "patch_size": 8, "layer_norm_eps": 1e-6, "hidden_act": "gelu_pytorch_tanh"}
    d, ff = 24, 40
    r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
    p = "vision_model."
    w = {p + "embeddings.patch_embedding.weight": r(d, 3, 8, 8) * 0.3, p + "embeddings.patch_embedding.bias": r(d),
         p + "embeddings.position_embedding.weight": r(16, d), p + "post_layernorm.weight": 1 + r(d), p + "post_layernorm.bias": r(d)}
    for l in range(2):
        q = f"{p}encoder.layers.{l}."
        for n in ("layer_norm1", "layer_norm2"):
            w[q + n + ".weight"], w[q + n + ".bias"] = 1 + r(d), r(d)
        for n, a, b in (("self_attn.q_proj", d, d), ("self_attn.k_proj", d, d), ("self_attn.v_proj", d, d),
                        ("self_attn.out_proj", d, d), ("mlp.fc1", ff, d), ("mlp.fc2", d, ff)):
            w[q + n + ".weight"], w[q + n + ".bias"] = r(a, b), r(a)
    j = {"vision_proj.mlp.0.weight": 1 + r(d), "vision_proj.mlp.0.bias": r(d), "vision_proj.mlp.1.weight": r(d_out, d),
         "vision_proj.mlp.1.bias": r(d_out), "vision_proj.mlp.3.weight": r(d_out, d_out), "vision_proj.mlp.3.bias": r(d_out)}
    return cfg, w, j


def make_models(tmp, rng):
    """A small random language model with its projector in tmp/m, its encoder in tmp/v."""
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 150)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    added = cl.SPECIAL + ["<|image_pad|>"]
    for t in added:
        vocab[t] = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    (tmp / "m").mkdir()
    (tmp / "v").mkdir()
    cfg, w = q3.make(rng, len(vocab), eos)
    cfg["image_ids"] = [vocab["<|image_pad|>"]]
    vcfg, vw, pw = random_vision(rng, cfg["hidden_size"])
    w = cl.save_model(tmp / "m", cfg, {**w, **pw}, f16=True)
    vw = cl.save_model(tmp / "v", {"model_type": "siglip_vision_model", **vcfg}, vw, f16=True)
    (tmp / "m" / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in added],
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}), encoding="utf-8")
    return cfg, w, vcfg, vw, vocab, ranks, eos, added


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(183)
    pictures = {"wide": rng.integers(0, 256, (45, 60, 3)), "grey": rng.integers(0, 256, (20, 26, 1)),
                "alpha": rng.integers(0, 256, (70, 33, 4)), "same": rng.integers(0, 256, (32, 32, 3))}
    question = "What is it?"
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        cfg, w, vcfg, vw, vocab, ranks, eos, added = make_models(tmp, rng)
        for f in ("llama.nn", "checked.nn", "vision.nn", "bert.nn", "bert_unicode.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        for name, a in pictures.items():
            pictures[name] = a = a.astype("uint8")
            png(tmp / f"{name}.png", a)
        lines = ["import llama", "import vision", "fn show(t: Tensor) {", "    var n = 1", "    var i = 0",
                 "    while i < t.rank {", "        n = n * t.shape[i]", "        i = i + 1", "    }", "    var out = []",
                 "    for x in reshape(t, [n]) { push(out, text(x)) }", '    print(join(out, " "))', "}",
                 f'llama.use("{tmp / "m"}")', f'vision.use("{tmp / "v"}", "{tmp / "m"}")',
                 f'let ids = vision.asked("{question}")', "print(ids)", "var at = 0",
                 "while ids[at] != vision.MARK[0] { at = at + 1 }", "let before = llama.run_on(ids, 0, {})[0]"]
        for name in pictures:
            lines += [f'let p_{name} = read("{tmp / name}.png")', f"show(vision.prepared(p_{name}))", f"show(vision.hidden(p_{name}))",
                      f"let v_{name} = vision.vectors_of(p_{name})", f"show(v_{name})",
                      f"llama.set_images([[at, v_{name}]])", "show(llama.run_on(ids, 0, {})[0])",
                      f"llama.set_images([[at, v_{name}]])", f"let r_{name} = llama.run_on(ids, {N}, llama.turn_stops())", f"print(r_{name})",
                      f'print(vision.describe(p_{name}, "{question}", {N}) == trim(llama.continuation(llama.T[0], ends_off(r_{name}))))']
        lines.insert(2, "fn ends_off(ids: list) -> list {\n    let stop = llama.turn_stops()\n    var out = []\n"
                        "    for i in ids { if i != llama.M[0].eos and not has(stop, i) { push(out, i) } }\n    return out\n}")
        lines += [
            # nothing of a picture stays behind
            "print(max(abs(llama.run_on(ids, 0, {})[0] - before)))",
            "llama.keep_caches(true)", "llama.set_images([[at, v_wide]])", "let r1 = llama.run_on(ids, 0, {})", "let k1 = llama.take_kept()",
            "print(len(k1), len(k1[0][0]), len(k1[0][1]))",
            # and a kept start of the same tokens is not used under a picture
            "let r2 = llama.run_on(ids, 0, {})", "let k2 = llama.take_kept()", "llama.keep_caches(false)",
            "llama.set_reuse([[len(ids) - 1, k2[0][1], k2[0][2]]])", "llama.set_images([[at, v_wide]])",
            "print(max(abs(llama.run_on(ids, 0, {})[0] - r1[0])))"]
        prog = tmp / "vision_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "check")], check=True, capture_output=True)
            runs["native"] = [str(tmp / "check")]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
    for k, o in outs.items():
        if o != outs["interpreter"]:
            print(f"DIFFER: {k} prints something else than the interpreter")
            bad += 1
    got = outs["interpreter"].splitlines()
    if len(got) != 1 + 6 * len(pictures) + 3:
        sys.exit("the Nunn program failed:\n" + outs["interpreter"][-3000:])
    ids = json.loads(got[0])
    mark = vocab["<|image_pad|>"]
    want_ids = cl.encode("<|im_start|>user\n" + "", vocab, ranks)
    ok = ids.count(mark) == 16 and ids[:len(want_ids)] == want_ids
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} the prompt: 16 <|image_pad|> in the user's turn, {len(ids)} tokens")
    at = ids.index(mark)
    V0 = w["model.embed_tokens.weight"].shape[0]
    seen = [V0 + i - at if at <= i < at + 16 else t for i, t in enumerate(ids)]
    nums = lambda s: np.array([float(x) for x in s.split()])
    try:
        from PIL import Image
    except ImportError:
        Image = None
    for i, (name, a) in enumerate(pictures.items()):
        px, hid, vec, scores, cont, said = got[1 + 6 * i:7 + 6 * i]
        X = prepared(a, 32)
        note = "Pillow not installed"
        fine = True
        if Image:
            im = Image.fromarray(a[:, :, 0] if a.shape[2] == 1 else a[:, :, :3])
            pil = np.asarray(im.resize((32, 32), Image.BILINEAR).convert("RGB")).transpose(2, 0, 1)
            far = np.abs((nums(px).reshape(3, 32, 32) + 1) * 127.5 - pil).max()
            fine = far < 1.5
            note = f"within {far:.2f} of 255 of Pillow's"
        H = encoder(vcfg, vw, X)
        P = projected(w, H)
        m = with_picture(w, P)
        want = cl.forward(cfg, m, seen)
        errs = [np.abs(nums(g).reshape(np.shape(t)) - t).max() / max(1.0, np.abs(t).max())
                for g, t in ((px, X), (hid, H), (vec, P), (scores, want))]
        path = []
        for _ in range(N):
            path.append(int(np.argmax(cl.forward(cfg, m, seen + path))))
            if path[-1] == eos or path[-1] in [vocab[t] for t in added]:
                break
        ok = fine and max(errs) < 1e-4 and cont == str(path) and said == "true"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {name} {a.shape}: picture within {errs[0]:.1e} ({note}), encoder {errs[1]:.1e}, projector "
              f"{errs[2]:.1e}, scores {errs[3]:.1e}, answer {'the same' if cont == str(path) else cont + ' want ' + str(path)}")
    ok = got[-3:] == ["0", "1 0 0", "0"]
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} no picture stays for the next run, in a kept cache or from one" + ("" if ok else f" {got[-3:]}"))
    print(f"{len(pictures)} pictures, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
