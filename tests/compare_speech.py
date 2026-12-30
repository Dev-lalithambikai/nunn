#!/usr/bin/env python3
"""Speech to text (aios/ai/speech.nn, decisions 320 to 323) against numpy, on small random
models: a WAV file to one channel at 16 kHz, Kaldi's log mel energies, the Zipformer
encoder, TDT decoding with an LSTM, the text; whole and in 8 bits; recordings cut in
pieces; and models that are not what they say, each refused with its reason.

The numpy side is written from the definitions, frame by frame and moment by moment, and
shares nothing with the Nunn side but the names of the tensors. Random weights show that
the arithmetic is the one described, not that a published model's words come out: that
needs the model (docs/speech.md).

    python3 tests/compare_speech.py [--native]
"""
import json, pathlib, struct, subprocess, sys, tempfile, wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
RATE = 16000

CFG = {"feature_dim": 80, "encoder_dim": [16, 24, 32, 24], "num_encoder_layers": [1, 2, 1, 1], "downsampling_factor": [1, 2, 4, 2],
       "feedforward_dim": [16, 24, 32, 24], "num_heads": [2, 2, 4, 2], "cnn_module_kernel": [7, 5, 3, 5], "query_head_dim": 8,
       "value_head_dim": 6, "pos_head_dim": 4, "pos_dim": 12, "decoder_dim": 20, "decoder_layers": 1, "joiner_dim": 24,
       "vocab_size": 40, "blank_id": 0, "durations": [0, 1, 2, 3, 4]}
TOKENS = ["<blk>", "<unk>"] + [a + b for a in ("▁", "") for b in ("a", "the", "வா", "नम", "s", "ing", "é", "o", ".", ",", "Tea", "x", "y", "z",
                                                                 "ம்", "हि", "q", "I", "?")]


# ------------------------------------------------------------------ files

def save(path, w):
    head, at = {}, 0
    for k, v in w.items():
        n = v.size * 4
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + n]}
        at += n
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(v.astype("<f4").tobytes() for v in w.values()))


def wav(path, x, rate=RATE, width=2):
    """x: [samples] or [samples, channels], -1 to 1."""
    x = x if x.ndim == 2 else x[:, None]
    with wave.open(str(path), "wb") as f:
        f.setnchannels(x.shape[1]), f.setsampwidth(width), f.setframerate(rate)
        f.writeframes(np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes() if width == 2 else
                      np.clip(np.round(x * 128 + 128), 0, 255).astype("u1").tobytes())


def back(x):
    """What a 16-bit WAV file keeps of x."""
    return np.clip(np.round(x * 32768), -32768, 32767) / 32768


def make_model(rng, c):
    """Random weights, by the names and sizes of the published Zipformer."""
    w = {}
    r = lambda *s: (rng.standard_normal(s) * 0.7 / np.sqrt(max(1, np.prod(s[1:])))).astype("float32")

    def linear(n, a, b, bias=True):
        w[n + ".weight"] = r(b, a)
        if bias:
            w[n + ".bias"] = r(b) * 0.3

    def conv(n, *s):
        w[n + ".weight"], w[n + ".bias"] = r(*s), r(s[0]) * 0.3

    def norm(n, d):
        w[n + ".bias"], w[n + ".log_scale"] = r(d) * 0.2, np.array([rng.uniform(-0.3, 0.6)], "float32")

    e = "encoder_embed."
    conv(e + "conv.0", 8, 1, 3, 3), conv(e + "conv.4", 32, 8, 3, 3), conv(e + "conv.7", 128, 32, 3, 3)
    conv(e + "convnext.depthwise_conv", 128, 1, 7, 7), conv(e + "convnext.pointwise_conv1", 384, 128, 1, 1)
    conv(e + "convnext.pointwise_conv2", 128, 384, 1, 1)
    linear(e + "out", 128 * (((c["feature_dim"] - 1) // 2 - 1) // 2), c["encoder_dim"][0]), norm(e + "out_norm", c["encoder_dim"][0])
    for s, d in enumerate(c["encoder_dim"]):
        q, h, k = f"encoder.encoders.{s}.", c["num_heads"][s], c["cnn_module_kernel"][s]
        if c["downsampling_factor"][s] > 1:
            w[q + "downsample.bias"] = r(c["downsampling_factor"][s])
            w[q + "out_combiner.bypass_scale"] = rng.uniform(0.2, 1, d).astype("float32")
            q += "encoder."
        for l in range(c["num_encoder_layers"][s]):
            p = f"{q}layers.{l}."
            linear(p + "self_attn_weights.in_proj", d, h * (2 * c["query_head_dim"] + c["pos_head_dim"]))
            linear(p + "self_attn_weights.linear_pos", c["pos_dim"], h * c["pos_head_dim"], bias=False)
            for i in (1, 2, 3):
                ff = c["feedforward_dim"][s] * (i + 2) // 4
                linear(p + f"feed_forward{i}.in_proj", d, ff), linear(p + f"feed_forward{i}.out_proj", ff, d)
            linear(p + "nonlin_attention.in_proj", d, 3 * (d * 3 // 4)), linear(p + "nonlin_attention.out_proj", d * 3 // 4, d)
            for i in "12":
                v = h * c["value_head_dim"]
                linear(p + f"self_attn{i}.in_proj", d, v), linear(p + f"self_attn{i}.out_proj", v, d)
                linear(p + f"conv_module{i}.in_proj", d, 2 * d), conv(p + f"conv_module{i}.depthwise_conv", d, 1, k)
                linear(p + f"conv_module{i}.out_proj", d, d)
            norm(p + "norm", d)
            for b in ("bypass", "bypass_mid"):
                w[p + b + ".bypass_scale"] = rng.uniform(0.2, 1, d).astype("float32")
    w["encoder.downsample_output.bias"] = r(2)
    k = c["decoder_dim"]
    w["decoder.embedding.weight"] = rng.standard_normal((c["vocab_size"], k)).astype("float32")
    for l in range(c["decoder_layers"]):
        for n in ("ih", "hh"):
            w[f"decoder.rnn.weight_{n}_l{l}"], w[f"decoder.rnn.bias_{n}_l{l}"] = 5 * r(4 * k, k), r(4 * k)
    linear("joiner.encoder_proj", max(c["encoder_dim"]), c["joiner_dim"])
    linear("joiner.decoder_proj", k, c["joiner_dim"])
    linear("joiner.output_linear", c["joiner_dim"], c["vocab_size"] + len(c["durations"]))
    return w


def talkative(ref, x):
    """Joiner weights with which the model says many different things about x, what it
    said before mattering as much as what it hears: a random one says one piece for ever."""
    w, e = ref.w, ref.encode(fbank(x, ref.c["feature_dim"]))
    W = w["joiner.encoder_proj.weight"] / (e @ w["joiner.encoder_proj.weight"].T).std(0)[:, None]
    new = {"joiner.encoder_proj.weight": W, "joiner.encoder_proj.bias": -(e @ W.T).mean(0), "joiner.decoder_proj.weight":
           w["joiner.decoder_proj.weight"] * 6, "joiner.decoder_proj.bias": w["joiner.decoder_proj.bias"] * 0,
           "joiner.output_linear.bias": w["joiner.output_linear.bias"] * 0}
    new["joiner.output_linear.bias"][ref.c["blank_id"]] = 0.8
    w.update({k: v.astype("float32").astype("float64") for k, v in new.items()})
    return {k: v.astype("float32") for k, v in w.items()}


# ------------------------------------------------------------------ the reference

def fbank(x, bands):
    n, out = len(x), []
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    m = lambda f: 1127 * np.log(1 + f / 700)
    ends = m(20) + np.arange(bands + 2) * (m(7600) - m(20)) / (bands + 1)
    freq = m(np.arange(256) * RATE / 512)
    for t in range((n + 80) // 160):
        i = np.arange(400) + 160 * t - 120
        while (i < 0).any() or (i >= n).any():
            i = np.where(i < 0, -1 - i, i)
            i = np.where(i >= n, 2 * n - 1 - i, i)
        f = x[i] - x[i].mean()
        f = np.concatenate([[f[0] - 0.97 * f[0]], f[1:] - 0.97 * f[:-1]]) * window
        power = np.abs(np.fft.rfft(f, 512)[:256]) ** 2
        row = []
        for b in range(bands):
            l, c, r = ends[b:b + 3]
            row.append((power * np.where((freq > l) & (freq < r), np.where(freq <= c, (freq - l) / (c - l), (r - freq) / (r - c)), 0)).sum())
        out.append(np.log(np.maximum(row, 1.1920929e-7)))
    return np.array(out)


swoosh = lambda x, a, b: np.logaddexp(0, x - a) - 0.08 * x - b
SL, SR = (lambda x: swoosh(x, 4, 0.035)), (lambda x: swoosh(x, 1, 0.313261687))
sig = lambda x: 1 / (1 + np.exp(-x))


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def conv2d(x, W, b, stride, pad, groups=1):
    """[C, T, F], from the definition."""
    x = np.pad(x, ((0, 0), (pad[0],) * 2, (pad[1],) * 2))
    kh, kw = W.shape[2:]
    v = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), (1, 2))[:, ::stride[0], ::stride[1]]
    if groups > 1:
        return np.einsum("cthij,cij->cth", v, W[:, 0]) + b[:, None, None]
    return np.einsum("cthij,ocij->oth", v, W) + b[:, None, None]


class Ref:
    def __init__(self, c, w):
        self.c, self.w = c, {k: v.astype("float64") for k, v in w.items()}

    def lin(self, n, x):
        return x @ self.w[n + ".weight"].T + self.w[n + ".bias"]

    def norm(self, n, x):
        return x / np.sqrt(((x - self.w[n + ".bias"]) ** 2).mean(-1, keepdims=True)) * np.exp(self.w[n + ".log_scale"])

    def embed(self, m):
        w, e = self.w, "encoder_embed."
        cv = lambda n, x, *a: conv2d(x, w[e + n + ".weight"], w[e + n + ".bias"], *a)
        x = SR(cv("conv.0", m[None], (1, 1), (0, 1)))
        x = SR(cv("conv.4", x, (2, 2), (0, 0)))
        x = SR(cv("conv.7", x, (1, 2), (0, 0)))
        y = cv("convnext.depthwise_conv", x, (1, 1), (3, 3), 128)
        x = x + cv("convnext.pointwise_conv2", SL(cv("convnext.pointwise_conv1", y, (1, 1), (0, 0))), (1, 1), (0, 0))
        return self.norm(e + "out_norm", self.lin(e + "out", x.transpose(1, 0, 2).reshape(x.shape[1], -1)))

    def positions(self, n):
        d = self.c["pos_dim"]
        x = np.arange(-(n - 1), n)
        a = np.arctan(np.sqrt(d) * np.sign(x) * np.log(np.abs(x) / np.sqrt(d) + 1) / (d / (2 * np.pi)))
        out = np.zeros((2 * n - 1, d))
        for k in range(d // 2):
            out[:, 2 * k], out[:, 2 * k + 1] = np.cos(a * (k + 1)), np.sin(a * (k + 1))
        out[:, -1] = 1
        return out

    def layer(self, p, x, H, K):
        c, n = self.c, len(x)
        q, v, ps = c["query_head_dim"], c["value_head_dim"], c["pos_head_dim"]
        y = self.lin(p + "self_attn_weights.in_proj", x)
        E = self.positions(n) @ self.w[p + "self_attn_weights.linear_pos.weight"].T
        A = np.zeros((H, n, n))
        for h in range(H):
            Q, Ky, P = y[:, h * q:h * q + q], y[:, (H + h) * q:(H + h + 1) * q], y[:, 2 * H * q + h * ps:2 * H * q + (h + 1) * ps]
            for i in range(n):
                for j in range(n):
                    A[h, i, j] = Q[i] @ Ky[j] + P[i] @ E[j - i + n - 1, h * ps:(h + 1) * ps]
        A = softmax(A)
        ff = lambda i, z: self.lin(p + f"feed_forward{i}.out_proj", SL(self.lin(p + f"feed_forward{i}.in_proj", z)))

        def attend(i, z):
            V = self.lin(p + f"self_attn{i}.in_proj", z).reshape(n, H, v)
            return self.lin(p + f"self_attn{i}.out_proj", np.einsum("hij,jhv->ihv", A, V).reshape(n, H * v))

        def conv(i, z):
            a, b = np.split(self.lin(p + f"conv_module{i}.in_proj", z), 2, -1)
            g = np.pad(a * sig(b), ((K // 2,) * 2, (0, 0)))
            k = self.w[p + f"conv_module{i}.depthwise_conv.weight"][:, 0].T
            g = np.array([(g[t:t + K] * k).sum(0) for t in range(n)]) + self.w[p + f"conv_module{i}.depthwise_conv.bias"]
            return self.lin(p + f"conv_module{i}.out_proj", SR(g))

        by = lambda name, a, b: a + (b - a) * self.w[p + name + ".bypass_scale"]
        z = x + ff(1, x)
        s, a, b = np.split(self.lin(p + "nonlin_attention.in_proj", z), 3, -1)
        z = z + self.lin(p + "nonlin_attention.out_proj", A[0] @ (np.tanh(s) * a) * b)
        z = z + attend(1, z)
        z = z + conv(1, z)
        z = z + ff(2, z)
        z = by("bypass_mid", x, z)
        z = z + attend(2, z)
        z = z + conv(2, z)
        z = z + ff(3, z)
        return by("bypass", x, self.norm(p + "norm", z))

    def down(self, n, x, k):
        s = softmax(self.w[n + ".bias"])
        x = np.concatenate([x, np.repeat(x[-1:], -len(x) % k, 0)])
        return np.einsum("tkd,k->td", x.reshape(-1, k, x.shape[1]), s)

    def encode(self, m):
        c, x, outs = self.c, self.embed(m), []
        for s, d in enumerate(c["encoder_dim"]):
            x = np.pad(x, ((0, 0), (0, max(0, d - x.shape[1]))))[:, :d]
            k, q, y = c["downsampling_factor"][s], f"encoder.encoders.{s}.", x
            if k > 1:
                y = self.down(q + "downsample", x, k)
            for l in range(c["num_encoder_layers"][s]):
                y = self.layer(f"{q}{'encoder.' if k > 1 else ''}layers.{l}.", y, c["num_heads"][s], c["cnn_module_kernel"][s])
            if k > 1:
                y = x + (np.repeat(y, k, 0)[:len(x)] - x) * self.w[q + "out_combiner.bypass_scale"]
            x = y
            outs.append(x)
        full = np.zeros((len(x), max(c["encoder_dim"])))
        for y in outs:      # a later stack writes over an earlier one's channels
            full[:, :y.shape[1]] = y
        return self.down("encoder.downsample_output", full, 2)

    def lstm(self, state, i):
        w, x, new = self.w, self.w["decoder.embedding.weight"][i], []
        for l, (h, c) in enumerate(state):
            i_, f, g, o = np.split(w[f"decoder.rnn.weight_ih_l{l}"] @ x + w[f"decoder.rnn.bias_ih_l{l}"] + w[f"decoder.rnn.weight_hh_l{l}"] @ h
                                   + w[f"decoder.rnn.bias_hh_l{l}"], 4)
            c = sig(f) * c + sig(i_) * np.tanh(g)
            x = sig(o) * np.tanh(c)
            new.append((x, c))
        return x, new

    def decode(self, enc, state=None):
        c, V = self.c, self.c["vocab_size"]
        z = np.zeros(c["decoder_dim"])
        x, mem = state or self.lstm([(z, z)] * c["decoder_layers"], c["blank_id"])
        e, ids, t, here = self.lin("joiner.encoder_proj", enc), [], 0, 0
        while t < len(e):
            y = self.lin("joiner.output_linear", np.tanh(e[t] + self.lin("joiner.decoder_proj", x)))
            i, m = int(y[:V].argmax()), c["durations"][int(y[V:].argmax())]
            if i != c["blank_id"]:
                ids.append(i)
                x, mem = self.lstm(mem, i)
                here += 1
            if i == c["blank_id"] or here >= 10:
                m = max(m, 1)
            here = 0 if m else here
            t += m
        return ids, (x, mem)

    def heard(self, x):
        x, ids, state = x.copy(), [], None
        while True:
            n = len(x)
            if n > 20 * RATE:
                near = x[15 * RATE:20 * RATE].reshape(50, 1600)
                n = 15 * RATE + int((near ** 2).sum(1).argmin()) * 1600 + 800
            y = np.pad(x[:n], (0, max(0, 4000 - n)))
            got, state = self.decode(self.encode(fbank(y, self.c["feature_dim"])), state)
            ids += got
            x = x[n:]
            if not len(x):
                return ids, "".join(p for p in (TOKENS[i] for i in ids) if p[0] != "<").replace("▁", " ").strip()


def speechlike(rng, seconds):
    """Harmonics that come and go, and a little noise."""
    t = np.arange(int(seconds * RATE)) / RATE
    f = 110 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f) / RATE
    x = sum(np.sin(k * phase) / k * (0.5 + 0.5 * np.sin(2 * np.pi * (1.3 + 0.37 * k) * t + k)) for k in range(1, 20))
    return back(0.15 * x * np.clip(np.sin(2 * np.pi * 0.9 * t) + 0.6, 0, 1) + 0.003 * rng.standard_normal(len(t)))


def main():
    native, bad = "--native" in sys.argv, 0
    rng = np.random.default_rng(321)

    def check(ok, what):
        nonlocal bad
        bad += not ok
        print(("ok   " if ok else "DIFF ") + what)

    configs = {"m1": CFG, "m2": CFG | {"encoder_dim": [24, 16, 20], "num_encoder_layers": [1, 1, 1], "downsampling_factor": [1, 2, 1],
                                       "feedforward_dim": [20, 16, 16], "num_heads": [1, 2, 2], "cnn_module_kernel": [3, 31, 5],
                                       "feature_dim": 40, "decoder_layers": 2, "durations": [0, 1, 2], "blank_id": 39}}
    clips = {"short": speechlike(rng, 0.13), "one": speechlike(rng, 1.37), "three": speechlike(rng, 3.02),
             "long": speechlike(rng, 23.5), "silent": np.zeros(8000)}
    refs = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("speech.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")

        def folder(name, c, w, tokens=TOKENS):
            d = tmp / name
            d.mkdir()
            (d / "config.json").write_text(json.dumps(c))
            (d / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
            save(d / "model.safetensors", w)
        for name, c in configs.items():
            refs[name] = Ref(c, make_model(rng, c))
            w = talkative(refs[name], clips["three"])
            folder(name, c, w, TOKENS if name == "m1" else {p: i for i, p in enumerate(TOKENS)})
        for name, x in clips.items():
            wav(tmp / f"{name}.wav", x)
        # the same second of three tones, recorded in other ways
        def tones(rate):
            t = np.arange(rate) / rate
            return 0.2 * np.sin(2 * np.pi * 300 * t) + 0.2 * np.sin(2 * np.pi * 1234 * t + 1) + 0.1 * np.sin(2 * np.pi * 3100 * t)
        ways = {f"r{r}": (r, tones(r)) for r in (8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000)}
        for name, (r, x) in ways.items():
            wav(tmp / f"{name}.wav", x, r)
        wav(tmp / "stereo.wav", np.stack([tones(48000) + 0.1, tones(48000) - 0.1], 1), 48000)
        hiss = 0.4 * np.sin(2 * np.pi * 11000 * np.arange(48000) / 48000)       # above what 16 kHz can hold: must go, not fold
        wav(tmp / "hiss.wav", hiss, 48000)
        wav(tmp / "odd.wav", tones(16001), 16001)
        wav(tmp / "low.wav", tones(8000)[:4000], 4000)
        wav(tmp / "none.wav", np.zeros(0))
        # models that are not what they say
        c, w = configs["m1"], make_model(rng, configs["m1"])
        k = "encoder.encoders.1.encoder.layers.0.norm.bias"
        wrong = {"missing": (c, {a: b for a, b in w.items() if a != k}, TOKENS, "has no " + k),
                 "sizes": (c, w | {k: w[k][:-1]}, TOKENS, k + " has other sizes"),
                 "extra": (c, w | {"lang_embed": w[k]}, TOKENS, "does not know: lang_embed"),
                 "tokens": (c, w, TOKENS[:-1], "does not hold the 40 pieces"),
                 "numbers": (c, w, TOKENS[:-1] + [3], "does not hold the 40 pieces"),
                 "even": (c | {"cnn_module_kernel": [7, 5, 4, 5]}, w, TOKENS, "must be odd"),
                 "stacks": (c | {"num_heads": [2, 2]}, w, TOKENS, "num_heads does not have a number for each stack"),
                 "zero": (c | {"downsampling_factor": [1, 0, 4, 2]}, w, TOKENS, "downsampling_factor holds a number"),
                 "huge": (c | {"encoder_dim": [4096] * 4, "num_encoder_layers": [64] * 4}, w, TOKENS, "too large"),
                 "nothing": ({}, w, TOKENS, "has no feature_dim"), "blank": (c | {"blank_id": 40}, w, TOKENS, "blank_id is not a piece"),
                 "never": (c | {"durations": [-1]}, w, TOKENS, "durations holds a number")}
        for name, (c_, w_, t_, _) in wrong.items():
            folder(name, c_, w_, t_)
        lines = ["import speech", "fn show(t: Tensor) {", "    var out = []", "    for x in reshape(t, [t.size]) { push(out, text(x)) }",
                 '    print(join(out, " "))', "}"]
        for name in [*ways, "stereo", "hiss"]:
            lines.append(f'show(speech.mono(read("{tmp / name}.wav")))')
        lines += [f'print(speech.refused(read("{tmp / n}.wav")))' for n in ("odd", "low", "one")] + ['print(speech.refused("text"))']
        for m, c in configs.items():
            lines += [f'print("use:", speech.use("{tmp / m}", 0))']
            for n in ("one", "three"):
                lines += [f'let f_{m}_{n} = speech.features(speech.mono(read("{tmp / n}.wav")), {c["feature_dim"]})', f"show(f_{m}_{n})",
                          f"let e_{m}_{n} = speech.encoded(f_{m}_{n})", f"show(e_{m}_{n})", f"print(speech.decoded(e_{m}_{n}, speech.start())[0])"]
            lines += [f'print(speech.heard(read("{tmp / n}.wav")))' for n in [*clips, "none"]]
        lines += [f'print("use:", speech.use("{tmp / "m1"}", 8))', "show(speech.encoded(f_m1_three))"]
        lines += [f'print(speech.use("{tmp / n}", 0))' for n in wrong] + [f'print(speech.use("{tmp / "nowhere"}", 0))']
        prog = tmp / "speech_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)], "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "check")], check=True)
            runs["native"] = [str(tmp / "check")]
        outs = {}
        for name, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3000)
            outs[name] = (r.stdout + r.stderr).splitlines()
    nums = lambda s: np.array([float(v) for v in s.split()])
    far = lambda a, b: np.abs(a - b).max() / max(1, np.abs(b).max()) if a.size == b.size else np.inf
    want = {}
    for m, ref in refs.items():
        for n in ("one", "three"):
            f = fbank(clips[n], ref.c["feature_dim"])
            e = ref.encode(f)
            want[m, n] = f, e, ref.decode(e)[0]
        for n in clips:
            want[m, n, "heard"] = ref.heard(clips[n])
        want[m, "none", "heard"] = [], ""
    for how, got in outs.items():
        print(f"== {how}")
        expect = len(ways) + 2 + 4 + 2 * (1 + 6 + len(clips) + 1) + 2 + len(wrong) + 1
        if len(got) != expect:
            print("\n".join(l[:300] for l in got[-12:]))
            check(False, f"the Nunn program printed {len(got)} lines, not {expect}")
            continue
        got = iter(got)
        clean = tones(RATE)
        for name in [*ways, "stereo"]:
            y = nums(next(got))
            err = np.abs(y[400:-400] - clean[400:-400]).max() if len(y) == RATE else np.inf
            check(err < 2e-3, f"{name}: {len(y)} samples, within {err:.1e} of the tones at 16 kHz")
        y = np.abs(nums(next(got))[400:-400]).max()
        check(y < 2e-3, f"11 kHz is gone, not folded: {y:.1e} left of 0.4")
        check("16001" in next(got), "16001 samples a second: refused")
        check("4000" in next(got), "4000 samples a second: refused")
        check(next(got) == "" and next(got) == "this is not a sound", "an ordinary recording: nothing against it; a text: not a sound")
        for m in refs:
            check(next(got).strip() == "use:", f"{m} loads")
            for n in ("one", "three"):
                f, e, ids = want[m, n]
                a, b = far(nums(next(got)), f.T.reshape(-1)), far(nums(next(got)), e.T.reshape(-1))
                g = json.loads(next(got))
                check(a < 1e-4 and b < 2e-4 and g == ids,
                      f"{m} {n}: features within {a:.1e}, encoder {b:.1e}, {len(ids)} pieces the same, {len(set(ids))} kinds")
            for n in [*clips, "none"]:
                ids, t = want[m, n, "heard"]
                g = next(got)
                check(g == t and (n != "long" or len(set(ids)) >= 10), f"{m} {n}: {len(ids)} pieces, {len(set(ids))} kinds: {t[:40]!r}" + ("" if g == t else f" got {g[:60]!r}"))
        next(got)
        e = want["m1", "three"][1].T.reshape(-1)
        err = np.linalg.norm(nums(next(got)) - e) / np.linalg.norm(e)
        check(1e-6 < err < 0.05, f"8 bits: the encoder within {err:.1%}")
        for n, (*_, why) in wrong.items():
            g = next(got)
            check(why in g, f"refused, {n}: {g}")
        check("there is no config.json" in next(got), "no such folder")
    print(f"{len(outs)} ways of running Nunn: {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
