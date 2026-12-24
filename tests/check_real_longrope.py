#!/usr/bin/env python3
"""Phi-3's long rope (decision 180) on a real 128k model in aios/ai/llama.nn, against numpy.

    python3 tests/check_real_longrope.py <model folder>

The folder holds a published Phi-3 "longrope" model, e.g. Phi-3-mini-128k-instruct (MIT;
3.8B weights). It is too large in f32 for CI's runner, so Nunn runs it in 8 bits
(llama.load_bits: 3.9 GB) and numpy computes the same 8-bit model a matrix at a time,
straight from the files. Each prompt's scores must be numpy's (relative 1e-3 of the
largest), once as a short run (the short factors) and once as the start of a run that may
pass the original context (the long factors), and questions with known answers must be
answered. Peak memory and time are printed.
"""
import collections.abc, json, pathlib, struct, subprocess, sys, tempfile, time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_real_model as real  # noqa: E402
import compare_llama as ref  # noqa: E402

ROOT, NUNNC = real.ROOT, real.NUNNC
SCORED = ["Water boils at", "<|user|>\nName the largest planet.<|end|>\n<|assistant|>\n"]
ASKED = [("What is the capital of France? Answer in one word.", "Paris"), ("What is 7 times 6? Answer with the number.", "42")]


class Lazy(collections.abc.Mapping):
    """The model's weights in 8 bits (one scale a row) as numpy asks for them, one matrix in
    memory at a time, with Phi-3's fused matrices given under their unfused names."""

    def __init__(self, folder, cfg):
        index = folder / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        self.at, self.parts = {}, {}
        for f in files:
            with open(folder / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            for k, info in head.items():
                if k != "__metadata__":
                    self.at[k] = (folder / f, 8 + n, info)
        H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        hd, ff = cfg["hidden_size"] // H, cfg["intermediate_size"]
        for k in list(self.at):
            if k.endswith("self_attn.qkv_proj.weight"):
                a = k[:-len("qkv_proj.weight")]
                self.parts.update({a + "q_proj.weight": (k, 0, H * hd), a + "k_proj.weight": (k, H * hd, (H + KV) * hd),
                                   a + "v_proj.weight": (k, (H + KV) * hd, (H + 2 * KV) * hd)})
            if k.endswith("mlp.gate_up_proj.weight"):
                a = k[:-len("gate_up_proj.weight")]
                self.parts.update({a + "gate_proj.weight": (k, 0, ff), a + "up_proj.weight": (k, ff, 2 * ff)})
        self.last = ("", None)

    def __iter__(self):
        return iter([k for k in self.at if "qkv_proj" not in k and "gate_up_proj" not in k] + list(self.parts))

    def __len__(self):
        return len(list(iter(self)))

    def __contains__(self, k):
        return k in self.parts or (k in self.at and "qkv_proj" not in k and "gate_up_proj" not in k)

    def __getitem__(self, k):
        if k in self.parts:
            whole, a, b = self.parts[k]
            return self.read(whole)[a:b]
        return self.read(k)

    def read(self, k):
        if self.last[0] != k:
            path, base, info = self.at[k]
            assert info["dtype"] == "BF16", info["dtype"]
            a, b = info["data_offsets"]
            x = (np.fromfile(path, "<u2", (b - a) // 2, offset=base + a).astype("<u4") << 16).view("<f4").reshape(info["shape"])
            self.last = (k, ref.quantize_rows(x) if x.ndim >= 2 else x)
        return self.last[1]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = pathlib.Path(sys.argv[1]).resolve()
    cfg = json.loads((folder / "config.json").read_text())
    old, V = cfg["original_max_position_embeddings"], cfg["vocab_size"]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", f'llama.use_bits("{folder}", 8)', "var any = {}",
                 f"for i in 0..{V - 1} {{ any[i] = true }}", "let t0 = clock()"]
        # (any token stops a run after its first: its scores are the prompt's)
        for i, p in enumerate(SCORED):
            lines += [f"let ids{i} = llama.encode(llama.T[0], {json.dumps(p)})", f"print(ids{i})"]
            for n in (1, old):
                lines += [f'print(join(shown(llama.run_all(llama.M[0], [ids{i}], [{n}], [any])[0][1]), " "))']
        lines += ["let t1 = clock()"]
        for q, _ in ASKED:
            chat = f"<|user|>\n{q}<|end|>\n<|assistant|>\n"
            lines += [f'print(replace(llama.complete_turn({json.dumps(chat)}, 12), "\\n", " "))']
        lines += ["print(t1 - t0, clock() - t1)", 'for line in lines(read("/proc/self/status")) {',
                  '    if find(line, "VmHWM") == 0 { print(line) }', "}"]
        lines.insert(1, "fn shown(t: Tensor) -> list {\n    var out = []\n    for x in t { push(out, text(x)) }\n    return out\n}")
        prog = tmp / "long.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "long")], check=True)
        t = time.time()
        r = subprocess.run([str(tmp / "long")], capture_output=True, text=True, timeout=5400)
        got = r.stdout.splitlines()
        if r.returncode or len(got) != 3 * len(SCORED) + len(ASKED) + 2:
            sys.exit(f"DIFF the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        print(f"info {folder.name}: {time.time() - t:.0f} s with loading, scoring and answering took {got[-2]}, {got[-1]}")
    w = Lazy(folder, cfg)
    for i, p in enumerate(SCORED):
        ids = json.loads(got[3 * i])
        for j, (span, name) in enumerate(((len(ids), "short"), (len(ids) + old - 1, "long"))):
            want = ref.forward(dict(cfg, _span=span), w, ids)
            err = float(np.abs(np.array([float(x) for x in got[3 * i + 1 + j].split()]) - want).max() / np.abs(want).max())
            ok = err < 1e-3
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {p!r} ({len(ids)} tokens), {name} factors: scores within {err:.1e} of numpy's 8-bit model")
    for k, (q, a) in enumerate(ASKED):
        said = got[3 * len(SCORED) + k]
        ok = a in said
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {q!r}: {said!r}")
    print(f"long rope on {folder.name}: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
