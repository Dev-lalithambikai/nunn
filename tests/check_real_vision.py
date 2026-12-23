#!/usr/bin/env python3
"""MiniMind-3V, the published picture model (Apache 2.0), in aios/ai/vision.nn against
numpy (decision 183).

    python3 tests/check_real_vision.py MODEL ENCODER picture.png...

MODEL holds config.json, tokenizer.json and pytorch_model.bin saved as model.pth; ENCODER
is siglip2-base-p32-256-ve. For each picture: the encoder's output, the projected vectors
and the model's scores against numpy's from the same files (relative 1e-3), numpy's greedy
answer followed, and what the model says of it, printed for people to read. Peak memory
and time are printed too.
"""
import json, pathlib, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_real_model as real
import compare_vision as cv

ROOT, NUNNC = cv.ROOT, cv.NUNNC
QUESTIONS = ["Describe this picture.", "请描述这张图中的主要物体和场景。"]
N = 60


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    model, enc = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    pictures = [pathlib.Path(p).resolve() for p in sys.argv[3:]]
    from PIL import Image
    cfg, w = real.load(model)
    print("info the projector's weights:", {k: v.shape for k, v in w.items() if "vision_proj" in k})
    print("info config:", {k: v for k, v in cfg.items() if not isinstance(v, (list, dict)) or k == "image_ids"})
    vcfg = json.loads((enc / "config.json").read_text())
    vcfg = vcfg.get("vision_config", vcfg)
    for k, v in (("hidden_size", 768), ("num_hidden_layers", 12), ("num_attention_heads", 12), ("layer_norm_eps", 1e-6)):
        vcfg.setdefault(k, v)
    vw = real.read_safetensors(enc / "model.safetensors")
    vw = {k if k.startswith("vision_model.") else "vision_model." + k: v for k, v in vw.items()}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn", "vision.nn", "bert.nn", "bert_unicode.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama", "import vision", "fn show(t: Tensor) {", "    var out = []",
                 "    for x in t { push(out, text(x)) }", '    print(join(out, " "))', "}",
                 f'llama.use("{model}")', f'vision.use("{enc}", "{model}")', f"let ids = vision.asked({json.dumps(QUESTIONS[0])})",
                 "print(ids)", "var at = 0", "while ids[at] != vision.MARK[0] { at = at + 1 }"]
        for k, p in enumerate(pictures):
            lines += [f'let p{k} = read("{p}")', "let t{0} = clock()".format(k), f"let h{k} = vision.hidden(p{k})", f"print(clock() - t{k})",
                      f"show(h{k}[0])", f"show(h{k}[len(h{k}) - 1])", f"let v{k} = vision.vectors_of(p{k})", f"show(v{k}[0])",
                      f"llama.set_images([[at, v{k}]])", f"show(llama.run_on(ids, 0, {{}})[0])"]
            for q in QUESTIONS:
                lines += [f'print(replace(vision.describe(p{k}, {json.dumps(q, ensure_ascii=False)}, {N}), "\\n", " "))']
        lines += ['for line in lines(read("/proc/self/status")) {', '    if find(line, "VmHWM") == 0 { print(line) }', "}"]
        (tmp / "see.nn").write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run([str(NUNNC), "build", str(tmp / "see.nn"), "-o", str(tmp / "see")], check=True)
        r = subprocess.run([str(tmp / "see")], capture_output=True, text=True, timeout=3600)
        got = r.stdout.splitlines()
        per = 5 + len(QUESTIONS)
        if r.returncode or len(got) != 2 + per * len(pictures):
            sys.exit(f"DIFF the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    ids = json.loads(got[0])
    mark = cfg.get("image_ids", [12])[0]
    at, n = ids.index(mark), ids.count(mark)
    V0 = w["model.embed_tokens.weight"].shape[0]
    seen = [V0 + i - at if at <= i < at + n else t for i, t in enumerate(ids)]
    nums = lambda s: np.array([float(x) for x in s.split()])
    p = "vision_proj.mlp." if "vision_proj.mlp.0.weight" in w else "model.vision_proj.mlp."
    for k, path in enumerate(pictures):
        took, h0, h1, v0, scores, *said = got[1 + per * k:1 + per * (k + 1)]
        im = Image.open(path)
        H = cv.encoder(vcfg, vw, cv.prepared(np.asarray(im.convert("L"))[:, :, None] if im.mode == "L" else np.asarray(im.convert("RGB")), vcfg["image_size"]))
        P = cv.projected(w, H, p)
        want = real.forward(cfg, cv.with_picture(w, P), seen)
        errs = [np.abs(nums(g) - t).max() / np.abs(t).max() for g, t in ((h0, H[0]), (h1, H[-1]), (v0, P[0]), (scores, want))]
        ok = max(errs) < 1e-3
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {path.name}: encoder within {max(errs[:2]):.1e} ({took}), projector {errs[2]:.1e}, scores {errs[3]:.1e}")
        for q, a in zip(QUESTIONS, said):
            print(f"     {q} {a!r}")
    print(f"info {got[-1]}")
    print(f"{len(pictures)} pictures on {model.name}: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
