#!/usr/bin/env python3
"""Seconds of work for each second of speech, and the most memory, of aios-hear with a
random model as large as TinyASR's English one: 60 million numbers or so, 15 layers in 6
stacks (the Zipformer paper's middle sizes; the published ones may differ). The encoder's
work does not depend on what the numbers are; the decoder's depends on how much is said,
so the random model says 25 pieces a second, more than anyone.

    python3 tests/speed/speech.py [seconds of speech, default 60]
"""
import json, os, pathlib, subprocess, sys, tempfile, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import compare_speech as cs

CFG = {"feature_dim": 80, "encoder_dim": [192, 256, 384, 512, 384, 256], "num_encoder_layers": [2, 2, 2, 4, 3, 2],
       "downsampling_factor": [1, 2, 4, 8, 4, 2], "feedforward_dim": [512, 768, 1024, 1536, 1024, 768], "num_heads": [4, 4, 4, 8, 4, 4],
       "cnn_module_kernel": [31, 31, 15, 15, 15, 31], "query_head_dim": 32, "value_head_dim": 12, "pos_head_dim": 4, "pos_dim": 48,
       "decoder_dim": 512, "decoder_layers": 1, "joiner_dim": 512, "vocab_size": 4096, "blank_id": 0, "durations": [0, 1, 2, 3, 4]}


def measure(tmp, seconds):
    for bits in (0, 8):
        for threads in sorted({1, min(2, os.cpu_count())}):
            took = {}
            for n in ("short", "long"):
                t = time.time()
                p = subprocess.Popen([str(tmp / "hear"), str(tmp / "m"), str(tmp / f"{n}.wav"), *(["--bits", "8"] if bits else [])],
                                     stdout=subprocess.PIPE, env=os.environ | {"NUNN_THREADS": str(threads)})
                out = p.stdout.read()
                _, status, use = os.wait4(p.pid, 0)
                assert status == 0 and len(out) > 3, out[-500:]
                took[n] = time.time() - t
            print(f"{'8 bits' if bits else 'f32   '} {threads} thread(s): {(took['long'] - took['short']) / (seconds - 0.3):.3f} s for a second of speech, "
                  f"{took['short']:.1f} s to start, at most {use.ru_maxrss / 1024:.0f} MB", flush=True)


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = np.random.default_rng(1)
    w = cs.make_model(rng, CFG)
    # always piece 5, then one moment on
    w["joiner.output_linear.weight"][:] = 0
    b = w["joiner.output_linear.bias"]
    b[:] = 0
    b[5], b[4096 + 1] = 1, 1
    print(f"{sum(v.size for v in w.values()) / 1e6:.1f} million numbers", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "m").mkdir()
        (tmp / "m" / "config.json").write_text(json.dumps(CFG))
        (tmp / "m" / "tokens.json").write_text(json.dumps([f"▁{i}" for i in range(4096)]))
        cs.save(tmp / "m" / "model.safetensors", w)
        subprocess.run([str(cs.NUNNC), "build", str(ROOT / "aios" / "ai" / "aios-hear.nn"), "-o", str(tmp / "hear")], check=True)
        cs.wav(tmp / "short.wav", cs.speechlike(rng, 0.3))
        cs.wav(tmp / "long.wav", cs.speechlike(rng, seconds))
        # (from a fresh process: a child's peak memory starts at its parent's, and this one held the model)
        subprocess.run([sys.executable, __file__, "--measure", str(tmp), str(seconds)], check=True)


if __name__ == "__main__":
    measure(pathlib.Path(sys.argv[2]), float(sys.argv[3])) if sys.argv[1:2] == ["--measure"] else main()
