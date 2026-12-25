"""The inputs of the benchmark, made the same every time: inputs.py OUT [MODEL FOLDER]

OUT/mat1024.safetensors, OUT/mat1000.safetensors   two square f32 matrices each: 1024 is
                      a power of two, which is unkind to programs that walk down a column
OUT/words.txt         a million words, 20,000 different ones, frequent ones far more often
OUT/model/            without a model folder: a model with exactly the shape and file format
                      of SmolLM2-135M-Instruct and random weights. The arithmetic, and so
                      the time, is the same as for the real one; the text means nothing.
OUT/ids.txt           the prompt's token ids: PROMPT through the real tokenizer, or as many
                      random ids for the random model
"""
import json
import pathlib
import random
import sys

import numpy as np

import tensors

TOKENS = 128
PROMPT = """The monsoon reaches the southern coast in the first week of June, and with it the whole rhythm of the
village changes. Farmers who have waited since April begin to plough, the tanks behind the temple fill, and children
walk to school with their shoes in their hands. Rain is measured every morning in a brass cup, and the number is
written on the wall of the panchayat office, where records go back more than ninety years. In 1994, the wettest year,
the cup was emptied four times before noon. The old records matter, because they show that the rains now arrive later
and leave sooner than they did, and that a single day can bring what once fell in a week. This year the village wants
to use them to decide what to plant, and so the first question they asked was"""


def random_model(folder):
    # the shape published in SmolLM2-135M-Instruct's config.json
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 576, "intermediate_size": 1536,
           "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3, "vocab_size": 49152,
           "rms_norm_eps": 1e-05, "rope_theta": 100000, "tie_word_embeddings": True, "eos_token_id": 2,
           "torch_dtype": "bfloat16", "hidden_act": "silu", "max_position_embeddings": 8192}
    d, ff, kv = 576, 1536, 3 * 64
    rng = np.random.default_rng(135)
    mat = lambda r, c: (rng.standard_normal((r, c), "f4") / np.float32(c ** 0.5))
    w = {"model.embed_tokens.weight": mat(49152, d), "model.norm.weight": np.ones(d, "f4")}
    for l in range(30):
        p = f"model.layers.{l}."
        w[p + "input_layernorm.weight"] = np.ones(d, "f4")
        w[p + "post_attention_layernorm.weight"] = np.ones(d, "f4")
        for n, r, c in (("self_attn.q_proj", d, d), ("self_attn.k_proj", kv, d), ("self_attn.v_proj", kv, d),
                        ("self_attn.o_proj", d, d), ("mlp.gate_proj", ff, d), ("mlp.up_proj", ff, d),
                        ("mlp.down_proj", d, ff)):
            w[p + n + ".weight"] = mat(r, c)
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    tensors.write(folder / "model.safetensors", w, bf16=True)


def main():
    out = pathlib.Path(sys.argv[1])
    rng = np.random.default_rng(1024)
    for n in (1024, 1000):
        tensors.write(out / f"mat{n}.safetensors", {k: rng.standard_normal((n, n), "f4") for k in "ab"})
    r = random.Random(1)
    vocab = sorted({"".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=r.randint(2, 10))) for _ in range(20000)})
    r.shuffle(vocab)
    ws = [w.capitalize() if r.random() < 0.1 else w
          for w in r.choices(vocab, [1 / (i + 1) for i in range(len(vocab))], k=1000000)]
    (out / "words.txt").write_text("".join(" ".join(ws[i:i + 10]) + "\n" for i in range(0, len(ws), 10)))
    if len(sys.argv) > 2:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        import check_real_model as real
        ids = real.encode(PROMPT.replace("\n", " "), *real.tokenizer(pathlib.Path(sys.argv[2])))[:TOKENS]
        assert len(ids) == TOKENS, len(ids)
    else:
        random_model(out / "model")
        ids = [r.randrange(3, 49152) for _ in range(TOKENS)]
    (out / "ids.txt").write_text(" ".join(map(str, ids)))


main()
