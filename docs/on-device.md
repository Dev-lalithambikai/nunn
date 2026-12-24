# Teaching and pooling models on your own devices

Everything here runs on the owner's devices; no text, model or number leaves them.
Decisions 121-133 in [README.md](README.md) give the details and the measurements.

## Teaching the built-in tiny model (`aios-train`)

Write what it should know as lines `fact|question|answer` (or plain lines):

    The owner's cat is called Tilu.|What is the owner's cat called?|It is called Tilu.

Then, keeping what it knew (add the old notes to the file too):

    aios-train me.txt tiny2.safetensors --from /usr/share/aios/ai/tiny.safetensors --answers --lora 4 --steps 200 --batch 8 --rate 0.01

- `--answers` trains on the answers only (supervised fine-tuning);
- `--lora R` trains small adapters instead of every weight;
- `--prefer prefs.txt` (lines `prompt|preferred answer|rejected answer`) teaches
  preferences (DPO with the preferred answer's own loss);
- `--bpe N text.txt tokenizer.json` learns a tokenizer from your own text.

## Teaching a real model (`aios-tune`)

LoRA adapters on a Llama-family model (SmolLM, Qwen2, Qwen3, MiniMind-3, MiniMind-3-MoE),
its published weights kept in 8 bits while the adapters learn:

    aios-tune models/SmolLM2-135M-Instruct me.txt tuned --answers --steps 30 --batch 1 --bits 8 --adapter-only

On a 135M model this takes about half a GiB. Sign the adapters like a model
(`aios-sign model tuned/lora.safetensors key`) and give them to the AI service:

    aios-ai ... models/SmolLM2-135M-Instruct notes.txt --no-router --adapter tuned/lora.safetensors

## Pooling devices (`aios-pool`)

A model too big for one device can be split by layers between two or more of your
devices on your home network. Once, on any device:

    aios-pool key > pool.key                     copy pool.key to every device (keep it secret)
    aios-pool split models/M worker-part 12 24          the worker's layers
    aios-pool split models/M head-part 0 12 --ends      the head's layers, embeddings and output

On the worker (its address on your network, e.g. 192.168.1.20):

    aios-pool serve worker-part tcp:192.168.1.20:7300 pool.key 12 24

On the head:

    aios-ai ... head-part notes.txt --no-router --pool tcp:192.168.1.20:7300,12,24 --pool-key pool.key

Only addresses on your own network are accepted, every connection starts with a fresh
post-quantum key exchange bound to the pool key, and every message is sealed: a device
without the key, or a changed message, is refused. The answers are exactly those of the
whole model on one machine.

## Reading PyTorch checkpoints

`read("model.pth")` reads a PyTorch checkpoint's tensors without running the pickle
inside it (a pickle can run any code; Nunn accepts only the names torch.save uses).
A crafted file is refused before it can cost much memory or time (decision 135).

## Running MiniMind's published checkpoints

MiniMind publishes some of its weights only as `.pth` files (for example
`full_sft_512.pth` in jingyaogong/MiniMind2-Pytorch). Put the file in a folder as
`model.pth`, beside MiniMind's `tokenizer.json` and a `config.json`; the folder is then
a model like any other (`aios-ai`, `aios-tune`, `aios-sign`). For MiniMind2-Small
(`*_512.pth`) the config is:

```json
{"hidden_size": 512, "intermediate_size": 1408, "num_attention_heads": 8,
 "num_key_value_heads": 2, "num_hidden_layers": 8, "rms_norm_eps": 1e-05,
 "rope_theta": 1000000.0, "vocab_size": 6400, "bos_token_id": 1, "eos_token_id": 2,
 "max_position_embeddings": 32768, "model_type": "minimind"}
```

Both of MiniMind's naming schemes work: the Hugging Face names of its current code and
MiniMind-3, and the older ones (`tok_embeddings`, `layers.0.attention.wq`, ...), whose
rotary positions Nunn rearranges so the model is exactly the same (decision 136).
MiniMind's mixture-of-experts checkpoints (`*_moe.pth`, with shared experts) do not run
yet.

## Asking about a picture

MiniMind-3V (Apache 2.0, about 160M weights in all) describes pictures on the device. Two
folders: `lm` with `config.json`, `tokenizer.json` and `pytorch_model.bin` of
jingyaogong/minimind-3v (saved as `model.pth`), and `enc` with `config.json` and
`model.safetensors` of jingyaogong/siglip2-base-p32-256-ve. Then:

    nunnc build aios/ai/aios-see.nn -o aios-see
    ./aios-see lm enc photo.png What is in this picture?

The picture must be a PNG (convert a JPEG first). It is a very small model: its makers say
it gets the gist of a picture and invents details (decision 183).
