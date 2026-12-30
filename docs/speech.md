# Speech to text

The founder asked on 30 Dec 2026 for Telegram's TinyASR voice model in AIOS.

## The licence (looked at on 30 Dec 2026)

**Apache 2.0, for the code and for the weights**, since 29 Dec 2026. Before, both were
GPL-3.0-or-later, which is why reports disagree.

| What | Pinned revision | What it says |
| --- | --- | --- |
| Weights: huggingface.co/TelegramMessenger/TinyASR (INT4 packs in `models/`, float32 in `checkpoints/`) | `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` | Licence tag `apache-2.0`; LICENSE replaced in `044d057f3a5b9145c0ffd9a4db7f9353ddf376b7` (35.1 kB of GPL before, 11.4 kB now); LICENSE-EXCEPTION.md is gone |
| Code: github.com/dkaraush/tinyasr | `ded454fb883c967cbb970a866170ada4b7f85fc9` | "License update from GPL-v3 to Apache 2.0": Cargo.toml, LICENSE and README changed, the exception for app stores removed |

- The owner of both says so himself: "tinyasr has now Apache 2.0 license" (Hugging Face,
  discussion 8, 29 Dec) and, asked about code and weights, that the licence was changed to
  Apache 2.0 and people are free to use it (GitHub, issue 80, 30 Dec).
- The weight files are those of the first release (`444b8ff30da9237f4b0e9532bf483d158dde40cb`):
  only the licence over them changed. So pin the revision above, not the first one.
- What Apache 2.0 asks when AIOS gives the weights to anyone: the licence text goes along,
  notices are kept, changed files say they were changed. It gives no right to the names
  Telegram or TinyASR beyond saying where the model comes from.
- Still the old way: the crate on crates.io is reported to be GPL-3.0. We use no crate.
- The training data (YODAS v3) is CC BY 3.0; Silero VAD, which we do not use, is MIT.

How sure: read through a web reader's copies of the pages, the tag, the file sizes and the
owner's words, not the LICENSE file's text itself (see "What stopped" below). Whoever first
downloads the weights should look that LICENSE at the pinned revision is Apache 2.0's.

The float32 packs that matter here, from the publisher's `checkpoints/manifest.json` (read
on 30 Dec; the copy was of 27 Dec, the files have not changed since the first release):

| Pack | Encoder | Weights | Bytes | SHA-256 of the tensors' file |
| --- | --- | --- | --- | --- |
| `en-ru-uk` (English) | Zipformer | original | 264887600 | `e5c47d158af0c31fe0dde7471876b967f6b0cadb99964caa9e2e3108dc72f461` |
| `hi-mr-ur` (Hindi) | Zipformer | made from INT4 | 245883824 | `2f3c4b5885386a377d421587c90b092e04ffafe73b671742b04de5ee9bc6c2ef` |
| `ta-te-kn-ml` (Tamil, Telugu, Kannada, Malayalam) | **Zapformer** | original | 282994548 | `659c8db80998e4ba836fe290c72e25909d071d16c87775059fc07ad1c1b4c277` |

## What works, and what does not yet

**No published model has been run. No word of real speech has been recognised, and there is
no word error rate.** The engine is written and right on random models of the paper's kind.

| Part | State |
| --- | --- |
| WAV, 8 to 192 kHz, 8 or 16 bits, any channels, to 16 kHz mono | done, within 0.002 % of the tones it should give |
| Log mel energies as Kaldi defines them, 80 bands | done, = numpy |
| Zipformer encoder (arXiv 2310.11230), LSTM decoder, TDT greedy decoding, cutting long recordings | done, = numpy on random models, f32; the encoder within 1 % in 8 bits |
| `aios-listen FILE.wav` in a petal without network | done, attacked (tests/attack/fuzz_speech.py) |
| TinyASR's own additions to Zipformer | **missing**, see below |
| Zapformer, and so Tamil | **missing** |
| INT4 files (`.tzf.gz`), beam search, live text, a download command | not begun: first f32 must be right |

### What stopped

The machine this was written on may not reach huggingface.co, and having CI fetch from
there in its place was refused by the session's safety check. The web reader showed the
model's pages but not `config.json` or the names of the tensors. So the engine has settings
and names of its own choosing, those of the published Zipformer, and what is known to
differ in TinyASR is not guessed at:

- a language is chosen for each recording, by vectors the model holds for each language
  (one for the encoder, one with which the decoder starts) and by the pieces it may use;
- the convolutions are probably split in a part that looks back and one that looks at the
  whole piece (kernels of 16 and 31, 8 and 15), as in Zipformer for live use;
- Zapformer is a later design by the Zipformer authors; no paper on it was found.

Given a published pack, `speech.use()` refuses it and names the first setting or tensor it
does not know. It never runs a model it only nearly understands.

### Next, once the files can be read

1. Allow `huggingface.co` in the network settings of the sessions (or put `config.json`,
   `tokens.json` and the list of tensors of the English and the Tamil pack in the repository:
   they are small and Apache 2.0), and look at LICENSE at the pinned revision.
2. Add the parts above, against numpy, then real English clips with their word error rate;
   Hindi uses the same encoder.
3. Zapformer from its tensors and what its authors publish, then Tamil.
4. The download command, with the hashes above and the licence shown.

## Using it

```sh
nunnc build aios/ai/aios-hear.nn -o aios-hear    # put it and aios-petal under /usr
sudo aios-listen note.wav --model /var/lib/aios/speech [--bits 8]
```

The model's folder holds `config.json`, `tokens.json` and `model.safetensors`, and a
signature (`aios-sign`) when the owner's keys are installed. The recording is copied to a
box in memory, heard by a user of its own without network, and the box is gone when the
command ends. Samples from the microphone (agent P's `aios-record`) come as 16 kHz mono
16-bit WAV, which is heard as it is.

## Speed and memory

A random model as large as TinyASR's English one (66.9 million numbers; the published one
has 66.2), `tests/speed/speech.py`:

| Machine, one thread | f32: a second, most memory | 8 bits: a second, most memory |
| --- | --- | --- |
| CI's x86-64 (AMD EPYC, 30 Dec 2026) | 0.13 s, 473 MB | 0.15 s, 285 MB |
| the same, the C library kept to SSE2 | 0.14 s, 489 MB | 0.15 s, 285 MB |
| ARM64 (Cortex-A78) | 0.22 s, 470 MB | 0.23 s, 287 MB |

Two threads take about a tenth less. Our own arithmetic uses SSE2 on every x86-64, so the
second row is the first one but for `exp` and `log`. Not measured on the founder's laptop:
an old processor may take three or four times as long as this server (an estimate), which
would still be under 1.

"A second" is seconds of work for one second of speech; under 1 keeps up with the speaker.
