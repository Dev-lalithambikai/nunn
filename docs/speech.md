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
