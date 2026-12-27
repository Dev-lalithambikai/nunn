# Findings of agent I (security tester), 25 to 27 December 2026

Work on this project's own system only. This does not replace an outside audit.
A serious hole that is not fixed yet is only named here (what part), never explained.

| No. | Part | What | How serious | State |
|---|---|---|---|---|
| 1 | Model files (GGUF, safetensors, ONNX) | Sizes that overflow, shared bytes and huge tables crashed the reader or took gigabytes | Medium: the AI service stops; models are signed, so only unsigned files | Fixed, decision 250 |
| 2 | Pictures and sounds | A small PNG could unpack to any size; the interpreter crashed on broken PNG and WAV files | Low | Fixed, decision 250 |
| 3 | App petals | An app started from a terminal could type commands into it | High on kernels with TIOCSTI | Fixed, decision 251 |
| 4 | App petals | Files left open by the starter stayed open inside | Medium: nothing of ours leaves any open | Fixed, decision 251 |
| 5 | Lock screen, Owner Gates | Tries at several consoles at once were counted as one; codes worked twice | High | Fixed, decision 252 |
| 6 | Lock screen | A power cut took back a wrong PIN or a duress PIN's deletion | High for the duress PIN | Fixed, decision 252 |
| 7 | Duress PIN | One key that could not be deleted saved those after it, and gave the PIN away | Medium | Fixed, decision 252 |
| 8 | Lock screen, Owner Gates | A clock set back locked the owner out for years | Medium | Fixed, decision 252 |
| 9 | App petals | An app could take the processor's time | Low | Fixed, decision 256 |
| 9b | App petals | An app can fill the disk through its own folder | Low | Open: needs quotas, a choice for the founder (decision 256) |
| 10 | Model settings and tokenizers | Absurd counts and an empty added token kept the model loader busy for ever | Low: models for the service are signed | Fixed, decision 250 |
| 11 | USB stick, aios-keep | Ctrl+C left the stick writable; files that did not fit into memory could be lost at the next aios-keep | Medium: the owner's files | Fixed, decision 253 (aios/image/, a few lines) |
| 12 | USB stick, UEFI | Ubuntu's loader may write a setting (SbatLevel) into the computer's firmware memory, though not its disk; an old Linux beside it may need an update to start with Secure Boot | Low | Said in docs/test-image.md; it is Ubuntu's loader, not ours |
| 13 | USB stick | Whoever has the stick can change AIOS on it: only the loaders and the kernel are checked | Medium, and said on the first screen | Open: needs the owner's signed image (decision 192) |
| 14 | Data Gate | One app could stop it for the others with one character, or slow it down with refused requests | High | Fixed, decision 254 |
| 15 | AI service | One app could stop it for the others with an empty request | High | Fixed, decision 254 |
| 16 | App petals | An app in the background could read what the owner typed into the terminal | High | Fixed, decision 255 |

## Tried, and held

- Petals: memory through memfd, /tmp, System V shared memory and socket buffers; processes; /proc's switches; other apps' files; the network.
- Lock screen: the duress PIN and a wrong PIN take the same time (medians of 20 within 2 ms); twelve kinds of damaged state unlock nothing.
- Owner Gates: replays, odd times, damaged states.
- Cryptography: constant time when compiled (tests/attack/timing.py). The test itself gave two false alarms, from how a program starts; it now asks again with ten times the work.
- The stick: only a USB disk with the image's own number is mounted, read-only; no drivers for the computer's own disks are in the image (read, not run here: this machine has no emulator; the workflow `laptop` runs it).
- aios-report: no serial number, address or question.

## What README.md says about security, and what is not yet true

| README.md | What the code does |
|---|---|
| Cryptography "constant time" | When compiled, for the operations timing.py covers. Not in the interpreter, and not for RSA, ECDSA and X.509 (they only see public values) |
| "The Data Gate ... carries what the owner allows" | True for apps in a petal. A program outside a petal can use the network itself, and device pooling (pool.nn) sends to the owner's other devices directly, sealed, not through the gate. The USB image has no network at all |
| "app petals" | Every app must be started with aios-petal; nothing starts all apps in one by itself yet. No limit on disk space |
| "the five Owner Gates" | They work, but only for actions somebody runs through aios-gates; installing, trusting a key or changing a setting as root without them is not prevented |
| The lock screen, duress PIN and memory key | Work as programs; the USB image does not start a lock screen, and phones have none of ours. Without the hardware key core, whoever has the disk can guess PINs without limit |
| "Signed" models | Checked only when a trusted key is installed; otherwise the service says that it is not checking |
| Packages: "a changed, missing or added file is refused" | Protects against accidents, not against an attacker: nunn.json is not signed, so whoever changes a file can change its hash too |
| "Secure Boot ... only the image signed with the owner's key starts" | True in the emulator for the owner's own image; the founder's stick uses Ubuntu's loaders and does not check AIOS itself |
| Ring keys that rotate | Only the paging key does (every 15 minutes); the five rings' keys (owner.nn) are not used by anything yet |
