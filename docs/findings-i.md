# Findings of agent I (security tester), 25 December 2026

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
| 9 | App petals | An app can fill the disk through its own folder, and take the processor's time | Low | Open (needs quotas; a choice for the founder) |
