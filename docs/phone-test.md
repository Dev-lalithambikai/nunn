# The AIOS founder phone test (Android, Termux)

This puts Nunn and the AIOS AI service on an Android phone, inside the Termux app. It
needs no root and changes nothing outside Termux's own folder: uninstalling Termux
removes all of it. The phone must be 64-bit ARM (almost every Android phone since 2017).

What you get: `nunn` (run Nunn programs), `aios-plan` (what the AIOS planner sees on the
phone), and the AI service with a small local model chosen for the phone's memory
(SmolLM2-135M-Instruct on phones under 3 GB, Qwen2.5-0.5B-Instruct as well on larger
ones, and from 3.5 GB PrismML's Ternary Bonsai 2 2B too; when the service starts it runs
the largest one that fits the memory free at that moment). The models are signed with a key made on the phone, and the service checks the
signature before loading them.

Status (11 Dec 2026): the install script was checked on a Linux PC (with a random test
model). GitHub runs it inside Termux's own Android userland on an ARM64 machine
(workflow `native`, job `termux`), but the session that wrote this could not see that
job's results, and no real phone has run it yet: you will be the first.

## 1. Install Termux

Install **Termux from F-Droid** (f-droid.org, search "Termux") or from its GitHub
releases page (github.com/termux/termux-app/releases, the `arm64-v8a` APK). The Termux
in the Google Play Store is old and does not work with current packages.

Open Termux once and wait until the `$` prompt appears.

## 2. One line to install

Type (or paste) this into Termux and press Enter:

    curl -sSfL https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/termux-install.sh | sh

If `curl` is missing, first run `pkg install -y curl`.

It takes a while (10 to 30 minutes on a phone): it installs Termux's Rust and C compilers
(about 600 MB), builds the Nunn compiler, builds the AIOS programs as native ARM64 code,
and downloads the models (about 270 MB, plus about 1 GB for the second on larger phones,
and 430 MB for Bonsai, with Termux's Python to read its size, from 3.5 GB).
Keep the phone plugged in and the screen on; use Wi-Fi. It ends with `== Done`.

## 3. Things to try

    nunn ~/nunn/examples/hello.nn          a Nunn program
    nunn ~/nunn/examples/physics.nn        units and physics
    aios-plan                              what the planner sees on this phone
    aios-ai-start                          start the AI service (loading takes a minute)
    aios-ask 'What is the capital of France?'
    aios-ask 'Explain gravity in one sentence'
    aios-ai-stop                           stop the AI service

Teaching the model something on the phone itself (nothing leaves it): LoRA adapters on
its 8-bit weights; it prints its loss as it goes and the seconds it took at the end.

    echo "My cat is called Tilu.|What is my cat called?|It is called Tilu." > me.txt
    aios-tune ~/.aios/models/SmolLM2-135M-Instruct me.txt tuned --answers --steps 10 --batch 1 --bits 8 --adapter-only

To write your own program: `pkg install nano`, then `nano mine.nn`, type, Ctrl-O Enter
to save, Ctrl-X to leave, and `nunn mine.nn`.

## 4. Reporting what happened

Please send (a screenshot is fine):

1. The phone's make and model, its memory, and the Android version.
2. The last 20 lines Termux shows if the install stopped with an error.
3. The output of `aios-plan`, and of `cat ~/.aios/ai.log` after `aios-ai-start`.
4. How long `aios-ask 'What is the capital of France?'` took, and its answer.
5. If you tried `aios-tune`: the seconds it printed at the end, or its last lines if it
   stopped.
6. If any program said "native build failed", the file it names
   (`cat ~/.aios/build-aios-ai.log`).

Send it as a new issue on GitHub (Issues, New issue) or in whatever way is easiest.

## To update or remove

- Update: run the same one-line install again (it pulls the newest Nunn and rebuilds).
- Remove: `rm -rf ~/nunn ~/.aios $PREFIX/bin/nunn $PREFIX/bin/aios-*`, or uninstall Termux.

## Known limits

- Termux must stay open for the AI service to keep running (Android may stop apps in the
  background; Termux's notification "Acquire wakelock" helps).
- Only text: no voice and no app integration yet (that is the 2027 AIOS Android app).
- The Data Gate and the petals (sandboxes) of the full AIOS need Linux features Android
  does not give an ordinary app, so on the phone the service runs without them.
