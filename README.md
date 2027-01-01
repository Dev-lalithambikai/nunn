# Nunn

**Nunn** (நுண், "fine, precise"; the root of நுண்ணறிவு, intelligence, and நுண்கணிதம், calculus) is an indigenous programming language designed for
mathematics, science and AI, and the foundation of **AIOS**, a hardware-adaptive
operating system that runs efficiently on everything from old phones to future
quantum machines.

> Status: v0.1. Self-hosting since 30 Nov 2026: the Nunn compiler written in Nunn compiles itself, and since 1 Dec 2026 it builds for every machine the Rust compiler does (x86-64, ARM64, RISC-V, 32-bit x86 and ARM).

## Repository layout

| Folder | What it holds |
| --- | --- |
| `interpreter/` | Nunn v0.1 interpreter (Python bootstrap, to be replaced by a Rust compiler, then a self-hosting Nunn compiler) |
| `examples/` | Nunn programs (`.nn`): a to-do list, a bank, a CSV report, a calculator, games, a simulation with units, ... |
| `aios/` | AIOS components: the hardware planner, in Python and in Nunn (`planner.nn`, `aios.nn`), and power modes in Nunn (`power.nn`, `aios-power.nn`) |
| `aios/ai/` | AI in Nunn: a transformer (`llm.nn`) and its tiny trained model, Llama-family models (Llama 2 and 3, SmolLM, Qwen2, Phi-3 and its 128k long rope, Gemma 2 and 3, TinyLlama, Mistral...) from their published folders or llama.cpp's GGUF files (`llama.nn`; `read()` reads .safetensors and .gguf, K-quants included), pictures for a language model (MiniMind-3V: `vision.nn`, `aios-see.nn`; apps send theirs with `aios-ask --picture`, PNG or JPEG, read by `picture.nn`), speech to text (`speech.nn`, the command `aios-listen`: docs/speech.md; no published model runs yet), sentence embeddings from BERT-family models such as all-MiniLM-L6-v2 (`bert.nn`), answers from notes or a folder of documents (`rag.nn`) and the AI service every app shares (`service.nn`, `aios-ai.nn`; apps ask through its socket, e.g. with `aios-ask.nn`), which picks the largest installed model that fits the machine (`models.nn`), and training on the owner's own text on the device: the tiny model (`train.nn`, `aios-train.nn`) and LoRA adapters for Llama-family models (`tune.nn`, `aios-tune.nn`), and a model's layers split between the owner's devices (`pool.nn`, `aios-pool.nn`) |
| `aios/lotus/` | The Lotus (தாமரை) security work: cryptography written in Nunn from the standards, constant time, checked against published test vectors: SHA-512/384, HMAC, HKDF (`sha2.nn`), SHA-3 and SHAKE (`sha3.nn`), AES-256-GCM (`aes.nn`), ChaCha20-Poly1305 (`chacha.nn`), X25519 (`x25519.nn`), ML-KEM-1024 (`mlkem.nn`) and the hybrid ML-KEM-1024 + X25519 key exchange (`kem.nn`); app petals (sandboxes: `aios-petal`, decision 109, with Landlock and seccomp from `aios-confine`, compiler/src/bin/aios-confine.rs, decision 140); the Data Gate (`gate.nn`, `aios-gate.nn`), which carries what the owner allows over its own TLS 1.3 client (`tls.nn`, with `x509.nn`, `rsa.nn`, `ecdsa.nn`, `bignum.nn` and SHA-256; decisions 153, 154); the five Owner Gates (`owner.nn`, `aios-owner.nn`, decision 152) |
| `quantum/` | A quantum computer simulator written in Nunn, reading and writing OpenQASM 2.0 and 3, gate definitions, conditions and noise included (`quantum.nn`), and OpenQASM 3's classical code: variables, loops, arithmetic, if/else and while on measured bits (`qasm3.nn`) |
| `aios/image/` | The bootable AIOS image's `/init` (`sh tools/make_image.sh` builds the image) |
| `lib/` | Nunn's own library, importable from any program: dates and times, CSV files, statistics, text, sorting, linear algebra ([docs/library.md](docs/library.md)) |
| `kernel/` | A small kernel of our own, in Nunn and assembly: an experiment for the QEMU emulator only, in no AIOS image (`docs/kernel.md`) |
| `docs/` | Design notes and the formal grammar (`docs/grammar.md`) |
| `compiler/` | `nunnc`, the Rust compiler (Phase 2): parser, type checker, Nunn IR, an IR machine and code generators for x86-64, ARM64, RISC-V, 32-bit x86 and 32-bit ARM, all checked against the interpreter |
| `selfhost/` | The self-hosting compiler, written in Nunn, the whole compiler: lexer, parser, type checker, IR lowering, optimiser and code generation for every target the Rust compiler has: x86-64, ARM64, RISC-V, 32-bit x86 and 32-bit ARM (`lexer.nn`, `parser.nn`, `checker.nn`, `lower.nn`, `opt.nn`, `x86.nn`, `arm64.nn`, `riscv64.nn`, `i386.nn`, `armv7.nn`, driver `nunnc.nn`). It compiles itself: `sh tools/bootstrap.sh` |
| `tools/` | `bootstrap.sh`: the self-hosting check (the Nunn compiler builds itself twice; both programs must be identical); `make_image.sh` and `mkinitramfs.py`: the bootable AIOS image; `make_usb_image.sh`: the founder's USB test image for BIOS and UEFI laptops (`docs/test-image.md`); `termux-install.sh`: Nunn and the AI service on an Android phone in Termux (`docs/phone-test.md`) |
| `devtools/` | Tools for programmers, in Nunn: the test runner (`test.nn`), the formatter (`fmt.nn`) and the language server (`lsp.nn`) that editors use: [docs/tools.md](docs/tools.md) |
| `editor/vscode/` | Nunn in VS Code: colours, mistakes while typing, definitions, signatures |
| `tests/` | Test suite: example programs and expected output. `tests/attack/` is the attack lab: fuzzers and attacks on Nunn's own compiler, runtime and cryptography |

## Try it

**[docs/install.md](docs/install.md)** installs Nunn (`nunn hello.nn`) on Windows, Linux and
macOS in a few minutes, with nothing else to install first. From this repository:

Needs Python 3.10+. Tensors also need numpy (`pip install numpy`); everything else
has no dependencies.

```sh
python3 interpreter/nunn.py examples/hello.nn   # run a program
python3 interpreter/nunn.py                     # interactive mode (:h for help)
python3 interpreter/nunn.py devtools/test.nn devtools   # run the tests in a folder (docs/tools.md)
python3 interpreter/nunn.py devtools/fmt.nn --show examples/hello.nn   # a file in the standard layout
python3 interpreter/nunn.py --debug examples/hello.nn   # stop at each line, look at the variables (--trace: show every line)
python3 interpreter/nunn.py tools/package.nn shapes shapes 1.0.0 MIT   # pack the folder shapes as a package others can import
python3 aios/aios_planner.py                     # see how AIOS would run an LLM on this machine
python3 interpreter/nunn.py aios/aios.nn        # the same planner, written in Nunn
compiler/target/release/nunnc build aios/aios.nn -o aios-plan && ./aios-plan   # ...as a native program
python3 interpreter/nunn.py aios/aios-power.nn  # what the power mode would set on this machine (as shell commands)
python3 tests/compare_planner.py                 # Nunn and Python planners agree on 400 machines
python3 tests/run_tests.py                       # run the test suite
cd compiler && cargo build --release && cd ..    # build the Rust compiler front end
python3 tests/run_tests.py --nunnc               # the test suite with every program compiled (what CI does on Windows and macOS)
python3 tools/make_package.py linux-x86-64 packages && python3 tests/check_install.py packages nunn-linux-x86-64.tar.gz   # the package a user installs: installed, used, removed
compiler/target/release/nunnc check examples/physics.nn   # find mistakes before running
python3 tests/compare_frontends.py               # Rust and Python must agree on every program
python3 tests/compare_checker.py                 # the checker never raises a false alarm
compiler/target/release/nunnc ir examples/hello.nn    # the program as Nunn IR (docs/ir.md)
compiler/target/release/nunnc run examples/hello.nn   # compile to IR and run it
python3 tests/compare_run.py                     # compiled programs print what interpreted ones print
compiler/target/release/nunnc build tests/cases/native_numbers.nn -o numbers && ./numbers   # x86-64 machine code
python3 tests/compare_native.py                  # native programs print what interpreted ones print
python3 tests/compare_loops.py                   # while loops have no limit, and Ctrl-C ends one without end
compiler/target/release/nunnc asm examples/hello.nn --target arm64   # ARM64 assembly (also: riscv64, i686, armv7; docs/ir.md)
python3 tests/check_numbers.py                   # numbers against mathematics: limits, rounding, functions, units, tensors (docs/findings-n.md)
python3 tests/compare_tensors.py                 # random tensor programs: compiled = interpreted
python3 tests/compare_tasks.py                   # random task programs: same memory accounting
python3 tests/compare_stores.py                  # random vector-store programs: same results
python3 tests/compare_closures.py                # random programs with nested functions: same results
python3 tests/compare_sharing.py                 # random programs that hand values around and change them: never through another name
python3 tests/compare_random.py                  # random programs, and every built-in on every kind of value: interpreted = compiled
python3 tests/compare_lists.py                   # random programs with lists of numbers of every kind: same results, native too
python3 tests/speed/run.py                       # seconds five small ordinary programs take, median of five runs
python3 tests/check_guide.py                     # every example in docs/guide.md prints what it says
python3 tests/check_habits.py                    # what people used to Python or Rust write first (tests/habits.md): the right hint from all three
python3 tests/check_packages.py                  # packages: a changed, missing or added file is refused by all three
python3 tests/check_library.py                   # the library (lib/) = Python's own modules, on random inputs
python3 tests/check_debug.py                     # the debugger and --trace show what they should
python3 tests/check_prompt.py                    # the prompt: a session to the letter, history, Tab, Ctrl-C
python3 tests/check_test_runner.py               # devtools/test.nn says the right thing about tests that pass, fail and crash
python3 tests/check_format.py                    # devtools/fmt.nn never changes what a program means
python3 tests/check_lsp.py --native              # the language server's answers, and damaged programs
node tests/check_vscode.js                       # the VS Code extension: its colours = the lexer's, on every program
compiler/target/release/nunnc ir examples/hello.nn --ssa   # the IR in SSA form
python3 tests/compare_opt.py --native            # random constant-and-branch programs: optimised = not = interpreted
python3 tests/compare_selfhost.py --native       # the Nunn lexer and parser written in Nunn = the Rust ones, on every program
python3 tests/compare_chars.py                   # char_kind() and names: same Unicode rules everywhere
python3 tests/compare_selfhost_check.py --native # the Nunn checker written in Nunn = `nunnc check`, mistake for mistake
python3 tests/compare_selfhost_ir.py --native    # the Nunn IR lowering written in Nunn = `NUNN_NO_OPT=1 nunnc ir`
python3 tests/compare_selfhost_asm.py --native   # the Nunn x86-64 code generator written in Nunn = `NUNN_NO_OPT=1 nunnc asm`
python3 tests/compare_selfhost_ir.py --native --opt   # ... and the optimiser written in Nunn = `nunnc ir` (also compare_selfhost_asm.py --opt)
python3 tests/compare_selfhost_asm.py --native --target arm64   # the ARM64 code generator written in Nunn = `nunnc asm --target arm64`
python3 tests/compare_selfhost_asm.py --native --target riscv64 # the RISC-V code generator written in Nunn = `nunnc asm --target riscv64`
python3 tests/compare_selfhost_asm.py --native --target i686    # ... 32-bit x86 (also --target armv7: 32-bit ARM)
sh tools/bootstrap.sh                            # self-hosting: the Nunn compiler compiles itself to an identical program
python3 interpreter/nunn.py aios/ai/rag_test.nn  # the tiny model answers questions from notes it finds by meaning
python3 tests/compare_llm.py --native            # the transformer in Nunn = a numpy transformer, in every way of running
python3 tests/compare_llama.py --native          # Llama-family models and their BPE tokenizer: Nunn = numpy = Python's re
python3 tests/compare_bonsai.py --native         # Bonsai (ternary Qwen3.5, Hadamard-rotated) GGUF models: Nunn = numpy
python3 tests/compare_bert.py --native           # BERT sentence embeddings and WordPiece in Nunn = numpy = Hugging Face's rules
python3 tests/compare_json.py                    # from_json: the runtime's JSON reader = Python's json
python3 tests/compare_onnx.py                    # read("model.onnx"): the runtime's reader = the interpreter's = Google's protobuf encoder
python3 tests/compare_onnx_run.py                # ONNX graphs run in Nunn (aios/ai/onnx.nn) = numpy
python3 tests/compare_quantum.py --native        # the quantum simulator in Nunn = numpy, on random OpenQASM circuits
python3 tests/compare_qasm3.py --native          # OpenQASM 3 programs with loops, arithmetic and measured conditions = Python and numpy
python3 tests/check_real_vision.py lm enc picture.png   # the real MiniMind-3V on pictures = numpy (CI too)
python3 tests/check_real_longrope.py Phi-3-mini-128k-instruct   # a real long-rope model in 8 bits = numpy, and known answers (CI too)
python3 tests/check_real_model.py models/SmolLM-135M   # a real published model in Nunn = numpy (CI downloads it)
python3 tests/check_real_embedder.py models/all-MiniLM-L6-v2   # a real embedding model in Nunn = numpy (CI too)
python3 tests/check_real_bonsai.py Ternary-Bonsai-2-2B-Q2_0.gguf   # the real Bonsai 2 2B gives known answers (CI too)
python3 tests/compare_crypto.py                  # the Lotus cryptography = Python's hashlib/hmac and OpenSSL, on random inputs
python3 tests/compare_pki.py                     # RSA, ECDSA and X.509 chains (the network edge) = OpenSSL
python3 tests/compare_tls.py                     # the TLS 1.3 client against openssl s_server, and a man in the middle
python3 tests/attack/fuzz_lang.py --run          # attack lab: mutated programs must never crash the interpreter or nunnc
python3 tests/attack/broken_input.py             # attack lab: bytes that are not text, programs cut off, damaged packages: always a message
python3 tests/attack/nesting.py                  # attack lab: code nested at and past the 256-level limit
python3 tests/attack/timing.py                   # attack lab: the compiled cryptography is constant time (dudect-style t-test)
python3 tests/attack/fuzz_files.py               # attack lab: model, picture, sound and JSON files that lie: no crash, no hang, no memory a file does not justify
python3 tests/attack/fuzz_model.py               # attack lab: whole models whose settings and tokenizers lie
sudo python3 tests/attack/fuzz_stick.py          # attack lab: the owner's files on the AIOS stick: Ctrl+C, a memory too small, what aios-report shows
python3 tests/attack/fuzz_sealed.py              # attack lab: sealed files: OpenSSL agrees, every flipped bit, swap and wrong key refused
python3 tests/attack/fuzz_prefix.py              # attack lab: the AI service's prefix caches never cross apps; pages sealed, swaps refused
python3 tests/compare_prefix.py --native         # prefix caches: reused starts give exactly the answers worked out whole
python3 tests/compare_router.py --native         # the model router: sureness = numpy's; each answer from the right model
python3 tests/compare_spec.py --native           # speculative decoding: with any draft, exactly the text the model writes alone
python3 tests/compare_qwen3.py --native         # Qwen3-family models (Qwen3-0.6B, MiniMind-3): Nunn = numpy
python3 tests/compare_gemma3.py --native         # Gemma 3, sliding-window attention, Phi-3's long rope and Phi-4-mini's layout: Nunn = numpy
python3 tests/compare_vision.py --native         # pictures for a language model (MiniMind-V: SigLIP encoder, projector): Nunn = numpy
python3 tests/compare_speech.py --native         # speech to text (speech.nn: resampling, mel features, Zipformer, TDT) on random models: Nunn = numpy
python3 tests/speed/speech.py                    # ... seconds of work for a second of speech, and memory
python3 tests/compare_service.py --native        # the AI service shares its turns and its memory between apps
python3 tests/compare_moe.py --native            # mixture-of-experts models (MiniMind-3-MoE, Qwen3-MoE): Nunn = numpy; experts read from their own signed files
python3 tests/compare_prefill.py --native        # long prompts through the layers in chunks: the same numbers to the last bit
python3 tests/compare_train.py --native          # training in Nunn (train.nn): loss, every gradient, Adam, SFT, LoRA and DPO = numpy's
python3 tests/compare_tune.py --native           # LoRA on Llama/Qwen2/Qwen3 models (tune.nn): scores = numpy's, gradients = finite differences; end to end
python3 tests/compare_pool.py --native           # device pooling (pool.nn): layers on another device over a sealed channel, the same bits as one machine
python3 tests/compare_pth.py                     # PyTorch .pth checkpoints read without running them; malicious pickles refused
python3 tests/compare_minimind.py --native       # MiniMind's .pth checkpoints (both name layouts) run as models, against numpy
sudo python3 tests/attack/service_privacy.py     # attack lab: one app cannot read, answer, change or hold up what another asks the AI service
python3 tests/attack/fuzz_service.py             # attack lab: hostile requests, planted files and thousands of connections never stop the AI service
sudo python3 tests/attack/fuzz_picture.py        # attack lab: pictures apps send to the AI service: broken and hostile files, two apps at once, nothing left behind
python3 tests/attack/fuzz_tcp.py                 # attack lab: TCP sockets reach only this machine and the owner's own network
python3 tests/attack/fuzz_gate.py                # attack lab: the Data Gate: apps cannot decide, hide data, reuse "once"; a changed log stops it; carried requests
python3 tests/attack/fuzz_tls.py                 # attack lab: the TLS client against a server that lies: bad certificates, broken handshakes, endless answers
python3 tests/attack/fuzz_agent.py               # attack lab: the agent loop: hostile paths, links and injected commands never reach outside
python3 tests/attack/fuzz_toolcall.py            # attack lab: malformed <tool_call> JSON from the model never stops the agent loop
python3 tests/check_image.py OUT screen          # the USB image on emulated old computers, by screen and keyboard (docs/test-image.md; CI too)
sudo python3 tests/attack/fuzz_speech.py         # attack lab: recordings and speech models that lie; aios-listen keeps no recording and has no network
sudo python3 tests/attack/fuzz_petal.py          # attack lab: app petals: a hostile app cannot write, read, reach the network or gain privilege outside its petal
sudo python3 tests/attack/fuzz_mic.py            # attack lab: the microphone's guard: no listening without the owner's yes, after its time, or to another app's sound
python3 tests/check_sound.py OUT hda             # sound in the image, in an emulated computer: usb, none and attack too (docs/sound.md; CI)
python3 tests/attack/fuzz_lock.py                # attack lab: the lock screen: duress answers as wrong and wipes keys; waits survive restarts; a damaged state unlocks nothing
python3 tests/attack/fuzz_boot_lock.py           # attack lab: the USB image's lock screen: no PIN until chosen, kept across starts, no way round it
python3 tests/attack/fuzz_memory_key.py          # attack lab: the agents' memory key under the owner's PIN: changed files, wrong and duress PINs, restarts, damaged notes
python3 tests/attack/fuzz_owner.py               # attack lab: Owner Gates: five TOTP codes open a privileged action once; replays, wrong codes, odd times and a damaged state open nothing
python3 tests/attack/kernel_pin.py               # attack lab: images are built only from the pinned kernel; Secure Boot keys are never made in a repository
python3 tests/attack/secure_boot.py OUT KEYS     # attack lab: Secure Boot in the emulator: only the image signed with the owner's key starts (docs/secure-boot.md)
sh kernel/tests/core.sh                          # our own kernel's core as ordinary programs, against simple models
sh kernel/tests/fast.sh && python3 kernel/tests/mistakes.py   # ... its memory: every state of tiny machines; planted mistakes
sh kernel/build.sh && python3 kernel/tests/run.py   # ... started in QEMU: memory, clock, tasks, petals, hostile programs
sh tools/make_image.sh && qemu-system-x86_64 -kernel aios/image/out/vmlinuz -initrd aios/image/out/aios.cpio.gz -append console=ttyS0 -nographic -m 1024
```

New to Nunn? Start with **[docs/guide.md](docs/guide.md)**, a short tour in which every
example is checked by `python3 tests/check_guide.py`. Tests, the formatter, the
prompt and VS Code: **[docs/tools.md](docs/tools.md)**. How fast Nunn is next to Rust and Python, measured:
**[docs/benchmarks.md](docs/benchmarks.md)**. Teaching models on your own
devices, and pooling devices for a bigger model: **[docs/on-device.md](docs/on-device.md)**.

## A taste of Nunn

```
fn area(r: f64) -> f64 {
    return π * r²
}
let squares = ∑(i in 1..10) i²     // 385
let a = [1.0, 2.0, 3.0]
print(a · [4.0, 5.0, 6.0])         // 32 (dot product)

let weight: Force = 70 kg * 9.8 m/s²   // 686 N
let trip = 5 km + 300 m                 // 5.3 km
print(trip / 15 min to km/h)            // 21.2 km/h
let x = 5 kg + 3 m                      // Error: cannot use '+' on mass and length
```

Tasks carry resource contracts, and every variable owns its value:

```
task summarise(xs: list) -> f64
    memory <= 64 KB        // its own memory region, released in one step
    latency < 200 ms
    power eco
{
    return mean(xs)
}
var copy = prices          // a real copy: changing it never changes prices
```

Records, maps and modules:

```
import lib.geometry as geo
let b = geo.Point(x: 3, y: 4)
record Stock { symbol: text, price: f64, qty: int = 1 }
var ages = {"ravi": 30, "meena": 25}
```

Tensors, with shapes checked on every operation:

```
let W: Matrix<f32, 4, 3> = rand(4, 3)
let y = relu(W · x + b)                 // one neural-network layer
let q = quantize(W, 4)                  // 8x smaller than f32
let m = read("model.safetensors", quantize: 8)   // every matrix in 8 bits, a scale per row
A · A                                   // Error: cannot multiply shapes [2, 3] · [2, 3]
```

Text, images and audio are built in:

```
let notes = read("data/notes.txt")
print(tokens(notes), chunks(notes, 8))
let thumb = resize(gray(read("photo.png")), 64, 64)
let melody = tone(440 Hz, 500 ms) + silence(250 ms) + tone(660 Hz, 500 ms)
write("melody.wav", melody)            // melody.duration is 1.25 s
```

A built-in vector store searches text, images and audio by meaning:

```
let library = vectors("data/library")            // index every file in a folder
search(library, "how to water the crop", top: 2)  // hybrid meaning + keyword search
var media = store()
add(media, tone(440 Hz, 500 ms), {"note": 440})
search(media, tone(450 Hz, 500 ms), top: 1)       // search with a sound
```

Units cover length, mass, time, SI base units, volume, force, energy, power,
pressure, frequency, charge, voltage and data sizes (B, KB, MB, GB, GiB...).

## Roadmap

| When | Milestone |
| --- | --- |
| Nov 2026 – Feb 2027 | Language core in the Python interpreter: units, tensors, data types, vector store |
| Mar – Aug 2027 | Rust compiler: own intermediate code, x86 / ARM / RISC-V, legacy 32-bit targets |
| Jul – Aug 2027 | AI and data: tensors on GPU/NPU, built-in LLM and RAG |
| Sep – Nov 2027 | Self-hosting compiler, first bootable AIOS image |
| Late 2027 onward | Quantum, FPGA and VR pilots; own kernel components |

The full specification and progress tracker are kept alongside this repository.
