# Ganit

**Ganit** (गणित, "mathematics") is an indigenous programming language designed for
mathematics, science and AI, and the foundation of **AIOS**, a hardware-adaptive
operating system that runs efficiently on everything from old phones to future
quantum machines.

> Status: v0.1, bootstrap stage. "Ganit" is a working name.

## Repository layout

| Folder | What it holds |
| --- | --- |
| `interpreter/` | Ganit v0.1 interpreter (Python bootstrap, to be replaced by a Rust compiler, then a self-hosting Ganit compiler) |
| `examples/` | Ganit programs (`.gn`) |
| `aios/` | AIOS components: the hardware planner, in Python and in Ganit (`planner.gn`, `aios.gn`), and power modes in Ganit (`power.gn`, `aios-power.gn`) |
| `docs/` | Design notes and the formal grammar (`docs/grammar.md`) |
| `compiler/` | `ganitc`, the Rust compiler (Phase 2): parser, type checker, Ganit IR, an IR machine and code generators for x86-64, ARM64, RISC-V, 32-bit x86 and 32-bit ARM, all checked against the interpreter |
| `selfhost/` | The self-hosting compiler, written in Ganit: so far the lexer, the parser and the checker for names and plain-value types (`lexer.gn`, `parser.gn`, `checker.gn`) |
| `tests/` | Test suite: example programs and expected output |

## Try it

Needs Python 3.10+. Tensors also need numpy (`pip install numpy`); everything else
has no dependencies.

```sh
python3 interpreter/ganit.py examples/hello.gn   # run a program
python3 interpreter/ganit.py                     # interactive mode
python3 aios/aios_planner.py                     # see how AIOS would run an LLM on this machine
python3 interpreter/ganit.py aios/aios.gn        # the same planner, written in Ganit
compiler/target/release/ganitc build aios/aios.gn -o aios-plan && ./aios-plan   # ...as a native program
python3 interpreter/ganit.py aios/aios-power.gn  # what the power mode would set on this machine (as shell commands)
python3 tests/compare_planner.py                 # Ganit and Python planners agree on 400 machines
python3 tests/run_tests.py                       # run the test suite
cd compiler && cargo build --release && cd ..    # build the Rust compiler front end
compiler/target/release/ganitc check examples/physics.gn   # find mistakes before running
python3 tests/compare_frontends.py               # Rust and Python must agree on every program
python3 tests/compare_checker.py                 # the checker never raises a false alarm
compiler/target/release/ganitc ir examples/hello.gn    # the program as Ganit IR (docs/ir.md)
compiler/target/release/ganitc run examples/hello.gn   # compile to IR and run it
python3 tests/compare_run.py                     # compiled programs print what interpreted ones print
compiler/target/release/ganitc build tests/cases/native_numbers.gn -o numbers && ./numbers   # x86-64 machine code
python3 tests/compare_native.py                  # native programs print what interpreted ones print
compiler/target/release/ganitc asm examples/hello.gn --target arm64   # ARM64 assembly (also: riscv64, i686, armv7; docs/ir.md)
python3 tests/compare_tensors.py                 # random tensor programs: compiled = interpreted
python3 tests/compare_tasks.py                   # random task programs: same memory accounting
python3 tests/compare_stores.py                  # random vector-store programs: same results
python3 tests/compare_closures.py                # random programs with nested functions: same results
python3 tests/check_guide.py                     # every example in docs/guide.md prints what it says
compiler/target/release/ganitc ir examples/hello.gn --ssa   # the IR in SSA form
python3 tests/compare_opt.py --native            # random constant-and-branch programs: optimised = not = interpreted
python3 tests/compare_selfhost.py --native       # the Ganit lexer and parser written in Ganit = the Rust ones, on every program
python3 tests/compare_chars.py                   # char_kind() and names: same Unicode rules everywhere
python3 tests/compare_selfhost_check.py --native # the Ganit checker written in Ganit = `ganitc check` on name and type mistakes
```

New to Ganit? Start with **[docs/guide.md](docs/guide.md)**, a short tour in which every
example is checked by `python3 tests/check_guide.py`.

## A taste of Ganit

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
