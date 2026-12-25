# Nunn IR, v0.1

Nunn IR is the chip-independent code between the syntax tree and machine code
(`compiler/src/ir.rs`). `nunnc ir program.nn` prints it; `nunnc run program.nn`
checks the program, lowers it to IR (`lower.rs`) and runs the IR (`vm.rs`).

## Shape

- A **module** is a list of functions and globals. Function `#0` runs the top level;
  variables the top level declares are globals (`@0`, `@1`, ...) so functions can see them.
- A **function** has numbered virtual registers (`%0`, `%1`, ...) and basic blocks
  (`b0`, `b1`, ...). Each block is a list of instructions and ends with exactly one
  `jmp`, `br` (branch on a bool) or `ret`.
- Every register has one **IR type**:

| Type | Holds | In machine code |
| --- | --- | --- |
| `i64` | whole numbers | a CPU register |
| `f64` | decimals | a floating-point register |
| `bool` | true / false | a CPU register |
| `val` | anything whose type is only known while running (text, lists, maps, records, quantities with units, a number that may be whole or not) | a pointer, operated on by the runtime library (`runtime.rs`) |

- A variable is a register (or a global) of one type for its whole life. It is `i64`,
  `f64` or `bool` when every value it ever holds has that type; otherwise `val`.
  Registers may be written more than once; the optimiser builds SSA form for its analyses
  (see "SSA form" below).

## Instructions

Typed (one machine instruction each): `const.i64/f64/bool`, `add/sub/mul/mod.i64`
(overflow and division by zero checked), `add/sub/mul/div/mod/pow.f64`,
`eq/ne/lt/le/gt/ge` on `i64`, `f64` and `bool`, `not`, `neg`, `i64.to.f64`.

Moving between worlds: `box` (typed -> `val`), `unbox` (`val` -> typed, checked against
a declared type with the interpreter's message), `own` (a copy that behaves as if it
shared nothing: value semantics; lists, maps and records share their items until one side
changes them, copy on write), `check` (a `val` against a declared type such as `list<int>`).

Built-ins on two whole numbers are `i64` operations too: `floor_div`, `int_div` (floor(a / b)
and int(a / b)), `bit_and`, `shift_left`, `wrap_add`, ... An item of a list that surely holds
whole numbers, decimals or true/false is read into a typed register (`%5: f64 = index %1, %2`),
and `index`, `setindex` and `push` take typed positions and numbers as they are. Lowering
works out what a variable holds (`Lowerer::holds`, decision 262).

Runtime operations on `val`: any operator (`add.val`, `dot.val`, ...), `truthy`
(a condition must be true or false), `list`, `range`, `items` (what a for loop goes
through), `len`, `index`, `setindex`, `push`, calls to built-ins and to function values.
A change inside an item or field (`a[i][j] = v`, `push(p.items, v)`) reaches it with
`call index_mut(%a, %i)` or `call field_mut(%p, "items")`, which separate it from any
copy sharing it first.

Calls: `call #n(...)` to a known function with typed arguments, `call name(...)` to a
built-in, `call %r(...)` to a function value. `global @n` reads and writes globals
(reading one before the top level has set it is the interpreter's "has not been
declared" error). `loopguard` stops a while loop after 10 million passes, and
`fail f() ended without a result` is what reaching the end of a function with a
declared result does.

## Example

```
fn fib(k: int) -> int {                fn #2 fib(%0: i64) -> i64 {
    if k < 2 { return k }              b0: %1 = const.i64 2
    return fib(k - 1) + fib(k - 2)         %2 = lt.i64 %0, %1
}                                          br %2, b1, b2
                                       b1: ret %0
                                       b3: %4 = sub.i64 %0, %3
                                           %5 = call #2(%4)  ...
                                           %9 = add.i64 %5, %8
                                           ret %9
```

## Optimiser

`compiler/src/opt.rs` runs on every module before it is run or turned into machine
code (`NUNN_NO_OPT=1` turns it off, to compare): copy coalescing (`%t = op; %v = %t`
becomes `%v = op` when %t has no other use), constant folding inside each block (never
folding anything that could fail, like an overflow or a division by 0), global constant
propagation through SSA form (below), branches on known true/false become jumps, and
instructions without effects whose results are unused are removed. The AIOS planner
shrinks from 1346 to 1243 instructions.

## SSA form

The IR keeps a variable in one register written many times, which is what lowering
and the code generators want. For analysis, `compiler/src/ssa.rs` builds the function's
SSA form: every `i64`, `f64` and `bool` register is split into versions written exactly
once, with a `phi` where paths join (`val` registers keep their numbers: they own runtime
values). Dominators use Cooper, Harvey and Kennedy's algorithm; phis go on the iterated
dominance frontier of each variable that is read in some block before being written there
(semi-pruned SSA); renaming walks the dominator tree. `nunnc ir program.nn --ssa` prints it:

```
b1:
    %23 = phi.i64 [b0: %20, b2: %32]      i, from before the loop or from its last pass
    %24 = phi.i64 [b0: %21, b2: %29]      t
    %26 = lt.i64 %23, %10
    br %26, b2, b3
b2:
    %27 = loopguard %25
    %28 = add.i64 %24, %23
```

Sparse conditional constant propagation (Wegman and Zadeck) runs on it: a version is
unknown, one constant, or "differs"; only blocks some path reaches count, and a branch
on a known condition reaches only one side. What it learns is written back into the
ordinary function: operations whose result is the same constant on every path become
constants, branches that always go one way become jumps, and blocks no path reaches
are emptied. This sees across blocks and loops (`let debug = false` before a loop
removes the `if debug` inside it). `NUNN_NO_SSA=1` leaves this step out, to compare;
tests/compare_opt.py checks random constant-and-branch programs interpreted, optimised,
not optimised and native.

## Rules

- Compiled programs print exactly what the interpreter prints, errors included
  (`tests/compare_run.py`). The IR machine is the reference the native code generators
  must match.
- Whole numbers are 64-bit. Going past 2⁶³ is an error ("this whole number is too big
  for 64 bits") where the interpreter would keep going; this is the one intended
  difference.
- Quantities with units are `val`s that carry their dimensions and the unit they were
  written in, exactly as in the interpreter (`5 km + 300 m` prints `5.3 km`); `to`
  is the `to` instruction. Declared kinds (`Force`, `Length`) are checked like any
  declared type.
- Maps (`map {}`, `checkkey`, `setindex`, `remove`) keep keys in the order they were
  added. Records (`record #n(...)`, `field`, `setfield`) are built with their fields in
  declared order; a default is a small function run each time it is needed. A
  module's top level is a function that `import` runs the first time; its names live
  in its own namespace and `geo.distance(...)` is a direct call.
- Tasks compile to an ordinary function whose body starts with `task.enter` (the
  contracts, worked out where the task was defined) and closes its region with
  `task.leave` before every return; the latency limit is checked against the call
  line. In a program with tasks, every allocation the interpreter counts gets a
  `charge` instruction (`charge 48`, `charge owned %3`, `charge list %5`,
  `charge result %7`, `charge range %1, %2` for a loop over a..b that is never built,
  `charge 16 if %9` after `%9 = newkey m, k`), so `memory_used()` and budget errors
  are byte for byte the interpreter's. Programs without tasks get no charges. Values
  handed to built-ins are counted as the copies the interpreter makes, without
  making them. A task can be used as a value (`let f = work`).
- Tensors compile: they are runtime values (`compiler/src/tensor.rs`) with numpy's number
  types and rules (f64, f32, f16, i64, i32, i8; promotion; f32 arithmetic in f32, f16 in
  f32 then rounded; whole numbers wrap; pairwise summation; broadcasting; 8-bit and 4-bit
  quantization), and the same messages. `rand()` and `seed()` reproduce numpy's
  default_rng exactly (SeedSequence, PCG64, ziggurat: `compiler/src/ziggurat.rs`). A value
  arriving at a declared tensor type goes through `check.conv`, which stores it as the
  declared number type.
- Images and audio compile too (`compiler/src/media.rs`): PNG (with our own zlib
  decompressor; written as stored deflate blocks, which every PNG reader accepts), PPM/PGM
  and WAV, and every image, audio and text built-in, with the interpreter's arithmetic and
  messages. JPEG and other formats still need the interpreter with Pillow.
- Vector stores compile (`compiler/src/store.rs`): the built-in embedders, 8-bit and f16
  storage, the HNSW graph (with Python's heapq order and numpy's generator, so the graph
  is link for link the interpreter's), BM25, hybrid ranking, filters and `vectors()`
  folders. Named options for built-ins (`search(s, q, top: 2, mode: "keyword")`) are
  put in their places when compiling, with the defaults filled in.
- A built-in's new result is bound without a copy, as in the interpreter (except
  value/max/min, which can give back an argument).
- Functions inside functions and blocks are closures: every variable a nested function
  uses lives in a cell (`cell`, `cell.get`, `cell.set`), shared by reference as the
  interpreter's environments are; the nested function takes the cells as hidden first
  parameters, and `closure #n(cells)` makes it a value. A variable declared in a loop
  gets a new cell each pass.
- Records and imports work inside functions and blocks too (a record's field defaults
  may only use top-level names there).
- Tasks can be values and can be declared inside functions (their contracts may use the
  variables around them); function values print as `<fn name>` / `<task name>`.
- Not yet compiled (the compiler says so and points to the interpreter): a nested function
  that uses a variable declared after it. Every program in
  examples/ and tests/cases/ compiles.

## Native code (x86-64), v0.2

`nunnc build program.nn -o program` turns the IR into x86-64 assembly
(`compiler/src/x86.rs`, System V calling convention: Linux and BSD) and links it with
the runtime library using the system C compiler (`cc`). `nunnc asm program.nn`
prints the assembly.

- `i64`, `f64` and `bool` registers become plain machine instructions. `val`
  registers are pointers to run-time values handled by `libnunn_rt.a`: the very same
  runtime.rs the IR machine uses, behind a C interface (`compiler/src/capi.rs`), built
  by `cargo build --release` next to `nunnc`. `compiler/runtime/nunn_rt.c` holds
  `main`, printing and error reporting, so all output goes through one channel.
- A `val` slot owns its value: it is dropped when overwritten and when the function
  returns (2 million list and map creations run in 2.4 MB). Values passed to a
  function are copies the callee owns.
- Values that are only printed or handed to a maths built-in are never boxed:
  `print("x =", x)` prints straight from the machine register.
- Whole-number `/` keeps the interpreter's rule (whole when exact); with a declared
  `int` it is a machine division plus a check.
- Registers: the five whole-number or true/false IR registers used most (uses inside
  loops count 8x per level) live in the callee-saved machine registers rbx, r12-r15 for
  the whole function; constants that only feed mov/add/sub/imul/cmp become immediates; a
  comparison that only decides the branch after it jumps on the flags (no setcc). Other
  registers live in stack slots. Even so, fib(27) takes 0.005 s native, 0.07 s on the IR machine and 6 s in the
  interpreter.
- Errors are the interpreter's, with the same lines and hints.
- Imported modules run their top level once; a mistake while it runs names the
  module's file, as in the interpreter.
- Tasks are native too: `gn_task_enter`, `gn_task_leave` and `gn_charge` in the runtime
  library keep the same region stack the IR machine uses.
- Function values (`let f = square`, `apply(len, xs)`, a list of functions) are native:
  each function used as a value gets a boxed entry `gn_b<n>` and a signature record;
  `gn_v_callval` checks the number and declared types of the values (the
  interpreter's messages) and calls it, or calls the built-in.
- Tensors are native too (the same runtime behind the C interface).
- Everything the IR compiles is native too.
- `tests/compare_native.py` builds every program (and variants with mistakes) and
  compares the native output with the interpreter's: 713 programs, 0 differences.
  tests/compare_tensors.py, compare_tasks.py and compare_stores.py do the same for
  random programs (add --native).

## Other machines

`nunnc build --target <machine>` (or `nunnc asm --target ...`) makes programs for other
machines from the same IR, with the same runtime library built for that machine
(`cargo build --release --lib --target <triple>`, or `$NUNN_RT`) and its C compiler
(`$NUNN_CC`); programs for another machine are linked statically. Every target runs
the whole comparison suite in CI (`.github/workflows/native.yml`).

| Target | File | Machines | Notes |
| --- | --- | --- | --- |
| `x86-64` | x86.rs | PCs, servers | System V; 5 whole numbers in rbx, r12-r15 |
| `arm64` | arm64.rs | Raspberry Pi 3+, phones, ARM servers | AAPCS64; up to 10 whole numbers in x19-x28; tested on a real ARM64 machine |
| `i686` | i386.rs | 32-bit PCs and netbooks (Pentium 4+) | cdecl, SSE2 decimals; whole numbers stay 64-bit (add/adc, sub/sbb; `*`, `%`, `/` call helpers in nunn_rt.c) |
| `armv7` | armv7.rs | Raspberry Pi 2, older phones and boards | Linux armhf (AAPCS-VFP, vfpv3-d16); 64-bit whole numbers in register pairs (adds/adcs); tested under qemu-arm |
| `riscv64` | riscv64.rs | RISC-V boards (VisionFive, Milk-V, ...) | RV64GC, lp64d; up to 11 whole numbers in s1-s11; no flags, so a comparison feeding a branch is one compare-and-branch and overflow is checked by comparing results; tested under qemu-riscv64 |

The 32-bit generators keep every IR register in an 8-byte stack slot (no register
allocation yet), and a 64-bit field inside a runtime structure follows each machine's
rule (4-byte aligned on i686, 8-byte aligned on ARM EABI). On all five, all 322 test
programs that run print exactly what the interpreter prints, and the native planner
agrees with the Python planner on 400 machines.
