# Design notes

- Language specification v0.1: https://claude.ai/artifact/KeXVe9BtsTTAHRaqPYwui5
- Progress tracker: https://claude.ai/artifact/QJFBJtodH4ouq9fmDB3SXX

Key decisions so far:
1. Build a new language rather than adopt an existing one, for full independence.
2. Bootstrap path: Python interpreter (design) -> Rust compiler -> self-hosting Nunn compiler.
3. Ranges are inclusive (`1..10` includes 10), as in mathematics.
4. `let` never changes; `var` can.
5. Conditions must be true/false; numbers are not silently treated as booleans.
6. Quantum hardware is treated as a co-processor device, like a GPU.
7. Units are values: `5 km` is stored in SI base units with its dimension; results show in
   familiar units (N, J, W) and convert with `to` (`speed to km/h`). Units that cancel
   give a plain number.
8. Memory model: no garbage collector. Inferred ownership (value semantics), reference
   counting with compile-time removal, per-task memory regions, memory budgets, tensor
   buffer reuse, unified CPU/GPU/NPU memory, native 4/8-bit types, and memory-pressure
   response. Goal: Rust-level speed, lower memory than Rust or Python on AI workloads.
9. Records are built like function calls (`Point(1, y: 2)`), not `Point { }`, so a `{`
   after a condition is always a block. Maps use `{key: value}`. Modules use dotted
   paths from the program's folder (`import lib.geometry as geo`); `_names` are private.
10. Tensors: shapes are part of the type (`Matrix<f32, n, n>`) and checked on every
    operation; `·` is matrix multiplication; quantize() stores 8-bit or 4-bit integers
    with one scale. The prototype uses numpy; the compiler will emit vector instructions.
11. Text, images and audio: PNG and WAV are read and written by Nunn's own code
    (zlib only), checked pixel for pixel against Pillow; Pillow is optional, for JPEG and
    other formats. Images and audio are immutable values; durations and rates carry units.
12. Vector store: a built-in deterministic embedder (hashed words and letter-trigrams for
    text, layout + colour for images, frequency bands for audio) so search works with no
    model files; real models plug in via store(dim: n) and vector:. Vectors are kept as
    8-bit (graph search) and f16 (re-check of the best). HNSW index with the diverse-
    neighbour heuristic (recall@10 0.999 on 3000 clustered vectors), BM25 keywords with
    filler words ignored, hybrid = reciprocal rank fusion, `where:` filters on details.
    Text files are split into chunks that keep whole sentences. A store follows value
    semantics like every other value. Spec syntax `store library = vectors(...)` became
    `let library = vectors(...)`.
13. Rust compiler front end (`compiler/`, no outside crates): lexer, parser and syntax tree
    mirroring interpreter/nunn.py rule for rule, including error messages and "did you
    mean" suggestions (a port of difflib). tests/compare_frontends.py runs both on every
    program and thousands of broken variants; they must agree exactly. Fixed on the way:
    names may contain combining marks (Hindi/Tamil vowel signs), and errors at the end of
    a file say "the end of the program" instead of 'None'.
14. Type checker (`nunnc check`, compiler/src/check.rs), 26 Nov 2026. It finds mistakes
    before the program runs and prints exactly the interpreter's message: unit mismatches,
    wrong values for declared types (including list and map items written out), undeclared
    names with "did you mean", changing a `let`, wrong arguments to functions, records,
    built-ins (tone, trim, tensor, zeros, store, search options), unknown fields, module
    names, non-boolean conditions, division by a literal 0. Rule: report only what is
    certain whenever that line runs; a value whose type depends on the run is Unknown and
    never reported. Function bodies are checked when defined and again for each call with
    the argument types (so `add(1, none)` is caught inside add), which also gives result
    types. Loops are re-checked until variable types settle. tests/compare_checker.py runs
    every program and ~1100 variants with realistic mistakes through both; any checker error
    that differs from the interpreter's on the same line fails the test.
    `nunnc parse` is the old syntax-only check. Tensor shapes known from the program
    text (zeros(3, 4), tensor literals, Matrix<f32, 4, 3>) are followed through ·,
    element-wise maths with numpy broadcasting, .T, transpose, reshape and indexing, so
    shape mistakes are found before running; a shape that depends on the run is unknown.
15. `break`/`continue` outside a loop and `return` outside a function are syntax errors
    (they used to crash the interpreter). A wrong result type is reported at the `return`
    line rather than the call. `·` on two lists checks each item, and tensor arithmetic
    with any non-number gives a friendly error (both used to crash).
16. Nunn IR (docs/ir.md), 26 Nov 2026: basic blocks over numbered registers, each register
    one of i64, f64, bool (plain machine values) or val (known only while running, handled
    by the runtime library). Variables get the narrowest type that holds every value they
    ever take; lowering retries with `val` when a later assignment disagrees. Not SSA yet.
    `nunnc run` runs the IR on a reference machine (vm.rs); it prints exactly what the
    interpreter prints (tests/compare_run.py, 0 differences) and runs fib(24) ~50x faster.
    Decision: compiled whole numbers are 64-bit, and overflow is an error.
    Units, maps, records and modules compile too. Not compiled yet: tasks, tensors,
    media, stores.
17. Native code, 26 Nov 2026: `nunnc build` emits x86-64 assembly (System V) and links it
    with compiler/runtime/nunn_rt.c and libnunn_rt.a (the IR machine's own runtime.rs
    behind a C interface) through the system C compiler, so no new Rust crates and no
    assembler of our own yet. Numbers and booleans are machine values; text, lists, maps,
    records and quantities are runtime values owned by their stack slot. fib(27) runs
    ~1200x faster than the interpreter; hello.nn, physics.nn and 117 test programs run
    natively with identical output. Whole-number `/` keeps the interpreter's rule
    (whole when exact): with a declared `int` it compiles to a machine division plus a
    check. Open question for the founder: an explicit whole-number division operator
    (like `div`) would let more integer code compile without checks.
18. The AIOS planner in Nunn (aios/planner.nn + aios/aios.nn), 27 Nov 2026: the first AIOS
    component written in Nunn. Same rules as aios_planner.py; tests/compare_planner.py
    checks 400 made-up machines through the interpreter, `nunnc run` and a native
    build: all plans identical. The native planner runs in ~2 ms. Probing is Linux only
    (/proc/meminfo, /proc/cpuinfo, cgroup limit, /dev/dri), which is what AIOS runs on;
    NVIDIA/AMD probing needs running commands, which Nunn cannot do yet.
    New built-in `exists(path)`. The compiled runtime now has read() for text files and
    the text built-ins (split, lines, replace, find, trim); paths start from the
    program's folder, as in the interpreter.

19. Tasks compiled, 27 Nov 2026: `nunnc run` and `nunnc build` now compile tasks with their
    memory, latency and power contracts. The interpreter's memory model (what each list,
    map, record, copy and joined text costs, and when a copy is made) is reproduced
    exactly with IR `charge` instructions, emitted only in programs that have tasks, so
    plain programs pay nothing. Checked by tests/cases/task_memory.nn and a random-program
    comparison of interpreter, IR machine and native code (memory_used() after every
    step). Known corner the compiler does not copy: when a function returns a built-in's
    result unchanged, the interpreter skips the copy on binding; the compiler counts it.
    Also fixed: `round(x, true)` (Python treats true as 1 digit) in the compiled runtime.
20. Decision (27 Nov 2026): a whole number stored in a variable, parameter or result declared
    `f64`/`f32` becomes a decimal (`let a: f64 = 3` gives 3.0, and `type(a)` is f64). This is
    what compiled code does with a machine register, and what declared types promise; the
    interpreter used to keep it an int, so `fn h(x: f64) -> int { return x }` behaved
    differently. Items of a `list<f64>`, map values and record fields keep what they are.
    Printing is unchanged (3.0 prints as 3). The checker now knows such places hold f64.
    Function values also compile to native code now.
21. Tensors compiled (27 Nov 2026): `nunnc run` and native builds handle tensors with the
    interpreter's exact results, checked by a random-program comparison (hundreds of
    programs mixing every number type, operator and tensor built-in). rand() matches numpy's
    generator bit for bit.
    Decision: maths on tensors gives the same answer on every machine. numpy's own fast
    exp, log and power, and BLAS matrix products, give different last digits on different
    CPUs; Nunn now defines exp, log and ^ on tensors as the C library's f64 result rounded
    to the tensor's type, and `·` as a plain sum of products in order (no fused
    multiply-add, no reordering). The interpreter follows the same rules.
    Also: a whole number too big for a tensor's type (tensor([300], "i8"), or i8 + 1000)
    is a friendly error instead of a crash; so are whole-number tensors raised to a
    negative power and seed() with something other than a whole number.
22. Images, audio and text tools compiled (27 Nov 2026), native too. Files written by compiled
    programs are read by the interpreter and the other way round. Decisions on the way:
    tokens() (and the vector store's keyword index) keep combining marks inside words, so
    "दुनिया" and "தமிழ்" are one token each instead of being split at their vowel signs;
    gray() adds r·0.299 + g·0.587 + b·0.114 in f32 in that order (no BLAS), the same on
    every machine; crop() and resize() say plainly when they are not given whole pixels.
23. Vector stores compiled (27 Nov 2026), native too: every program in the repository now
    compiles to Nunn IR and to x86-64 with output identical to the interpreter's.
    tests/compare_stores.py checks random store programs (text in several scripts, vectors,
    tones, images, copies, every search mode and filter), including graph sizes.
24. Closures compiled (27 Nov 2026): functions inside functions and blocks share the variables
    around them through cells, exactly like the interpreter's environments (counters, a
    function made in each loop pass, recursion, three levels deep). The checker no longer
    re-checks a returned nested function's body where its variables are out of sight (it
    used to report "'n' has not been declared" for a working counter).
25. Open proposals for the founder (27 Nov 2026), not implemented because they change the
    language: (a) default values for function parameters, `fn greet(who: text, times: int = 1)`,
    evaluated at each call like record field defaults (writing docs/guide.md showed the gap);
    (b) the whole-number division operator from decision 17; (c) whether a task called from
    inside another task should count against both budgets (it does today, as in the
    interpreter's nested regions).
26. ARM64 code generation (27 Nov 2026): `nunnc build` makes AArch64 programs on ARM64 Linux
    (Raspberry Pi 3+, phones, ARM servers) with compiler/src/arm64.rs, and `--target arm64`
    or `--target x86-64` builds for the other machine (a cross C compiler, or $NUNN_CC, and
    the runtime built with `cargo build --release --lib --target <triple>`, or $NUNN_RT;
    cross builds are linked statically). Both generators share the analyses (lazy values,
    fused compare-and-branch, register choice) and the data section, so a program compiles
    the same way on both. ARM64 keeps up to 10 whole numbers in x19-x28 (x86-64 has 5).
    Decision: the sandbox has no ARM emulator, so the CI workflow .github/workflows/arm64.yml
    runs the whole test suite on a real ARM64 machine (GitHub's ubuntu-24.04-arm runner) on
    every push to main or wip/**: the first run gave 322 programs identical to the
    interpreter, 0 differences, and the native planner agreed on all 400 machines.
27. Legacy 32-bit targets (27 Nov 2026): `--target i686` (compiler/src/i386.rs, Pentium 4 and
    later: SSE2) and `--target armv7` (compiler/src/armv7.rs, Linux armhf: ARMv7-A with
    vfpv3-d16, e.g. Raspberry Pi 2 and older Android phones). Decision: whole numbers stay
    64-bit on 32-bit machines, so a program gives the same answers everywhere; `+`/`-` are
    two instructions with the overflow flag, `*`, `%` and whole-number `/` call small C
    helpers with the same errors. Older x86 without SSE2 and ARMv6 (Raspberry Pi 1/Zero)
    are not supported: their decimal maths would round differently or need software floats.
    CI runs every comparison for both: i686 natively on x86-64, armv7 under qemu-arm; 322
    programs identical to the interpreter on each, 0 differences.
28. SSA form (27 Nov 2026): compiler/src/ssa.rs builds SSA form for whole-number, decimal and
    true/false registers (`nunnc ir --ssa` prints it) and runs sparse conditional constant
    propagation on it inside the optimiser. Decision: the IR the code generators see stays
    in its "a variable is one register" shape; SSA is built for analysis and its results
    are written back, so no back end needed changing and nothing risks the exact output.
    `val` registers are not renamed, because each owns its runtime value. Effect so far:
    small on real programs (6 fewer instructions over all examples and tests; the planner
    has no constant branches), about 6% on random constant-heavy programs. It is the base
    for the next optimisations (register allocation by liveness, loop-invariant code).
29. RISC-V (27 Nov 2026): `--target riscv64` (compiler/src/riscv64.rs) makes RV64GC programs for
    Linux (lp64d ABI), following arm64.rs with the shared analyses. Decision: RV64GC (the
    "general purpose" profile every Linux-capable RISC-V board has) is the baseline; no
    vector extension yet. RISC-V has no overflow flag, so `+`, `-` and `*` check overflow by
    comparing results, which costs two or three extra instructions. CI runs every comparison
    under qemu-riscv64.
30. AIOS acts on power modes (27 Nov 2026): aios/power.nn maps eco / balanced / max to the
    cpufreq governor, the energy-performance preference (intel_pstate, amd-pstate), an eco
    frequency cap (70% of the eco cores' fastest clock, only where there is no preference to
    ask for) and the cores for AI work (`taskset -c`): the slowest cluster of a big.LITTLE or
    hybrid CPU in eco mode, half the cores on a uniform CPU, all of them otherwise. Decision:
    Nunn cannot write to /sys or set CPU affinity itself yet (no system calls), so
    aios-power.nn prints shell commands and aios-power.service runs them as root; the mode
    comes from /etc/aios/power-mode. The mode of a running task (power_mode()) is not yet
    passed to the OS while it runs; that needs a small AIOS daemon.
31. Self-hosting starts (27 Nov 2026): selfhost/lexer.nn is the Nunn lexer written in Nunn.
    tests/compare_selfhost.py lexes every program in the repository (and broken variants)
    with it, interpreted, compiled and native, and checks the tokens against `nunnc tokens`:
    303 programs, 27517 tokens, 0 differences; natively it lexes them all in about a second.
    Decision: the self-hosting compiler is written module by module in the same order as the
    Rust one (lexer, parser, checker, IR, code generation), each checked against its Rust
    counterpart before the next starts, and only uses language features both front ends
    already support. Known gap: Nunn has no Unicode character tables, so outside ASCII any
    character that is not a Nunn symbol counts as part of a name (the Rust lexer accepts only
    letters, digits and marks); a `char_kind()` built-in would close it. Also, `"\r"` is not an
    escape in Nunn text (only \n and \t are), so a carriage return cannot be written in a
    program; reading files already turns line ends into \n.
32. The parser in Nunn (27 Nov 2026): selfhost/parser.nn follows compiler/src/parser.rs rule
    for rule. Decisions: a tree node is a plain list (kind, line, parts), since Nunn has no
    sum types yet; the first mistake is kept in a module variable and every rule returns
    early once it is set, since Nunn has no exceptions; `nunnc sexpr` prints the Rust tree
    as S-expressions so the two parsers can be compared text for text (889 programs and
    broken variants, 0 differences). Writing it found a compiler bug (a module importing
    another module could not be called through its alias) and made text indexing in
    compiled code 5x faster for ASCII text. Proposals for the founder, to make compilers
    in Nunn nicer: sum types (`enum Expr { Int(text), Bin(text, Expr, Expr) }`) and a way to
    report errors without checking after every call (a `?` operator or exceptions).
33. Unicode character kinds (27 Nov 2026): new built-in `char_kind(c)` gives "letter", "number",
    "mark", "space" or "other" for one character, by Unicode category (Python: unicodedata;
    compiled code: Rust's tables plus the mark table in compiler/src/wordchars.rs, with circled
    and squared letters counted as symbols, as Unicode's categories do). Decision: the names
    both lexers accept are defined by the same function (a letter, _ or π τ ∞, then letters,
    numbers except ² ³, and marks; docs/grammar.md), replacing the Rust lexer's approximate
    "Indic block" mark rule, so the interpreter, the Rust lexer and selfhost/lexer.nn agree on
    every character. tests/compare_chars.py checks char_kind() interpreted, compiled and native
    on all 149868 characters Python's Unicode 15.1 tables know, and both lexers on 277731 names:
    0 differences. This closes the self-hosted lexer's Unicode gap from decision 31. Also `\r`
    in text is now a carriage return (it used to be just `r`), so the Nunn lexer can skip
    carriage returns like the Rust one.
34. The checker in Nunn begins (28 Nov 2026): selfhost/checker.nn is the first part of the type
    checker written in Nunn. It follows compiler/src/check.rs for names and scopes: undeclared
    names with the same "did you mean" (difflib ported to Nunn), names declared twice, changing
    a `let` (assignments, items, fields, push/remove/add), the closure rule that lets a function
    body use names declared later around it, records, imports, loops and ∑. Decision: the
    checker is built in parts like the Rust one, and each part is held to `nunnc check` by
    tests/compare_selfhost_check.py: whenever the Nunn checker reports a mistake it must be the
    Rust checker's exact message and hint (or the Rust checker found a type mistake earlier,
    which this part does not look for yet); whenever the Rust checker reports a name mistake
    the Nunn one must too; a program the Rust checker accepts must be accepted. First run:
    930 programs and name-mistake variants, 0 differ; it finds 584 of the Rust checker's 822
    mistakes (the rest are type mistakes). Next part: types of values (numbers, text, lists,
    maps, units). The interpreter runs it but slowly; use the compiled or --native comparison.
    Found on the way: min() and max() on text worked in the interpreter (Python's order) but
    failed in compiled code. Decision: they order text by Unicode code point everywhere, and
    one text gives its characters (max("hello") is "o"), as in Python
    (tests/cases/text_order.nn). The `<` and `>` operators still take only numbers.
35. The Nunn checker knows plain values (29 Nov 2026): the second part of selfhost/checker.nn
    gives every expression a type (int, f64, int-or-f64, bool, text, none, list of, map of, or
    Unknown) with the same rules as compiler/src/check.rs, and reports the Rust checker's type
    mistakes about them: values of the wrong declared type (variables, typed `var`s when they
    change, function results, items of a written-out list or map, unit kinds and records given
    a plain value), conditions that are not true/false, `-` and other maths on text, true/false
    or none, chained comparisons, division by a literal 0, ranges of non-whole numbers, looping
    over a number, calling a number, push()/remove()/add() on the wrong kind of value, and task
    limits that are plain values. Decision: anything this part does not model yet (units,
    tensors, records, what functions and built-ins return, untyped `var`s, whose type the Rust
    checker follows through every assignment and loop) is Unknown, and Unknown never causes a
    report, so the Nunn checker can only miss mistakes, never invent them. A typed `var` always
    holds its declared type, as in the Rust checker. tests/compare_selfhost_check.py is stricter
    now: a mistake the Nunn checker reports must be exactly the Rust checker's, unless the
    Rust checker found a mistake on the same line or earlier that the Nunn checker does not
    look for; 11 kinds of type-mistake variants were added. Result: 2088 programs and variants,
    0 differ; it finds 1328 of the Rust checker's 1904 mistakes. Next part: units (quantities,
    conversions, unit kinds), then what built-ins and functions return.
36. The checker in Nunn is complete (30 Nov 2026): selfhost/checker.nn is now a full port of
    compiler/src/check.rs (about 2500 lines of Nunn): units and quantities, conversions, unit
    kinds, records (fields, defaults, construction), modules (imports, private names, circular
    imports, mistakes inside a module reported with its file name), tensors and their shapes
    (broadcasting, ·, .T, reshape, positions), images, audio and stores, every built-in's
    argument checks and result types, flow-sensitive variable types (if/else joins, loops
    re-checked until their types settle), and function bodies re-checked for each call with
    the argument types. Decisions: a type is a plain list (["qty", dims], ["tensor", shape],
    ["rec", n], ...) and record, function and module types point into tables by number,
    where the Rust checker shares them with Rc; `ck.check_file(path)` checks a program in a
    file, with imports starting from its folder. tests/compare_selfhost_check.py now demands
    identical output (first mistake, line, message and hint, or "ok") and also uses the
    realistic mistakes of tests/compare_checker.py (wrong units, text for numbers, changed
    declared types, let for var, misspelt names, changed operators): 3084 programs and
    variants, 0 differ, and it finds all 2476 of the Rust checker's mistakes.
    Found on the way: the Rust checker remembered a function's checked result by the
    function's memory address, and a function made later could reuse that address, so a
    mistake inside a nested function called with new argument types could be missed
    (`outer(100)` calling `inner(none)` in tests/cases/closures.nn). The cache now keeps the
    function alive, so addresses are never reused; the interpreter does fail there.
    Speed: the native Nunn checker checks its own 2500 lines in about 3.5 s, where the Rust
    one takes milliseconds. The cause is value semantics as compiled today: a list passed to
    a function or bound to a name is copied in full (copying dominates the profile). The
    self-hosted lexer now keeps the characters in one module-level list instead of indexing
    non-ASCII text (which counts from the start each time); that alone saved 40%.
    Proposal (not done yet): copy-on-write for lists and maps in the compiled runtime, so
    passing and binding share and only a change copies; it would speed up every program that
    passes lists around, and the self-hosted compiler most.
37. IR lowering in Nunn (30 Nov 2026): selfhost/lower.nn is a port of compiler/src/lower.rs
    (variables typed i64/f64/bool/val with restarts, closures and cells, records and their
    default functions, modules, tasks and their memory charges, built-ins with named options,
    units) and prints the IR exactly as `nunnc ir` does with the optimiser off.
    tests/compare_selfhost_ir.py lowers every program the checker accepts, plus changed
    versions of each (the realistic mistakes of compare_checker.py that the checker still
    accepts: other types, more restarts, more values kept as val): 509 programs, all
    identical to `NUNN_NO_OPT=1 nunnc ir`, including lower.nn and checker.nn themselves.
    Decisions: an instruction is a list [kind, destination, ...] with the destination always
    second; Rust's `{:?}` form of a decimal constant is rebuilt from the literal's own digits
    (the shortest digits that give the same f64, found by rounding and reading back), since
    Nunn's text() shows 10 significant digits; the module's own `lower_program` is not named
    `lower`, which would hide the built-in lower() inside the module.
    Next: x86-64 code generation in Nunn (a port of compiler/src/x86.rs), held to
    `nunnc asm` text for text, then the optimiser (opt.rs, ssa.rs), then the bootstrap.
38. New built-ins `code(c)` and `char(n)` (30 Nov 2026): a character's Unicode number and the
    character for a number (Python's ord and chr), in the interpreter, the checker (Rust and
    Nunn), the compiled runtime and native code (tests/cases/text_codes.nn). Decision: they
    were added because the code generator written in Nunn must write text as bytes into
    assembly (`.asciz` with octal escapes) and Nunn had no way to see a character's number.
    `char` refuses negative numbers, numbers past 1114111 and the surrogates 55296-57343.
39. New built-in `args()` (30 Nov 2026): the words after the program's name on the command line,
    as a list of text (`python3 interpreter/nunn.py prog.nn a b`, `nunnc run prog.nn a b`,
    `./prog a b` all give ["a", "b"]). Native programs get them from C's main through
    gn_set_args. Decision: needed so the compiler written in Nunn can be a real command
    (`nunnc-nn asm prog.nn out.s`); Nunn still cannot set an exit status or find the current
    folder, so a Nunn program's relative paths start from its own folder: give the compiler
    absolute paths.
40. x86-64 code generation in Nunn, and SELF-HOSTING (30 Nov 2026). selfhost/x86.nn is a port of
    compiler/src/x86.rs (lazy values, constants as immediates, fused compare-and-branch,
    register choice by loop depth, the data section with signatures, records, source lines
    and modules). tests/compare_selfhost_asm.py builds every program the checker accepts, and
    changed versions of them, with it and with `NUNN_NO_OPT=1 nunnc asm --target x86-64`: the
    assembly is identical, line for line. selfhost/nunnc.nn is the driver (`check`, `ir`,
    `asm`). tools/bootstrap.sh runs the bootstrap:
      stage 1: nunnc (Rust) builds selfhost/nunnc.nn;
      stage 2: that program compiles selfhost/nunnc.nn (the whole compiler: lexer, parser,
               checker, lowering, code generation, about 6600 lines) to 329234 lines of
               assembly, identical to the Rust compiler's, and it is linked;
      stage 3: the stage 2 compiler compiles itself again: the same assembly, and the linked
               program is identical byte for byte to stage 2.
    Programs built by the stage 3 compiler print what the interpreter prints. Each self-
    compile takes about 70 s on the 2-core test machine (the Rust compiler: under a
    second); copy-on-write lists (decision 36) are the main speed-up left. Decisions: the
    self-hosted compiler matches the Rust compiler with its optimiser off (opt.rs and ssa.rs
    are not ported yet, so its programs are correct but not optimised); linking goes
    through the C compiler as before, with the assembly and runtime assembled to fixed
    object names, because the C compiler records its temporary file names in the program
    and two links of the same assembly would otherwise differ. A decimal's bits (for
    `movabsq`) are worked out exactly with halving and doubling, since Nunn has no way to
    look at a number's bits (bits() came later, decision 47).

41. Model weights (1 Dec 2026): `read("model.safetensors")` gives a map from each tensor's
    name to the tensor, in the file's order, and `write("model.safetensors", map)` saves one
    (interpreter/weights.py, compiler/src/weights.rs, with their own small JSON reader: no
    outside packages). Decisions: safetensors rather than GGUF or a format of our own,
    because it is the simplest widely used format (a length, a JSON header, raw values) and
    most open models are published in it; read() picks it by the file name, like images
    and audio, so no new name was needed. BF16 loads as f32 (exactly: the top half of an
    f32), I16, U8 and U16 as i32; Nunn writes F64, F32, F16, I64, I32 and I8, with a header
    without spaces padded to 8 bytes, so every implementation writes the same bytes. A
    quantized tensor must be dequantized before saving (its scale has no place in the
    format). A single value (shape []) reads as a plain number. Tested on every number type
    and broken files (tests/cases/weights.nn, error_weights_*.nn, fixtures made by
    tests/make_weights_fixtures.py).
42. A language model written in Nunn (1 Dec 2026): aios/ai/llm.nn loads a decoder-only
    transformer (the shape of GPT and Llama: embeddings, RMSNorm, causal multi-head
    attention with a KV cache, a ReLU MLP, residuals) from a .safetensors file and
    generates text greedily, using only Nunn's tensors (`·`, softmax, relu, reshape, rows).
    aios/ai/train_tiny.py trains a tiny one (2 layers, 4 heads, 64 wide, ~100k weights,
    BF16, characters as tokens) on aios/ai/notes.txt in numpy with hand-written gradients
    (checked against finite differences with --check). tests/compare_llm.py runs the model
    in the interpreter, `nunnc run` and natively (identical text) and against an
    independent numpy version of the same transformer (same text; scores within 1e-4).
    Decisions: greedy generation, so the output is the same everywhere; characters as
    tokens for now (a BPE tokenizer is the next step for real models); future positions
    are hidden with -1e9 before the softmax so the cache can be one fixed matrix per head.
43. Retrieval (RAG) (1 Dec 2026): aios/ai/rag.nn puts notes in a vector store, finds the
    closest note to a question with search(), and asks the model to answer from it in the
    form "Note: ... / Question: ... / Answer:". The tiny model was trained on that form.
44. The AIOS AI service (1 Dec 2026): aios/ai/service.nn and aios/ai/aios-ai.nn load the
    model and the notes once and answer requests from every app through two folders:
    an app writes ask/<name>.txt (a question, or "complete: text") and reads
    answers/<name>.txt; aios/aios-ai.service runs it at boot with /run/aios/ai.
    (The folders are gone since decision 220: apps ask through the socket.)
    Decision: files rather than a socket, so any program in any language (a shell script
    too) can use the service, and Nunn needed only three new built-ins, `files(folder)`,
    `delete(path)` and `sleep(time)`, in the interpreter, both checkers, the runtime and
    native code (tests/cases/files_and_sleep.nn). A socket can come later for speed.
    Later the same day: the service also runs Llama-family models (give `aios-ai` a model
    folder instead of a .safetensors file); answers end at the first line break (the
    tokens holding byte 10). The model is kept in a module variable and read from there,
    because passing a value to a function copies it (value semantics) and a 135M-weight
    model would be copied for every request.

45. `from_json(text)` (1 Dec 2026): JSON to Nunn values (objects to maps in order, arrays to
    lists, whole numbers to int, or f64 past 64 bits, other numbers to f64, true/false,
    null to none). The interpreter uses Python's json; the runtime has its own strict
    reader (compiler/src/json.rs). tests/compare_json.py feeds both random documents and
    broken copies: the same values and the same mistakes. Decision: reading JSON is a
    built-in because model folders (config.json, tokenizer.json) and most data exchange
    use it; NaN, Infinity and lone surrogates are mistakes, as in strict JSON. Writing JSON
    can come later.
46. Llama-family models (1 Dec 2026): aios/ai/llama.nn runs the models published in the
    Hugging Face layout (config.json, model.safetensors or split files with
    model.safetensors.index.json, tokenizer.json): RoPE, grouped-query attention, SwiGLU,
    RMSNorm, tied or separate output, and GPT-2's byte-level BPE tokenizer (its
    pre-tokenizer pattern written out with char_kind). Weights stay [outputs, inputs] as
    published, so each layer is W · x and nothing is transposed. tests/compare_llama.py
    builds small random models and a BPE tokenizer trained on aios/ai/notes.txt and checks
    the token ids against GPT-2's pattern run by Python's re, the scores against an
    independent numpy Llama (1e-4) and the greedy text, in the interpreter, `nunnc run` and
    natively. A model shaped like SmolLM-135M with 6 of its 30 layers (50M weights) loads
    and makes a token in well under a second compiled. Not tested on a real published model
    here (this machine cannot download them); `aios/ai/llama_run.nn <folder> "<prompt>"` is
    the way to try one. Matrix products were sped up for this: `W · x` reads the weights
    in place instead of copying them (same sums, same order).
    Limits: special tokens inside the prompt text are not recognised yet.
49. Tensors keep their own width in the compiled runtime (1 Dec 2026): compiler/src/tensor.rs
    stored every value as a 64-bit number; now f64, f32 (also holding f16), i64, i32 and i8
    each have their own storage, so a model's f32 or bf16 weights take 4 bytes each and a
    quantized one 1 byte, as in the interpreter's numpy arrays. Weights are read straight
    into that storage, copies copy the storage, and an f32 product reads f32 or quantized
    i8 weights in place (the i8 values times the scale, the way dequantize() gives them,
    without making the copy). The results are the same bit for bit (compare_tensors,
    compare_llm, compare_llama). A 50M-weight Llama-shaped model now runs in about 380 MB
    (from 3 GB) and three times faster.

47. `bits(x)` and `from_bits(n)` (1 Dec 2026): a decimal's 64 bits (IEEE 754) as a whole
    number, and back, like Rust's to_bits and from_bits. Decision: added because the
    compiler written in Nunn must write a decimal's exact bits into assembly and tell 0.0
    from -0.0 (which print the same), which the earlier halving-and-doubling could not;
    selfhost/x86.nn now uses bits(). tests/cases/bits.nn.
48. The optimiser in Nunn (1 Dec 2026): selfhost/opt.nn ports compiler/src/opt.rs and the
    constant propagation of ssa.rs: copy coalescing, folding inside blocks, SSA form
    (Cooper-Harvey-Kennedy dominators, dominance frontiers, semi-pruned phis, renaming
    along the dominator tree), sparse conditional constant propagation, dead code and
    unreachable blocks. `compare_selfhost_ir.py --opt` and `compare_selfhost_asm.py --opt`
    hold it to `nunnc ir` and `nunnc asm` with the optimiser on, and selfhost/nunnc.nn now
    optimises by default (`--no-opt` leaves it out, like NUNN_NO_OPT=1), so
    tools/bootstrap.sh compares the self-built compiler with `nunnc asm` as it is normally
    used, and with the optimiser off as well. Decisions: whole-number folding checks for
    overflow with comparisons and 21-bit limbs, since an overflowing Nunn program stops
    with a mistake; a decimal the optimiser works out has no literal to copy, so the IR
    printer now writes every decimal as Rust's {:?} does from its exact value (all its
    digits, from bits()), then the fewest digits that read back the same, the nearer of
    the two candidates and the even one on a tie (checked against Python's repr on 1500
    random decimals).

50. A quantum simulator and OpenQASM (1 Dec 2026): quantum/quantum.nn is the first quantum
    backend, a state-vector simulator written in Nunn (decision 6: a quantum computer is a
    co-processor that runs circuits). Circuits are built in Nunn (`gate`, `measure`) or
    read from OpenQASM 2.0 (`from_qasm`: registers, every qelib1 gate up to ccx and cswap,
    parameters as expressions such as -3*pi/4, whole-register gates, measure, reset,
    barrier) and written back (`to_qasm`). `state`, `probabilities` and `counts(c, shots,
    seed)` run them; measurements in the middle of a circuit collapse the state shot by
    shot. tests/compare_quantum.py checks random circuits against numpy's Kronecker-product
    unitaries (to 2e-16) and the interpreter, `nunnc run` and native code against each
    other. Decisions: amplitudes are two lists of decimals (Nunn has no complex numbers
    yet); Qiskit's order (qubit 0 is the lowest bit; outcomes are written highest bit
    first); a small Park-Miller generator gives the same shots in every way of running
    Nunn. Not yet: custom gate definitions, if-statements, OpenQASM 3, noise.
    Found on the way: a native program stopped with a Rust panic when pushing onto a
    record field declared as a plain `list` (tests/cases/push_field_list.nn); fixed in
    compiler/src/capi.rs to match the IR machine.

51. Chat models and sampling (1 Dec 2026): llama.nn's tokenizer now turns added tokens
    written in the text (<|im_start|>, <|im_end|>, <|endoftext|>) into their own ids, as
    Hugging Face tokenizers do; `chatml(system, user)` writes the ChatML prompt that SmolLM,
    Qwen and others are tuned on, and `complete_turn` stops at the model's end-of-turn
    token. The AI service asks an instruction-tuned model in that form, with the note as
    background. `sampling(temperature, top_k, seed)` draws from the top_k likeliest tokens
    instead of taking the likeliest, with the seeded generator, so the same seed gives the
    same text in every way of running Nunn. Decision: a fixed ChatML template rather than
    running the Jinja templates that models ship with, since Nunn has no Jinja; models
    with other templates get their prompt written by the caller.
    Found on the way: native programs printed a NUL character (code 0) as a space; they
    now write text with its length (gn_print_bytes), like the interpreter
    (tests/cases/text_nul.nn).

52. ARM64 code generation in Nunn (1 Dec 2026): selfhost/arm64.nn ports compiler/src/arm64.rs
    (AArch64, AAPCS64: Raspberry Pi, phones, ARM servers). It shares x86.nn's analyses
    (live blocks, lazy registers, fused comparisons, register allocation, now given the
    machine's callee-saved registers), its data section and string table, as the Rust
    targets share theirs. `compare_selfhost_asm.py --target arm64` (with and without --opt)
    holds it to `nunnc asm --target arm64`, line for line, and selfhost/nunnc.nn takes
    `--target arm64`. So the compiler written in Nunn can now build ARM64 programs; the Rust
    compiler's ARM64 output, which this matches, runs on a real ARM64 machine in CI.

53. Copy on write (1 Dec 2026): in compiled code (`nunnc run` and native programs) binding a
    list, map or record no longer copies it. A list is a handle (what a variable holds)
    pointing at shared items; `own` makes a new handle on the same items, and the first
    change through either handle copies the items it changes (Rust's Rc::make_mut), one
    level at a time. A change deep inside a value (`a[i][j] = v`, `push(a[i], v)`,
    `p.items[0] = v`, `remove(m[k], key)`) now reaches the inner value with two new
    internal calls in the IR, `index_mut` and `field_mut`, which separate that item from
    the copies sharing it before it is changed; reading never copies. The interpreter is
    unchanged: the language still has value semantics, and every program prints what it
    printed before (tests/cases/copy_on_write.nn checks the hard cases: nested changes,
    closures, globals, records in lists, a list put inside itself, loops changing what they
    go through). Decisions: tensors are still copied when bound (their rows are views on
    shared storage); once a program makes a vector store, binding copies everything at once
    as before, because copying a store reseeds its graph and must happen on the bound side;
    for loops share the list's items instead of copying them. The memory accounting of
    tasks is unchanged (it follows the interpreter's model, not the real copies).
    Also in the native runtime: boxed values are reused instead of freed and allocated
    again, the program's static strings are read and checked once (text constants and
    built-in names were turned into new texts on every use), and one-character ASCII texts
    (indexing and looping over text) are shared. Effect on the self-hosted compiler: it
    checks itself in 5.8 s instead of 12.7 s, and compiles itself in about 35 s instead of
    76 s (2-core test machine, under load); the assembly is unchanged.
    Found on the way: a native program stopped with a Rust panic when setting an item of a
    record field declared as a plain `list` or `map` (tests/cases/set_field_list.nn).
54. RISC-V code generation in Nunn (1 Dec 2026): selfhost/riscv64.nn ports
    compiler/src/riscv64.rs (RV64GC, lp64d: compare-and-branch for fused comparisons,
    overflow found by comparing results, branches that jump over a `j` for reach). Like
    arm64.nn it shares x86.nn's analyses, data section and string table.
    `compare_selfhost_asm.py --target riscv64` (with and without --opt) holds it to
    `nunnc asm --target riscv64`, line for line; selfhost/nunnc.nn takes `--target riscv64`
    and tools/bootstrap.sh checks the self-built compiler's RISC-V assembly of itself. The
    compiler written in Nunn now builds for all three 64-bit targets.
55. The AI service picks its model (1 Dec 2026): aios/ai/models.nn works out from a model's
    config.json how many weights it has (embeddings, attention with grouped key/value
    heads, the SwiGLU MLP, norms: exactly the count in the weight files, checked by
    tests/compare_llama.py) and the memory it needs loaded (4 bytes a weight as llama.nn
    keeps them, the cache for 2048 tokens, 10% more). `aios-ai` given a folder of model
    folders runs the largest one that fits in this machine's memory budget by the
    planner's rule for the power mode (`--mode`, else /etc/aios/power-mode, else
    balanced): 40%, 25% or 12% of memory left free plus 0.5 GB; of two the same size it
    takes the instruction-tuned one (its name says Instruct or chat). New built-in
    `folders(folder)`: the folders in a folder, in order, as files() gives the files (the
    interpreter, both checkers, the runtime, native code). Decision: the service chooses
    among the models actually installed rather than the planner's fixed list of GGUF
    models, because it runs them itself (llama.nn) and the planner's list is for
    llama.cpp; the planner's memory rule is shared so both leave the same room.
56. Real models and ARM64 images, checked in CI (1 Dec 2026). The development sandbox
    cannot download models or run ARM64 machines, so two CI jobs do it on every push
    (.github/workflows/native.yml): `real-model` downloads SmolLM-135M and
    SmolLM2-135M-Instruct from Hugging Face; tests/check_real_model.py runs llama.nn
    natively on the first and compares token ids, next-token scores (relative 1e-3) and
    greedy continuations with numpy computing transformers' Llama formulas from the same
    files (a different token is allowed only at a near tie), and `aios-ai` given the
    folder of both answers two questions with the instruction-tuned one. `image-arm64`
    builds the AIOS image on an ARM64 runner (tools/make_image.sh now builds for the
    machine it runs on; tools/unpack_kernel.py turns a gzip or EFI zboot kernel into the
    plain Image qemu boots) and boots it in qemu-system-aarch64 on the virt board.
57. Gates defined in OpenQASM programs (1 Dec 2026): quantum.nn reads `gate name(a, b) x, y
    { ... }` definitions, also in terms of other defined gates, and expands each use
    into built-in gates with the parameters worked out; parameter expressions now take
    parameter names and OpenQASM 2.0's functions sin, cos, tan, exp, ln and sqrt.
    tests/compare_quantum.py makes random definitions (nested, with expressions such as
    cos(alpha)*beta) and checks the states against numpy applying the same expansion.
    Decision: a defined gate is expanded when it is read, so the simulator, to_qasm()
    and counts() only ever see built-in gates (to_qasm writes the expansion); keeping
    definitions in the written QASM can come later. Not yet: if-statements, opaque gates,
    OpenQASM 3, noise.
58. 32-bit targets in Nunn (1 Dec 2026): selfhost/i386.nn ports compiler/src/i386.rs (i686,
    cdecl: 64-bit whole numbers in two words, SSE2 decimals, results on the x87 stack)
    and selfhost/armv7.nn ports compiler/src/armv7.rs (ARMv7-A armhf: AAPCS-VFP argument
    places, movw/movt constants, VFP decimals). x86.nn's data section now takes the
    address directive (.quad or .long) and the EABI padding, as the Rust one does.
    `compare_selfhost_asm.py --target i686` and `--target armv7` hold them to `nunnc asm`,
    nunnc.nn takes both targets, and tools/bootstrap.sh checks the self-built compiler's
    assembly of itself for every target. The compiler written in Nunn now covers every
    machine the Rust compiler does. Decision: argument lists mix numbers and texts
    (["imm64", 5], ["str", "x"]), so the code generators convert with int()/text()
    where only one kind can arrive, which is all the checker needs to see.
59. Models in 8 bits (2 Dec 2026): `quantize(t, bits, per_row: true)` gives each row (each
    t[i]) its own f32 scale instead of one for the whole tensor; it prints as
    `(i8, row scales [...])` and `sizeof` counts 4 bytes a row for the scales. `read(file,
    quantize: 8)` (or 4) quantizes every decimal tensor with two or more dimensions of a
    .safetensors file per row as it is read; other tensors and other files are read as
    they are (`quantize:` on another kind of file is a mistake). The compiled runtime
    reads such a file one tensor at a time and quantizes each matrix one row at a time,
    so the full-width weights are never in memory together: a 50M-weight SmolLM-shaped
    model loads in 53 MB instead of 198 MB, and makes tokens about 1.5x faster (an 8-bit
    `W · x` reads a quarter of the memory). llama.nn has `load_bits(folder, 8)` and
    `use_bits(folder, 8)`; aios/ai/models.nn works out a model's 8-bit size too, and the
    AI service runs a model in 8 bits when it fits only that way, so a machine with
    0.7 GB to spare runs Qwen2.5-0.5B in 8 bits rather than SmolLM-135M in full width
    (`aios-ai --bits 8` forces it). Decisions: per row rather than per block of 32 (as
    GGUF's Q8_0 does) because a row is what `W · x` reads at once and it needs no new
    tensor layout; a larger model in 8 bits is preferred to a smaller one in full width,
    because per-row 8-bit weights change a model's scores little (tests/compare_llama.py
    measures it; tests/check_real_model.py checks SmolLM-135M in 8 bits against numpy in
    CI); 4-bit values were still stored a byte each while running (until decision 63). Rounding is half to even in f32 with the
    scale = the row's largest size / 127 (or / 7) in f64 then rounded to f32, the same in
    the interpreter, the runtime, numpy and on every machine. Also: t[i] of a quantized
    tensor now works out only that row (it used to undo the quantization of the whole
    tensor, which made each token's embedding lookup slow).
60. Prompts all at once, and several apps at once (2 Dec 2026): llama.nn sends rows of
    tokens through each layer as one matrix, so each weight matrix is read once for all of
    them: a whole prompt at first (its tokens are the rows), then one new token for each
    prompt still going. `run_many(prompts, ns, stops)` and `complete_many(prompts, kinds,
    ns)` run several prompts together; run(), complete_line() and complete_turn() are
    run_many with one. Attention still goes row by row over each prompt's own cache as it
    stands after that row's token, and the norms row by row, so every score is the same to
    the last bit as one token and one prompt at a time (checked on a 50M-weight model in
    full width and 8 bits, and by tests/compare_llama.py: six prompts at once give each
    its own text). The output matrix is applied only to the last row of each prompt. The
    AI service answers the requests waiting together as one batch (up to 8 at once,
    service.answer_all). On the 50M-weight model a 64-token prompt now takes 0.5 s
    instead of 7.1 s, and four requests of 40 tokens each 4.5 s instead of 13 s (2.9 s
    instead of 6.8 s in 8 bits). For this the f32 product `W · B` with B [k, m] keeps
    the m sums of a result row side by side (with fixed-size code for m up to 8, which
    the C compiler turns into vector instructions); each sum still adds its products in
    order from 0, so the results are those of m separate products to the last bit.
    Decision: a single prompt's next token stays one plain sum in order per output (no
    reordering for vector instructions), as decided for every machine (decision 21); an
    f32 `W · x` now works out four rows' sums side by side instead (each still in order),
    about 20% faster. Doing the same for 8-bit rows was measured slower, so it is not
    done there.
61. OpenQASM if-statements (2 Dec 2026): `if(c==3) x q[0];` runs a gate, measurement or
    reset only when the classical register c holds 3 (c[0] the lowest bit), as each shot
    reaches it; a gate defined in the program, or a statement over a whole register,
    looks at the condition once for the whole statement. `gate_if(c, name, qubits,
    params, first, size, value)` does the same from Nunn. Decisions: state() and
    probabilities() run no measurements, so the classical bits stay 0 there and a gate
    under a condition runs only when its value is 0; to_qasm() writes one classical
    register c, or, when conditions look at parts of the bits, one register per part (c0,
    c1, ...), since a condition compares a whole register. tests/compare_quantum.py now
    also makes random dynamic circuits (measurements in the middle, resets, conditions on
    whole or partial registers) and checks the counts against the exact chance of every
    outcome, which numpy works out by following both results of each measurement.
    quantum_test.nn teleports a qubit (all four corrections come up; the teleported 1
    always arrives; a teleported ry(1.2) state read 1 in 1272 of 4000 shots, sin(0.6)^2 =
    0.3188 expected).
    Noise, the same day: `noisy_counts(c, shots, seed, p)` runs a circuit on a model of
    a noisy device: after each gate, each qubit it acted on gets an X, Y or Z error (one
    of the three, equally likely) with chance p, the depolarizing channel. Each shot
    follows its own errors (simulated one at a time); counts() is noisy_counts with p = 0
    and gives the same counts as before. compare_quantum.py checks random noisy circuits
    against numpy's density matrix with the same channel. Not yet: readout errors, other
    noise channels, opaque gates, OpenQASM 3.
62. Local sockets, and the AI service answers through one (2 Dec 2026): new built-ins
    `listen(path)`, `connect(path)`, `accept(server)`, `waiting(server)`, `send(c, line)`,
    `receive(c)` and `close(s)`, in the interpreter, both checkers, the runtime and native
    code on every target. Decisions: a socket is a whole number (counting up from 1 in each
    run, the same everywhere) rather than a new kind of value, so nothing else in the
    language changes; messages are lines (send() refuses a newline; receive() gives the
    line without it, and "" once the other side has closed), so any program can talk to
    a Nunn server with `printf 'question\n' | socat - UNIX-CONNECT:path`; only local (Unix)
    sockets for now, since AIOS apps and the AI service share one machine; listen()
    replaces a socket file left by an earlier run and close() of a server removes it;
    writing to a closed connection is a mistake the program sees (SIGPIPE is ignored in
    native code, as in Python). waiting() lets a single-threaded server gather every
    connection waiting before it answers. The AI service (service.nn) now listens at
    folder/socket as well as reading folder/ask: `service.serve(folder, server)` answers
    the connections and files waiting together as one batch; a request or answer travels
    as one line with newlines written `\n` and backslashes `\\` (service.pack/unpack);
    `service.ask(socket, request)` is the app's side, and aios/ai/aios-ask.nn the
    command (`aios-ask "When does water boil?"`). A question through the socket is
    answered at once instead of on the next 50 ms check of the folder (a round trip with
    the tiny model takes ~40 ms in all; the service now checks every 10 ms when idle). The
    AIOS image starts the service and asks it through the socket at boot. waiting(c) on
    a connection says whether a whole line (or the end) has come, so the service takes
    only the requests that are in and keeps the other connections for later; one that
    sends nothing is let go after 500 checks (service.PATIENCE, about 5 s when idle), so
    a slow or stuck app cannot hold up the rest. Not yet: network sockets.
    Native programs now send each printed line out as soon as it is printed, also into a
    pipe or a file (line-buffered stdout), so a service's lines reach the system log as
    they happen rather than when it stops; the output itself is unchanged.
    Search, the same day: keywords and the meaning of words are now matched on a light
    English stem (a final "s" dropped, "ies" made "y"; words ending in "ss", "us", "is" and
    words of 3 letters or fewer kept), in the interpreter and the runtime alike, so
    "When does water boil?" finds "Water boils at 100 degrees Celsius" (before, the
    built-in embedder ranked it fourth and the tiny model answered nonsense; the image
    check in CI expected the right answer, so it could not have passed). In
    examples/search.nn "share price of stocks" now finds the note about shares more
    strongly.
63. 4-bit tensors take half a byte per value (2 Dec 2026): the runtime (interpreter
    output unchanged) keeps a tensor quantized to 4 bits two values to a byte, the first
    in the low half, as signed values from -8 to 7, so a model read with `quantize: 4`
    (or `aios-ai --bits 4`) now takes half the memory of 8 bits, as sizeof() already
    counted it (40 matrices of 1024 x 4096: 76 MB less at peak). A product with model
    weights reads the 4-bit values straight from their bytes, four rows' sums side by
    side (each sum still adds its products in order from 0, so every result is the same
    to the last bit as before and as numpy's): a 2048 x 2048 matrix times a vector takes
    1.8 ms instead of 2.3 ms. Rows that start in the middle of a byte (an odd number of
    values per row) and t[i] views are unpacked as they are read.
    tests/cases/quantize4.nn; compare_llama.py also checks both models in 4 bits against
    numpy; compare_tensors.py makes taller matrices too.
64. Readout errors in the quantum simulator (2 Dec 2026): `device_counts(c, shots, seed,
    noise, readout)` is noisy_counts() on a device that also reads each measured bit
    wrongly with chance `readout`. Decisions: the error is in the recorded bit only (the
    qubit stays as the measurement left it, so a later gate or measurement sees the true
    result), and a condition looks at the recorded bit, as on real hardware; the flip is
    the same both ways (0 read as 1 as often as 1 read as 0). noisy_counts() is
    device_counts() with readout 0, and with readout 0 no extra random numbers are drawn,
    so every count from before stays the same. compare_quantum.py gives its noisy
    circuits a readout error too and checks the counts against numpy's density-matrix
    chances with the flips applied to the outcomes. Not yet: different chances for
    0 -> 1 and 1 -> 0, other noise channels, OpenQASM 3, real hardware.
65. Large products use every core (2 Dec 2026): in compiled code a matrix product with
    more than about 260,000 multiply-adds (f32, or model weights in 8 or 4 bits, times a
    vector or a matrix) splits its result rows among threads, one per core
    (std::thread, no outside crates; NUNN_THREADS=n sets how many). Decision: rows are
    split, never a sum, so each result is worked out by one thread exactly as before and
    the number of threads never changes a single bit (tests/cases/big_products.nn gives
    the interpreter's numbers with 1, 2, 3 and 7 threads). A 2048 x 2048 4-bit matrix
    times a vector: 1.1 ms on 2 cores instead of 1.8 ms. New built-in `threads()` /
    `threads(n)` reads and sets the number (the interpreter only keeps it); the AI
    service uses half the cores in eco mode and says how many it uses.
66. OpenQASM 3 in and out (2 Dec 2026): from_qasm() also reads the part of OpenQASM 3
    that says what an OpenQASM 2.0 circuit can: `OPENQASM 3;` / `3.0`, `include
    "stdgates.inc"`, `qubit[n] q;` and `bit[n] c;` (and single `qubit q;` / `bit b;`),
    `c = measure q;` and `c[0] = measure q[1];`, `if (c == 3) stmt;`, `if (c[0] == 1)`
    on one bit, and `if (...) { ... }` blocks (the condition is looked at once for the
    whole block, as for a statement over a whole register), the stdgates names `phase`
    and `cphase` (as p and cp), gate definitions, and `/* */` comments. to_qasm3(c)
    writes a circuit as OpenQASM 3; to_qasm() still writes 2.0, which more tools read.
    Decisions: anything OpenQASM 3 adds beyond that (classical types and arithmetic,
    loops, subroutines, timing, nested if) gives a clear "not read yet" error rather than
    a guess; to_qasm3 keeps the qelib1 names (u3, cu1, ...) that stdgates.inc also
    defines. compare_quantum.py turns every random circuit into OpenQASM 3 with its own
    small Python rewriter, independent of to_qasm3, and checks both ways give the same
    circuit.
67. The AI service answers from a folder of documents (2 Dec 2026): `aios-ai` takes a
    notes file as before or a folder (service.use_notes), whose text files (.txt, .md,
    ...) are split into pieces of whole sentences of about 48 words with vectors() and
    found by meaning and keywords; the piece found is the note the model answers from
    (in its chat form with an instruction-tuned model). service.note_for(question) says
    which piece, and from which file, a question would use. Decision: a path is a folder
    when path + "/." exists (no new built-in needed). The tiny built-in model only knows
    its own notes, so useful answers from your documents need a real model (SmolLM2 or
    larger).
68. GGUF files (2 Dec 2026): `read("model.gguf")` reads llama.cpp's format, in the
    interpreter (weights.py) and the runtime (weights.rs), without outside code:
    `{"metadata": map, "tensors": map}`, the metadata as numbers, text, true/false and
    lists (a u64 beyond 64-bit whole numbers wraps, as in compiled code), the tensors in
    the file's order, each shaped as its GGUF sizes in reverse (GGUF lists the
    fastest-changing size first). F32, F16, BF16, F64, I8, I16, I32 and I64 load as
    safetensors' do; the block formats Q8_0 and Q4_0 are expanded to f32 (each value is
    its block's f16 scale times its whole number, one f32 multiplication), and
    `quantize: 8` or `4` quantizes per row as it reads, as for .safetensors. The
    K-quants Q4_K, Q5_K and Q6_K (blocks of 256 values with 6-bit sub-block scales and
    mins, or 8-bit scales for Q6_K; what Q4_K_M and Q5_K_M files hold) are expanded to
    f32 the way ggml's dequantize_row_q4_K/q5_K/q6_K walk a block, each product and
    difference rounded to f32. Versions 2 and 3; `general.alignment` is honoured.
    Decisions: one map with the metadata and the tensors side by side, since a GGUF
    model's settings and tokenizer live in its metadata; Q2_K, Q3_K, Q4_1, Q5_0 and the
    IQ formats give a clear "cannot load yet" error. The K-quant layouts were written
    from the format's description without a real file at hand; tests/check_real_gguf.py
    runs SmolLM2-135M-Instruct's published Q4_K_M file against its safetensors in CI
    (marked informative until it has passed once). tests/compare_gguf.py writes random GGUF files (every metadata type,
    nested lists, every tensor type above, both versions, two alignments, broken files)
    and checks the interpreter value by value against its own plain-Python reader, and
    nunnc run and native code against the interpreter, bit for bit; tests/cases/gguf.nn.
    llama.nn runs a Llama model from its GGUF file: `llama.load_gguf(path, bits)` gives
    [model, tokenizer] (settings from `llama.*` metadata, tensors renamed to the Hugging
    Face names, the BPE tokenizer from tokenizer.ggml.tokens/merges/token_type, control
    tokens as the added ones); `llama.use_bits("model.gguf", 8)` and `aios-ai
    model.gguf` work too. Decision: llama.cpp's converter permutes a Llama model's q and
    k rows into pairs for its rotary positions; instead of undoing that (which would need
    the full-width matrices in memory before quantizing), the model runs with rotary
    positions on interleaved pairs (record field `interleaved`), which gives the same
    values in another order. compare_llama.py writes both random models as GGUF the way
    convert_hf_to_gguf.py does (F32, permuted q/k) and checks the token ids and that
    the scores are within 1e-4 of numpy's (6.8e-6 and 1.1e-5: attention adds q's values
    in the permuted order).
    CI, the same day: .github/workflows/native.yml had not been valid YAML since 1 Dec
    (two `run:` values held ": " in plain text), so GitHub ran none of its jobs; fixed
    (ed5bbae). The first runs will show whether the jobs added since then pass.
    Next for real models (found while trying to have the planner, aios/planner.nn, name
    an aios-ai command for its choice): none of the planner's catalogue runs on llama.nn
    yet. Llama 3 needs its own pre-tokenizer pattern (not GPT-2's) and, for 3.1/3.2, its
    rope scaling; Qwen2.5 needs the q/k/v biases; Phi-3 its fused qkv and gate_up
    matrices; Gemma 2 its soft-capping and extra norms; and Q3_K/Q2_K blocks are not read.
    SmolLM/SmolLM2 (Llama architecture, GPT-2 BPE) are what runs today.
69. Sentence embeddings from real models (2 Dec 2026): aios/ai/bert.nn runs BERT-family
    encoders (all-MiniLM-L6-v2, bge-small-en, e5-small and other sentence-transformers
    models) from their published folders: config.json, model.safetensors (with or without
    the "bert." prefix), tokenizer.json or vocab.txt + tokenizer_config.json, and
    modules.json / 1_Pooling/config.json / sentence_bert_config.json for the pooling (mean
    or [CLS]), the length-1 scaling and the longest text. The tokenizer is WordPiece with
    BERT's normalizer (control characters out, ideographs apart, lower case and accents
    stripped for uncased models, words split at punctuation, special tokens such as
    [MASK] kept whole). The Unicode facts it needs and the built-ins do not give
    (punctuation, control, space and Mn classes, and what accented letters become) are
    generated from Python's unicodedata into aios/ai/bert_unicode.nn by
    tools/gen_bert_unicode.py. Decisions: GELU's erf is computed in Nunn
    (Abramowitz-Stegun 7.1.26, within 1.5e-7) rather than adding an erf built-in, since
    the result is f32 anyway; accents are stripped from characters below U+2000 only and
    decomposed text is not recomposed (NFC) first, which only matters for unusual text in
    cased models; a model without modules.json gets mean pooling and length-1 vectors.
    rag.use_embedder(folder) makes rag.nn store each note with the model's vector
    (store(dim: n), add(..., vector:)) and search with the question's vector (hybrid
    meaning + keyword search, as before); the AI service picks the quickest embedding
    model installed among its models (models.embedder(); models.installed() now leaves
    embedding models out of the language-model choice), or the one --embedder names.
    tests/compare_bert.py checks two random models (uncased + tokenizer.json + mean +
    normalize + erf GELU; cased + vocab.txt + [CLS] + tanh GELU) on 13 texts in several
    scripts against a reference tokenizer written from Hugging Face's rules and numpy's
    BertModel: ids identical, vectors within 2e-7, interpreter = nunnc run = native.
    CI downloads all-MiniLM-L6-v2 (tests/check_real_embedder.py) and runs the service with
    it. Not yet: batching several texts, cross-encoders for re-ranking, XLM-R
    (SentencePiece) multilingual models.
70. lines() splits at "\n", "\r\n" and "\r" only (2 Dec 2026). The interpreter used
    Python's splitlines(), which also breaks at U+2028, U+0085, form feed and others,
    while compiled code broke at "\n" only (and left a "\r" alone): the same program
    gave different notes in compare_bert.py. Both now follow the one rule;
    tests/cases/text_lines.nn.
71. Qwen2 and Llama 3 models (2 Dec 2026): llama.nn reads the pre-tokenizer of
    tokenizer.json as steps instead of assuming GPT-2's: ByteLevel with its regex
    ("gpt2"), a Split with Llama 3's regex (numbers in runs of up to 3 digits, "llama3")
    or Qwen2's (single digits, "qwen2"), and Digits (each digit or each run apart), which some
    tokenizers put before ByteLevel; a published tokenizer now gets exactly its own steps. The new
    pattern is written out by hand like GPT-2's (pieces_v3: a contraction in any case;
    letters with one character before them that is not a line break, letter or number;
    digits; a space, other characters and line breaks; spaces up to the last line break).
    Also: `ignore_merges` (a piece in the vocabulary is one token), ids the
    post-processor puts first (Llama 3's <|begin_of_text|>), biases on the query, key
    and value matrices (Qwen2), and chat_prompt(), which writes Llama 3's chat headers
    when the tokenizer has them and ChatML otherwise (the service uses it). Decision: a
    Split regex llama.nn does not know is taken as GPT-2's, and the normalizer (Qwen2's
    NFC) is not applied. compare_llama.py checks the three tokenizers against Python's
    re on 15 prompts and a model with biases against numpy; CI checks
    Qwen2.5-0.5B-Instruct against numpy (check_real_model.py now follows the tokenizer's
    steps, and has a prompt with numbers). A GGUF file's tokenizer gets the same steps
    from llama.cpp's name for its pre-tokenizer (tokenizer.ggml.pre: "llama-bpe" is Llama
    3's, "qwen2" Qwen2's), <|begin_of_text|> first when tokenizer.ggml.add_bos_token says
    so, and its chat form from its tokens or tokenizer.chat_template. This covers two of
    the gaps listed under 68 (Llama 3's pattern, Qwen2.5's biases). Rotary scaling
    from config.json's rope_scaling is followed too: "llama3" (Llama 3.1 and 3.2: slow
    pairs divided by `factor`, fast ones kept, those between blended) and "linear"; the
    frequencies are worked out once at load (record field `freqs`, empty for none).
    Other kinds (dynamic, yarn) are left out: they only change prompts longer than the
    original context. CI checks Llama-3.2-1B-Instruct (an ungated copy) against numpy.
72. SentencePiece-style tokenizers (2 Dec 2026): llama.nn also reads the tokenizer.json
    of Llama 2, TinyLlama and Mistral models: spaces written "▁" by the normalizer
    (Prepend + Replace: each text between added tokens gets a "▁" in front and is one
    piece) or by the Metaspace pre-tokenizer (cut before each "▁"; prepend_scheme
    "first" puts "▁" only at the very start), BPE over characters rather than bytes,
    a character not in the vocabulary as its UTF-8 bytes (<0x0A> ...: byte fallback),
    <s> first from the post-processor, and decoding that drops the one space at the
    start (continuation() keeps it, for text that follows a prompt). The chat form is
    taken from the added tokens or, failing that, from the chat template in
    tokenizer_config.json: ChatML, Llama 3, Zephyr (<|user|> ... </s>, TinyLlama) or
    [INST] (Llama 2, Mistral); the service asks in that form. Decision: as Hugging Face's
    tokenizers library does, the normalizer form puts "▁" before every text between
    added tokens ("Hi</s>there" gives "▁there"). compare_llama.py checks both forms
    against a reference written here (byte fallback included) and a model's
    complete_line(); CI checks TinyLlama-1.1B-Chat-v1.0 against numpy (without the
    8-bit pass: check_real_model.py --no-8bit). Not yet: Gemma's tokenizer
    (SentencePiece with a different normalizer), Unigram models (T5, XLM-R).
73. Asymmetric readout errors, and calls with more than six values in x86-64 code
    (2 Dec 2026). quantum.nn: `readout_counts(c, shots, seed, noise, p01, p10)` records a
    true 0 as 1 with chance p01 and a true 1 as 0 with chance p10 (real devices misread a
    1 more often: the qubit can decay while it is read); device_counts() is
    readout_counts() with p01 = p10 and draws exactly the same random numbers, so every
    count from before is unchanged. compare_quantum.py gives every other noisy circuit
    with readout errors different chances and checks the counts against numpy's density
    matrix with the per-bit flips applied. Found on the way: x86-64 native code could not
    call a function with more than six whole-number (or val) values, so no program using
    quantum.nn (gate_if() takes seven) could be built natively, and compare_quantum.py
    --native failed (CI would have shown it, had the workflow file parsed). Now the
    seventh value on goes on the stack, the last pushed first and the stack kept 16-byte
    aligned at the call, and the function reads them above its return address; the same
    in compiler/src/x86.rs and selfhost/x86.nn (identical assembly). ARM64 and RISC-V
    take eight in registers, as before; tests/cases/many_args.nn.
74. Phi-3 models, and decoding broken UTF-8 as Python does (2 Dec 2026). llama.nn runs
    Phi-3's layout: q, k and v in one matrix (self_attn.qkv_proj, q's rows first) and gate
    and up in another (mlp.gate_up_proj). Decision: the fused matrices are used as
    published, and each token's result is cut into its parts, rather than splitting the
    matrices at load; that works the same for 8- and 4-bit weights (a quantized matrix
    cannot be cut by rows without reading it in full width first) and reads each matrix
    once. Phi-3's tokenizer is Llama 2's (SentencePiece-style, 72). compare_llama.py
    checks a fused model against numpy running the same weights unfused. Not yet:
    Phi-3's "longrope" scaling (the 128k-context variants use it even on short prompts;
    the 4k ones do not), and no Phi-3 check in CI (3.8B weights in f32 do not fit beside
    numpy's copy on the runner).
    from_utf8() (the text of a model's token bytes) now decodes broken sequences exactly
    as Python's decode(errors="replace") and Rust's from_utf8_lossy do: overlong forms,
    surrogates, values past U+10FFFF and bytes F5-FF are broken, and one "�" stands for
    the longest start of a sequence that could have been valid. Before, a random model's
    SentencePiece byte tokens F0 8F 8B B5 decoded to U+F2F5 instead of four "�".
    compare_llama.py checks 1500 random byte strings against Python.
75. Gemma and Gemma 2 models (2 Dec 2026). llama.nn reads model_type "gemma" and
    "gemma2" from config.json: norm weights are offsets from 1 (1 is added once at load),
    embeddings are multiplied by sqrt(hidden_size), the MLP uses GELU in its tanh form,
    the output is the embedding matrix; Gemma 2 also normalises the attention's and the
    MLP's results before adding them (post_attention_layernorm, pre_ and
    post_feedforward_layernorm), scales queries by query_pre_attn_scalar^-1/2 and
    soft-caps attention and output scores (cap tanh(x / cap)). tanh is worked out from
    exp in Nunn rather than added as a built-in. Gemma's tokenizer is SentencePiece-style
    without a "▁" in front and with a decoder that keeps the first space: llama.nn now
    puts "▁" in front only when the normalizer has a Prepend step and drops the first
    space only when the decoder says so (a Strip step, or Metaspace). Its chat form is
    <start_of_turn>user ... <end_of_turn> <start_of_turn>model, with a system text put at
    the start of the user's turn (Gemma has no system turn). Decisions: the embedding
    scale is sqrt(dim) in f32, as transformers computes it for a model loaded in f32 (in
    bf16 it rounds it to bf16); Gemma 2's sliding window (4096 tokens on every other
    layer) is not applied, which only changes prompts longer than that. compare_llama.py
    checks a Gemma 2-style random model (small caps, so they matter) and Gemma's
    tokenizer form against numpy and the reference. Not yet: Gemma 3 (q/k norms, local
    and global rotary bases), and no Gemma check in CI (the smallest, 2B, is too large
    for the runner in f32 beside numpy's copy).

76. The attack lab (3 Dec 2026), the first step of phase 5 ("breaking and cracking codes
    first"). tests/attack/ attacks only this project's own code: fuzz_lang.py mutates every
    program in the repository (random characters, tokens from other programs, extreme
    numbers and texts, deep nesting, swapped and cut lines) and runs the mutants through
    the interpreter and `nunnc parse/check/run`, looking for crashes rather than
    differences: a Python traceback, a Rust panic, death by a signal, or a front end that
    hangs. Mutants run in a scratch folder and only when they touch no files, sockets or
    imports, so the fuzzer cannot harm the checkout. Findings, all fixed:
    (a) deeply nested code crashed nunnc (a stack overflow abort at ~5000 brackets, or a
    30000-term sum in check/run) and gave the interpreter a misleading "a function called
    itself too many times" at ~300 brackets. Decision: code may be nested at most 256
    levels (docs/grammar.md rule 14), counted in the same places by all three parsers
    (interpreter, compiler/src/parser.rs, selfhost/parser.nn), and nunnc and the
    interpreter now run on threads with large stacks so 256 levels always fit.
    tests/attack/nesting.py tries fourteen ways of nesting at the limit and just past it.
    The self-hosted parser, being a Nunn program limited to 900 calls inside each other,
    reads chains up to the limit but stops with that error on brackets nested more than
    about 70 deep; raising the call limit everywhere is left for later.
    (b) The interpreter allowed about 200 recursive Nunn calls where compiled code allows
    899; it now counts calls and stops at exactly the same depth (MAX_CALLS).
    (c) zeros(300, 10^12) killed nunnc with an allocation failure and gave a numpy
    traceback. Now a tensor holds at most 2^34 values, and an allocation that fails is the
    mistake "this tensor would be too large for memory", the same in both.
    tests/attack/timing.py (below) attacks the cryptography's timing.
77. Bit built-ins (3 Dec 2026): bit_and, bit_or, bit_xor, bit_not, shift_left,
    shift_right (logical), wrap_add and wrap_mul on 64-bit two's complement words, in the
    interpreter, the runtime and both checkers (tests/cases/bit_words.nn). Decision:
    built-in functions rather than operators (`&`, `|`, `<<`): no new syntax in three
    parsers, names that say what they do, and `^` already means power. Wrapping is
    explicit (wrap_add) because ordinary overflow stays a mistake. In compiled code they
    are runtime calls for now; making them single machine instructions (new IR
    operations in every back end) is the next speed step for the cryptography below.
78. The Lotus cryptography library (3 Dec 2026), aios/lotus/, written in Nunn from the
    standards' text: SHA-512, SHA-384, HMAC, HKDF (sha2.nn), SHA3-256/384/512, SHAKE128/256
    (sha3.nn), AES-256 and AES-256-GCM (aes.nn), ChaCha20, Poly1305 and
    ChaCha20-Poly1305 (chacha.nn), X25519 (x25519.nn), ML-KEM-1024 (mlkem.nn) and the
    hybrid key exchange (kem.nn). Bytes are lists of 0-255 (bytes.nn). No cipher is
    invented; every algorithm is checked against published test vectors in
    aios/lotus/*_test.nn (FIPS 180-4 and FIPS 202 examples, RFC 4231, RFC 8439 including
    the Poly1305 edge cases of appendix A.3, FIPS 197, the GCM specification's AES-256
    cases 13-18, RFC 7748), and tests/compare_crypto.py checks hundreds of random inputs
    against Python's hashlib/hmac and, when the optional `cryptography` package (OpenSSL)
    is installed, against OpenSSL: AES-GCM, ChaCha20-Poly1305, X25519 and ML-KEM-1024
    (same key pair from the same seed, OpenSSL's ciphertexts decapsulated, ours
    decapsulated by OpenSSL, implicit rejection keys). Not yet checked: NIST's ACVP
    vectors for ML-KEM (OpenSSL's FIPS 203 implementation stands in until they are added).
    Constant time, by construction: no branch and no list position depends on a secret.
    AES has no S-box table (a table read at a secret position leaks through the cache):
    the S-box is computed as x^254 in GF(2^8) on bit planes (bit i of every byte of four
    blocks in one word), then the affine map; MixColumns doubles with a mask; GHASH
    multiplies bit by bit with masks. Poly1305 uses 26-bit limbs and picks its final
    reduction with masks. ML-KEM never divides a secret (KyberSlash): x mod q is
    x - q * ((x * 84552411148) >> 48), checked exactly for every x below 2^24, and
    decapsulation chooses between the real and the rejection key with masks. X25519 swaps
    with masks on all 255 ladder steps. Tags are compared by looking at every byte.
    tests/attack/timing.py measures this on native code the way dudect does (two classes of
    secret inputs, random order, Welch's t-test): a deliberately leaky comparison is found
    (t = -173) and every Lotus operation stays under the |t| = 5 limit (same, Poly1305,
    ChaCha20, AES, GHASH, HMAC: |t| <= 2.8). The interpreter is not constant time (Python
    shares small whole numbers), so secrets should be handled by compiled code.
    Decisions: hybrid key exchange (kem.nn) combines ML-KEM-1024 and X25519 as X-Wing does
    (SHA3-256 of both secrets, the X25519 ciphertext and public key, and a label), with
    our own label since X-Wing is defined for ML-KEM-768 only. The library lives in
    aios/lotus/ as one flat folder because modules are found from the main program's
    folder; a standard library folder searched after it (an open question in
    docs/grammar.md) would let aios/ai/ use it directly.
    Speed, native x86-64 (this machine), per operation: SHA-512 of 1 KB 3.0 ms, SHA3-256
    of 1 KB 4.4 ms, ChaCha20-Poly1305 of 1 KB 4.9 ms, AES-256-GCM of 1 KB 94 ms, X25519
    175 ms, ML-KEM-1024 key pair 69 ms, encapsulation 69 ms, decapsulation 76 ms. Slow
    because every bit operation is a runtime call (77); correct and constant time first.

79. The AI service under attack (3 Dec 2026). tests/attack/fuzz_service.py builds
    aios-ai and attacks it as a hostile app on the same machine could, asking an honest
    question after each attack. Findings: (a) an app that hung up before its answer
    stopped the service for every app (send() to a closed connection was a mistake that
    ends the program); (b) a 1 MB request kept it busy unpacking text character by
    character; (c) a file in ask/ that was not UTF-8 stopped it; (d) an app could plant
    a symbolic link in answers/ and make the service overwrite any file it may write;
    (e) a link in ask/ made it read any file it may read. Decisions, since a Nunn program
    cannot catch a mistake yet: send() gives true, or false when the other side has gone;
    receive() gives a line longer than 1 MiB in 1 MiB pieces (MAX_LINE), so no connection
    can make a program hold an endless line; read() turns bytes that are not UTF-8 into
    "�" (as receive() and from_utf8 already did); write() writes a fresh file (created
    with O_EXCL, so not even a planted link at the temporary name is followed) and renames
    it over the target, so it never writes through a link and readers never see half a
    file; files() and folders() leave symbolic links out. The service refuses requests
    over 4000 characters without running the model, and does not unpack longer lines.
    All nine attacks now pass. tests/cases/robust_io.nn.
80. Where imports are found (3 Dec 2026): `import a.b` looks next to the file that has the
    import, then next to the main program (as before), then in the folder above the main
    program. Before, only the main program's folder counted, so a library could not live
    in its own folder (aios/lotus/ could not be used from aios/ai/). The same rule in the
    interpreter, compiler/src/check.rs and lower.rs (find_module) and selfhost/checker.nn
    and lower.nn (parser.nn find_module, with paths normalised as text). One folder up,
    not every folder up to /, so what a program can import stays predictable.
81. Signed models, AI engine step 1 (3 Dec 2026): aios/lotus/signing.nn. A model (a file
    or a folder of files) has a manifest, the SHA-512 and name of every file; the manifest
    is signed with ML-DSA-87 (context "aios-model-v1") and the signature kept next to the
    model (name.sig, or model.sig in a folder). aios/lotus/aios-sign.nn makes key pairs
    (from random_bytes(32); the 32-byte seed is the secret key), signs models and checks
    them. aios-ai checks the model and the embedder against the owner's public keys in
    /etc/aios/keys (or --keys) before loading anything and refuses to start when a
    signature is missing, wrong or from an untrusted key; with no keys installed it says
    the model is unchecked (development machines and the current boot image). New
    built-ins: file_sha512(path), so gigabytes are hashed at machine speed (a Rust
    SHA-512 in compiler/src/sha512.rs, Python's hashlib in the interpreter; the Nunn
    sha2.nn would take minutes per gigabyte), and random_bytes(n) from the operating
    system. Measured (x86-64): checking the tiny model's signature 0.3 s (ML-DSA-87
    verification and hashing), signing 1.5 s; file_sha512 hashes 330 MB/s (200 MB in
    0.6 s; coreutils sha512sum: 470 MB/s), so a 1 GB model's check adds about 3 s.
    Not done yet: memory-mapping the weights read-only (the service already holds the only
    copy, and apps reach it only through its socket and folders); the window between
    checking and reading a file is closed by keeping models in a folder only the service's
    owner can write.

82. KV cache precision and per-request caches, AI engine step 2 (3 Dec 2026). A matrix
    quantized per row (quantize(t, 8 or 4, per_row: true)) may now have a row replaced:
    `Q[i] = v` quantizes that row alone with its own scale, exactly as quantizing the
    whole matrix would (interpreter and runtime; before, a quantized tensor could not be
    changed at all). llama.nn keeps each request's key and value caches as such matrices
    when llama.kv_bits(k, v) asks for 8 or 4 bits (0 = f32, the default and exact),
    writing one token's row at a time; attention multiplies by them directly, so a cache
    is never expanded back to f32. Keys and values are set separately because keys are
    the more sensitive (idea: KIVI, ik_llama.cpp; rebuilt here, no code taken).
    tests/compare_llama.py checks 8/8, 8/4 and 4/4 bits against numpy with each token's
    rows quantized the same way (scores within 1e-4, interpreted and compiled); on its
    tiny random models (head size 8, the hardest case) the scores move 2.9% (8/8), 20%
    (8/4) and 42% (4/4) of the largest score from the f32 cache's.
    Memory for a 4096-token context (exact bytes per token, kv_bytes_per_token):
    SmolLM2-135M 180 MiB f32 -> 48 (8/8), 37 (8/4), 25 (4/4); Qwen2.5-0.5B 96 -> 26, 20,
    14; Llama-3.2-1B 256 -> 68, 52, 36. aios-ai takes --kv-bits K,V and chooses 8/8 by
    itself when the weights already run in 8 or 4 bits (memory is short). Speed on real
    models was not measured in this session (no model downloads here); CI's real-model
    jobs keep the f32 cache. Security binding: every request in a batch has its own
    caches (one per prompt, never shared, not even between requests of one app), and
    run_many() wipes them when the batch is answered, so nothing of one app's context is
    left in memory for the next request. Not yet: an f32 window for the newest tokens,
    and KIVI's per-channel key grouping.

83. Sealed files, AI engine step 3 begins (3 Dec 2026). `write(path, value, key: k)` and
    `read(path, key: k)`, in the interpreter (interpreter/seal.py), the runtime
    (compiler/src/aead.rs) and both checkers and lowerings. A sealed file is "NNSEAL",
    version 1, the cipher (1 = AES-256-GCM, 2 = ChaCha20-Poly1305), a 12-byte random
    nonce, the ciphertext and the 16-byte tag; the associated data is the 20-byte header
    and the file's own name, so a sealed file renamed or swapped for another sealed with
    the same key is refused. Keys are 32 bytes (lists of 0-255, random_bytes(32)).
    Decisions: (a) the spec's rule picks the cipher: AES-256-GCM on chips with AES
    instructions, ChaCha20-Poly1305 on the others (NUNN_SEAL=aes or chacha chooses; the
    tests run both), and every build opens both. (b) The bulk ciphers live in the
    runtime, as file_sha512 does (decision 81): KV cache pages are megabytes and the
    Nunn library (aios/lotus/aes.nn) does AES-GCM at about 10 KB/s natively. They are
    written from the standards, no crate: on x86-64 with AES-NI and PCLMULQDQ the
    instructions do the rounds (eight blocks in flight) and GHASH (the carry-less
    product and reduction of Intel's GCM white paper); elsewhere the table-free S-box of
    aes.nn (x^254 on bit planes) and a masked bit-by-bit GHASH, so nothing anywhere reads
    a table at a secret position. ChaCha20-Poly1305 uses 26-bit limbs and a masked final
    reduction. Tags are compared by looking at every byte. The interpreter's versions
    (numpy over all blocks at once, GHASH by tables of H's multiples) are correct, not
    constant time, as the interpreter never is. (c) The whole file is checked before any
    of it is used: read() never gives part of a sealed file. (d) write() makes the
    file's bytes in memory, seals them, and writes them through the fresh-file-and-rename
    path, so plain bytes never touch the disk. (e) GGUF and other model files cannot be
    sealed: models are signed (decision 81), keys are for an app's own data. (f) No key
    is ever stored by the runtime; where keys live and how they rotate is the AI
    service's and the Owner Gates' business (tracker rows 37 and 44).
    Checked: FIPS 197 C.3, the GCM specification's AES-256 test cases 14-16, RFC 8439
    2.8.2 and the Poly1305 edge cases of A.3 (cargo test aead), hardware and software AES
    agree on random inputs; the interpreter's ciphers equal OpenSSL's on random inputs;
    tests/cases/sealed_files.nn and six error cases. Attack lab:
    tests/attack/fuzz_sealed.py (314 checks): OpenSSL opens our files and we open
    OpenSSL's, interpreter and native code open each other's, with both ciphers; every
    flipped bit of a small file and of a large file's header, nonce, tag and a sample
    of its body, cut files, added bytes, renamed and swapped files, a key one bit away
    and an unknown cipher number are all refused; 500 seals never repeat a nonce; no
    temporary file is left. All pass.
    Speed (x86-64, this machine, 64 MiB KV page as .safetensors): AES-256-GCM with the
    instructions 0.7 GB/s (counter mode 47 ms, GHASH 42 ms), ChaCha20-Poly1305 0.2 GB/s,
    software AES-GCM 5.5 MB/s (only for opening AES files on chips without AES
    instructions). write() of the page 0.44 s plain, 0.61 s sealed; read() 0.10 s plain,
    0.23 s sealed.

84. Prefix caches per app, paged to disk sealed: AI engine steps 3 and 4 (3 Dec 2026).
    aios/ai/prefix.nn. When an app asks again with a prompt that starts as an earlier one
    of its own did (a fixed system prompt, a tool list, a document it keeps asking
    about), the key and value rows of that start are copied into the new request's
    caches (llama.set_reuse) and only the new tokens go through the model. Each prompt's
    caches are kept after its batch (llama.keep_caches/take_kept) under its owner.
    Decisions: (a) The owner is the user the app runs as, from the kernel: new built-in
    `peer(c)` (SO_PEERCRED on the socket), so an app cannot claim to be another; the
    service names it "uid-<n>". Requests from the ask folder (any app may write there)
    neither use nor leave a cache. (b) Never across apps: a cache shared between apps
    tells, through how fast an answer comes, what another app asked (the spec's
    binding). (c) At least 8 shared tokens; at most all but the prompt's last token
    (its scores are needed); at most 4 entries per app (least recently used go first);
    an entry the new prompt extends is replaced. (d) Memory: --prefix-tokens N (default
    2048) rows of cache for all apps together; beyond it the least recently used are
    paged to --kv-pages (a folder on disk only the service may write) as .safetensors
    sealed with the app's key (decision 83), or dropped when no folder is given. (e) Keys:
    32 random bytes per app, kept only in the service's memory and replaced every 15
    minutes (new built-in `clock()`, a monotonic clock: setting the date cannot stop a
    rotation); replacing a key deletes the pages sealed with the old one, and those
    could not be opened anyway even if a disk keeps their bytes. Since keys never touch
    the disk, saved KV files last until rotation or a restart; keeping them across
    restarts needs the hardware key core (ring 1) to wrap the keys. prefix.forget(app)
    and forget_all() destroy caches, pages and keys (for the duress wipe, tracker row 45).
    (f) A Nunn program cannot catch a mistake yet, so a page is first checked against the
    SHA-512 the service took when writing it (in memory no app can reach): a page that
    was changed, swapped or removed is dropped and the service goes on; a page changed
    between that check and reading is refused by its seal, which stops the service
    rather than use it. (g) A quantized (8/4-bit) cache is paged as f32 and requantized
    row by row when copied back; in practice the answers stayed the same.
    Exactness: with f32 caches, reusing a start gives the same answer to the last bit
    as working the prompt out whole (attention is row by row over the cache as it
    stands, so copied rows are the same rows). tests/compare_prefix.py checks it, with
    batches of several apps, another app (no reuse), paging out and in, a changed page,
    rotation, forget_all and 8-bit caches, interpreted and native. Attack lab:
    tests/attack/fuzz_prefix.py runs the service with apps as different users (root
    starts them so): app B asking exactly app A's start does not reuse A's cache and gets
    the same answer; naming another app in the request changes nothing; pages on disk
    are sealed; A's pages swapped for B's are not used and the service keeps answering;
    ask-folder requests get no cache. 16 checks, 0 findings.
    Measured (native, the small random test model, a 250-token start): 0.113 s worked
    out whole, 0.016 s with the start reused (7x). On real models the saving is the
    start's whole prompt-processing time, the slow part of answering a long prompt
    (decision 60: a 64-token prompt 0.5 s on a 50M-weight model); not measured on real models in this
    session (no model downloads here).

85. The Data Gate, version 1 (3 Dec 2026): aios/lotus/gate.nn (the decisions, the
    owner's rules, the audit log) and aios/lotus/aios-gate.nn (the service, a local
    socket). An app sends "send to=<domain> ip=<address> country=<code> kinds=<a,b>
    bytes=<n> every=<once|hour|day|week|always> data=<the data>" and gets "allow",
    "deny <why>" or "ask <id>". The first time an app sends to a place, the owner is
    asked and sees app, domain, IP address, country, kinds, amount and how often; the
    owner's user (--owner, default root) answers "decide <id> once | always | never |
    kinds a,b", lists "pending" and "rules", and asks "verify".
    Decisions: (a) The app is named from the kernel (peer(), "uid-<n>"), never from the
    request, so one app cannot use another's grants; only the owner's user may decide or
    read the rules and waiting requests. (b) The gate reads the data, not only the
    declared kinds: e-mail addresses and phone numbers (contacts), coordinates
    (location), MAC addresses and IMEIs (device_ids) and card numbers passing the Luhn
    check (money) found in data that did not declare them are refused, so an app cannot
    hide personal data in an innocent request. This scanner is a stopgap until Nunn's
    compiler labels personal data with its kind (the spec's plan); it errs towards
    refusing (an IMEI also passes Luhn, so counts as money too). (c) The audit log is a
    hash chain: line n is "n, SHA-512(previous hash, text), text", from a fixed start;
    the rules are kept nowhere else but rebuilt by replaying the verified log at start,
    so changing a rule means changing the log, and a changed, reordered or removed line
    stops the gate (fail closed: nothing leaves until the owner looks). Limitation: a log
    cut off at the end still verifies (it is the log of an earlier moment); anchoring the
    newest hash in the hardware key core (ring 1, a TPM counter or signed checkpoints)
    is part of tracker row 45. (d) "once" is one request: a grant is used up, also across a
    restart (replayed from the log). Waiting requests are not kept across a restart (the
    app asks again). (e) Version 1 decides; it does not carry traffic yet: Nunn programs
    have only local sockets, and the network edge (ring 5: firewall, encrypted DNS) that
    lets nothing else out is still to come, as are the sandboxes that keep apps from
    going around the gate (tracker row 39 stays in progress).
    Tests: aios/lotus/gate_test.nn (the scanner, bad requests, once/always/never/kinds,
    another app, hidden data, the log: a changed line, a line taken out, two swapped and
    a forged rule are each found; replay gives the same rules). Attack lab:
    tests/attack/fuzz_gate.py, apps as other users (root starts them): an app cannot
    decide, read rules or waiting requests; naming another app changes nothing; five
    kinds of hidden data refused; once is not twice; junk, 20 KB lines, non-UTF-8 bytes
    and silent connections leave it answering; a changed line, a removed rule, a forged
    rule and swapped lines on disk each stop it from starting. 23 checks, 0 findings.

86. Token savers, version 1 (3 Dec 2026): aios/ai/savers.nn, the compression petal's
    deterministic part. (a) table(rows) writes rows of the same keys as the column names
    once and one "|"-separated line per row (idea: TOON); untable() gives back exactly
    the same rows, types included (a value is written plain only when it reads back as
    itself; otherwise quoted with \ " | and new lines escaped; a decimal that prints
    like a whole number is marked ~f), so it is lossless, as the spec asks, and nothing
    is hidden from the audit log. The test's four rows: 327 characters as Nunn prints
    them, 161 as a table. (b) filter_output() drops progress bars and percentages, keeps
    a line repeated in a row once with how many times, and keeps one blank line of a
    run; a line with an error, warning, failure, refusal, permission, security, panic,
    traceback or timeout word is always kept as it is (idea: rtk). (c) less_filler()
    removes filler words and phrases ("basically", "just", "very", "in order to" -> "to",
    "due to the fact that" -> "because") only as whole words in prose: fenced ```code```
    and `inline code` are left byte for byte, and names and numbers are never touched
    (idea: less-tokens). Commands not marked as code are prose to it, so callers pass
    commands as code. The learned compression (LLMLingua) stays later and optional, as
    the spec says. aios/ai/savers_test.nn checks all three; interpreter and nunnc agree.

87. Bonsai models, version 1 (4 Dec 2026; founder request of 3 Dec, tracker row 36):
    PrismML's ternary Bonsai 2 (2B, 4B, 9B; Qwen3.5 base) and Bonsai 2.5 27B (Qwen3.8)
    run from their GGUF files in aios/ai/llama.nn. What was learned and decided:
    (a) Formats, read by read("x.gguf") (interpreter and runtime): Q2_0 (type 42, 64
    values: f16 scale d, then 2-bit codes, value j in bits 2*(j%4) of byte j/4, code q
    meaning (q-1)*d; from ggml-quants.c's dequantize_row_q2_0 as described in public
    ports), PQ2_0 (type 142, the same with 128 values, 34 bytes) and PTQ1_0 (type 143,
    128 values in 28 bytes: five trits a byte in base 3 scaled into 0..255, the way
    ggml's TQ1_0 packs them, in the order of a public byte-level analysis of the 27B
    file, github.com/ELRdn/bonsai-ternary-REA). PrismML's earliest files declare type 42
    with the 128-value layout (their llama.cpp issue #167); the readers take that layout
    when the 64-value one cannot fit in the room the tensor has in the file and the
    128-value one can (real tensors are thousands of values, so the two never both fit).
    Ternary weights are turned into f32 as they are read, or with read(..., quantize: 8)
    into 8 bits per row; a ternary type in the runtime (1.6-2 bits in memory, the 27B in
    under 6 GB) is the next step. (b) The rotation: the prism.hadamard.* metadata gives
    the block size (512 for 2B/4B, 4096 for 9B, 1024 for 27B), the ±1 signs of each input
    width (sign_widths, sign_values), the rotated weights (weight_names) and the token
    embedding (inverse_weight_names). A rotated weight is stored as W (1/sqrt(n)) S H
    block by block along its rows (signs first, then Sylvester's Hadamard matrix; the
    analysis above found 87.6% agreement for this order against 33.3% for the other), so
    each input row x goes in as (1/sqrt(n)) H S x; an embedding row is turned back with
    S (1/sqrt(n)) H; a tied output matrix (the rotated embedding) takes the rotated
    input. Version 1 multiplies by the dense n x n Hadamard matrix block by block (as
    llama.cpp falls back to; a fast Walsh-Hadamard transform is later). (c) Qwen3.5
    (general.architecture "qwen35", used by every Bonsai): every full_attention_interval-th
    layer is gated attention (attn_q holds each head's query and then its output gate;
    q and k RMS-normed per head; rotary positions on the first rope.dimension_count
    values only; the output times sigmoid(gate)); the others are a gated delta net
    (causal depthwise convolution and SiLU over q, k, v; L2-normed q and k; per value head
    a key x value state that decays by exp(ssm_a * softplus(alpha + dt_bias)) and learns
    k (beta (v - k S)); out q S, RMS-normed, times SiLU(z)). Assumptions, from llama.cpp's
    converter as far as known: norm weights stored with Qwen's +1 already added (but not
    ssm_norm), ssm_a stored as -exp(A_log), value heads ordered so that head h reads key
    head h mod (key heads) (tiled), Qwen3.5's pre-tokenizer cut as Qwen2's (they differ
    only for combining marks). The states and the caches belong to one request; prefix
    reuse is off for these models (the linear layers keep a state, not rows); several
    prompts at once each give what they give alone. Vision, MTP draft heads and
    Qwen3.5's mixture-of-experts sizes are not run. (d) The planner catalogue (Python and
    Nunn) has bonsai2-2b/4b/9b and bonsai2.5-27b with their own packings (Q2_0, PQ2_0,
    PTQ1_0, no quality lost between them) and a KV width for one layer in four; on CPU
    machines the planner now picks them (memory-bandwidth bound: an 8 GB machine in max
    mode gets the 27B in PTQ1_0). The quality ranks (2B 4, 4B 6, 9B 7, 27B 9) are a
    judgement until measured. (e) Tests: tests/compare_bonsai.py writes small Qwen3.5
    files in each packing, rotated (signs as int8 or f32), tied and with a separate
    output, one ternary weight left unrotated, and one plain F32 model; numpy turns every
    matrix back to the plain basis once and runs the model without any rotation:
    scores within 5e-6 (relative), the same greedy text, interpreter, nunnc and native;
    breaking the sign step or the head order makes it fail. tests/check_real_bonsai.py
    is the known-answer test on the real Ternary-Bonsai-2-2B (Q2_0 and PTQ1_0; "Paris",
    "6", "100"); CI downloads the model (informative until its first green run, since
    the layouts above come from descriptions, not from running PrismML's code). Nothing
    from llama.cpp or PrismML is used or copied: the formats were written from their
    descriptions. Models are signed like every model (decision 81) before the AI
    service loads them.

88. Ternary weights in 2 bits, and maps with an index (4 Dec 2026; tracker row 36).
    (a) read("x.gguf", quantize: 2) keeps a GGUF file's ternary matrices (Q2_0, PQ2_0,
    PTQ1_0) in memory as they are published: 2-bit codes four to a byte (code c meaning
    c - 1, Q2_0's own layout, so Q2_0 and PQ2_0 bytes are copied as they are and PTQ1_0's
    trits are recoded) with one f32 scale a block of 64 or 128 values, a new storage
    kind (dtype "i2"; Python: int8 values with scales [rows, groups, 1]). Every other
    tensor is read as it is, so nothing changes for files without ternary matrices and
    the answers are the same to the last bit as with the f32 weights (compare_bonsai.py
    checks it; the f32 path itself is checked against numpy). A product with such a
    matrix reads the codes straight from their bytes with a four-entry table of
    code x scale per block (the same products real() makes). Quantized tensors with one
    scale a group of a row (rows holding size/group scales) work wherever per-row ones
    did; such a matrix cannot be changed in place. llama.load_gguf(path, 2), aios-ai
    --bits 2, and aios-ai uses 2 for a .gguf file by default. quantize: 2 is accepted by
    both checkers ("quantize must be 8, 4 or 2 bits"); quantize(t, 2) is not offered (a
    general 2-bit quantizer loses too much; ternary models are trained for it).
    (b) Maps in compiled code (runtime, IR machine and native) were a list of pairs
    searched entry by entry: putting a key or reading one took time proportional to the
    map's size, so building a tokenizer of 248,320 tokens (Qwen3.5) took 210 s. A map now
    keeps its entries in order as before plus, beyond 8 entries, a hash index from each
    key to its place; keys equal under == (1, 1.0 and true) share an index entry, and a
    found place is confirmed with == itself. remove() rebuilds the index. 100,000 new
    keys: 19.5 s before, 0.05 s now; the 248K tokenizer: 210 s -> 0.3 s. The interpreter
    (Python dicts) needed no change.
    (c) Measured (4 Dec 2026, this sandbox: x86-64, one thread, a synthetic Q2_0 file with
    Ternary-Bonsai-2-2B's shapes: 24 layers, hidden 2048, 248,320 tokens, 541 MB on
    disk, random ternary weights, so the speed and memory are real but not the text):
    load 5.1 s (222 s before the map index), weights in memory 594 MB with quantize: 2
    (in f32 they would be 7.5 GB, in 8 bits about 1.9 GB plus a 2 GB f32 embedding
    while reading, which did not fit this 7 GB machine), peak memory 1.2 GB, a
    24-token prompt in 15.5 s (0.64 s a token), then 1.2 s a token. Next for speed:
    a fast Walsh-Hadamard transform instead of the dense matrix, the delta net's
    per-head loop as tensor operations, more threads.

89. KIVI's f32 window for the newest tokens (4 Dec 2026; tracker row 35). With
    llama.kv_window(n) and a key or value cache in fewer bits (kv_bits), each prompt's
    newest n tokens keep their key and value rows in f32; a row moves into the 8- or
    4-bit cache (quantized exactly as it would have been when written) when it leaves
    the window. Attention is one softmax over both: the fewer-bit positions and the
    window's slots (slot t mod n), each with its own visibility mask per layer, and the
    values summed as e_old · V_old + e_new · V_new over the same denominator. Nothing
    changes when both caches are f32 (the old path runs, to the last bit). The window
    belongs to the request like the caches (wiped with them); before caches are kept
    for an app's prefix reuse the window is written into them, so a reused start reads
    entirely from the fewer-bit cache (answers may then differ slightly from working
    the prompt out whole; with no window they are still identical). aios-ai --kv-window N
    (default 32, KIVI's usual residual; only used when --kv-bits or 8/4-bit weights turn
    the fewer-bit caches on). tests/compare_llama.py checks it against numpy (a query
    reads key j in f32 when j > i - n): scores within 1e-4 interpreted, nunnc and native;
    on the tiny random models (head size 8) the largest move from the f32 cache's
    scores falls from 41.9% to 31.3% (4/4 bits, window 3) and from 19.6% to 14.4% (8/4,
    window 5), and a window longer than the prompt gives the f32 scores (0.00%). Memory:
    n x head size x 8 bytes per cache (32 tokens, head size 64: 16 KiB per layer and
    key/value head). compare_prefix.py checks reuse still works with a window. Not yet:
    KIVI's per-channel key grouping (needs a tensor kind with one scale per channel and
    group of tokens).

90. hadamard(t, n), the fast Walsh-Hadamard transform (4 Dec 2026; tracker row 36). A
    new built-in (interpreter, runtime, both checkers, both lowerings): each block of n
    values along t's last size through (1/sqrt(n)) H x, in log2(n) stages of
    (x, y) -> (x + y, x - y) in f32 then times 1/sqrt(n) (f32), so the interpreter and
    compiled code agree to the last bit; n must be a power of two dividing the last
    size. llama.nn's Bonsai rotation uses it instead of multiplying by the dense n x n
    Hadamard matrix, which is no longer built (the 9B's 4096 x 4096 matrix was 64 MB).
    Measured (this sandbox, native, one thread, 20 runs each): one 2048-wide row in
    blocks of 512 (2B): 4.9 ms -> 0.018 ms; 5120 wide in 1024s (27B): 66 ms -> 0.056 ms;
    4096 in one block (9B): 271 ms -> 0.028 ms; 24 rows of each: 120 ms -> 0.35 ms,
    1165 ms -> 0.9 ms, 4360 ms -> 0.7 ms (results within 6e-7 of the dense product). On
    the synthetic file with Ternary-Bonsai-2-2B's shapes (decision 88): 1.37 s a token ->
    0.93 s a token (one thread, same tokens out), load 4.4 s, peak 1.2 GB; a 24-token
    prompt took 13.7 s before and 15.4 s after while another test ran on the second
    core, so prompt speed is dominated by the ternary products, not the rotation
    (next: a faster 2-bit product for many rows). On the 27B the dense rotation alone
    would have cost about 17 s a token (64 layers, ~4 rotated inputs each); now about
    15 ms. compare_bonsai.py (all packings against numpy, scores within 5e-6) passes
    unchanged; tests/cases/hadamard.nn checks it against the dense matrix and that it is
    its own inverse.

91. Model files read exactly as signed (4 Dec 2026; tracker row 34). Decision 81
    checked a model's signature, then loaded its files with plain read(): a file
    swapped or changed between the two (a time-of-check to time-of-use gap) would have
    been loaded. Now: (a) `read(path, sha512: h)` (interpreter, runtime, both checkers
    and lowerings) reads the file only when its bytes have that SHA-512 (128 hexadecimal
    digits, either case), and the bytes it uses are exactly the bytes it hashed. For
    .safetensors and .gguf files the runtime streams: every byte the reader takes goes
    through SHA-512 in order, the tensors are read in the order of their bytes (one pass;
    they are given back in the file's own order, as before), the rest of the file is
    hashed at the end, and a mismatch refuses the whole read, so a 6 GB model is never
    held twice in memory. Other files (text, .json, .png, .wav) are read once into
    memory, hashed and parsed from those bytes. A mismatch is the mistake "this file is
    not the one that was checked (its SHA-512 differs)"; a file whose hash matches but
    which is broken gives its usual mistake; sha512: with key: is a mistake (a sealed
    file is checked by its key). The interpreter reads the whole file, checks the hash,
    then parses. Reading tensors in byte order also made plain reads one pass through
    the file. (b) signing.check_model() keeps the hashes of the manifest its valid
    signature covers (signing.VERIFIED, full path -> hash); aios-ai hands them to the new
    aios/ai/checked.nn, and llama.nn, bert.nn and llm.nn read every model file through
    it (config.json, tokenizer files, weights): with a verified hash, read(path,
    sha512: h); without (no keys installed, tests) as before. (c) Tests:
    tests/cases/checked_read.nn and two error cases, aios/ai/checked_test.nn (a model
    changed after the check is refused), signing_test.nn (the hashes kept are the files'),
    compare_gguf.py (every third random GGUF file read with its hash gives the same
    tensors in the same order; a broken file with its own hash gives its usual mistake,
    with another file's hash the hash mistake; interpreter, nunnc and native). Cost: one
    SHA-512 pass while loading (about 330 MB/s here, 1.6 s for the 2B's 541 MB) on top of
    the signature check's own pass. Not done: memory-mapping the weights read-only
    (Nunn turns weights into its own layouts as it loads them, so the file's pages could
    not be shared anyway; the one AI service holds the only copy, which apps reach
    through its socket); a manifest of subfolders (files in a model's subfolders, such
    as a sentence encoder's 1_Pooling/config.json, are not signed, and are read as they
    are).

92. The native agent loop, version 1 (4 Dec 2026; tracker row 41): aios/ai/agent.nn.
    Plain code runs everything deterministic and asks the model only for the next step.
    The protocol is one line per reply, made for small models: READ <file>, LIST
    <folder>, WRITE <file> <text>, SEND <request> (a Data Gate request line) or ANSWER
    <text>; two replies in a row that are not commands, or the step limit, stop the
    agent. The model is any function from a prompt to a reply (the AI service's model,
    or a script in tests). Security bindings, all in code: (a) permissions are checked
    before a tool runs: an agent has folders it may read and folders it may write in;
    a path with "..", "." or "//" is refused, and a path counts only when it is reached
    from its folder through folders() and files(), which leave symbolic links out, so a
    link cannot lead outside; (b) every tool output is untrusted data: it reaches the
    model between "<<data from ..., untrusted, personal data: ...>>" and "<<end data>>",
    and "<<" inside the data is written "< <", so a file cannot close its label and
    speak as the loop; a WRITE or SEND whose text appears in any output the agent has
    seen is refused as copied from untrusted data (a file that says "WRITE x pwned"
    cannot get a model that obeys it to act); (c) SEND needs the agent's permission and
    goes through lotus/gate.nn (the app named as the agent's app), whose audit log
    records it; when the gate asks the owner, the agent stops "waiting" and nothing is
    sent (sending itself belongs to the network edge, not built yet); (d) compaction:
    each finished step becomes one line ("READ notes.txt -> 2 lines, 59 characters
    (output dropped after use)") and its raw output is shown to the model once, then
    dropped; each line keeps the kinds of personal data the output held (the gate's
    scanner), and the agent keeps the kinds it met; (e) a fixed token budget (4
    characters a token): the oldest step lines merge into "(n earlier steps)" until the
    rest fits in three quarters of the budget, then the last output is cut, with a note
    saying how many characters. Tested with scripted models (aios/ai/agent_test.nn,
    interpreter, nunnc and native the same): read/write/answer, six permission
    refusals (another folder, "..", the parent, writing where it may only read, /etc,
    a missing file), an injected command refused and the label not forgeable, personal
    data marked after compaction, 13 steps under a 200-token budget (largest prompt
    198 tokens), SEND refused without permission, waiting for the owner, refused for an
    undeclared e-mail address. tests/attack/fuzz_agent.py plays a model taken over by
    a prompt injection: random hostile paths ("..", ".", "//", absolute, backslashes,
    links planted in the readable and writable folders that lead to a secret folder,
    the folder above and /etc, long and non-ASCII names) and commands copied from a
    file; the secret never reaches a prompt, nothing outside work/ is written, every
    copied command is refused, interpreter = native. It found that READ of a folder
    crashed the interpreter with a Python traceback: read() of a folder is now the
    mistake "read(): <path> is a folder" in the interpreter and the runtime alike
    (tests/cases/error_read_folder.nn), and READ of a folder tells the model to LIST it.
    The AI service runs "agent: <goal>" requests for the app
    the kernel names on a socket connection (never for the ask folder, where no app is
    named), with the folders the owner's policy file gives that app (aios-ai
    --agent-policy, else /etc/aios/agents: "<app> read <folder>", "<app> write
    <folder>", "<app> send"; lines not understood are reported and left out; an app not
    named gets no folders); service_test.nn checks both. Not yet: tools that run commands (each in its own
    sandbox, with savers.filter_output on what they print), running tools as tasks with
    memory and latency contracts (a file's size cannot be known before reading it yet,
    and a broken contract ends the program rather than the step), saved recipes.

93. The memory petal, version 1 (4 Dec 2026; tracker row 43): aios/ai/memory.nn.
    Each app's memory is a folder of Markdown notes, the source of truth, each note
    sealed at rest with write(path, text, key: k) (decision 83). An app's key is
    HKDF-SHA-512 of the memory master key (salt "aios-memory", info
    "aios-memory-v1|<app>"), so an app's notes open only with its own key; another
    app's are refused, never mixed in. App and note names are letters, digits and "-"
    (notes "_" too, ending ".md"), so no name leads outside the memory folder. Agents
    write structured observations, not raw logs: "- [decision|cause|warning|fact|
    preference] subject: what (source: ...; personal data: <kinds>)", the kinds found by
    the Data Gate's scanner. The keyword index is rebuilt from the notes whenever a
    memory is opened (reindex) and never written, so there is nothing else to encrypt or
    to fall out of date. recall() gives the lines sharing the most words with a
    question; section() is tree (table-of-contents) retrieval with no embeddings: from
    the top level down it follows the heading whose part of the note shares the most
    words with the question (title words twice) to a section, given back with its path
    ("Handbook > Money > Expenses"). Only the owner's share() copies a note into another
    app's memory, sealed with that app's key. The agent loop gets RECALL <question>
    (the app's own memory only) and NOTE <kind> <subject>: <what>; a note whose text the
    agent copied from something it read is kept, with "(copied from untrusted data)" in
    its source. The AI service keeps the memory under --memory (default
    /var/lib/aios/memory) with the master key from the owner's key file (--memory-key,
    default /etc/aios/memory.key, 64 hexadecimal digits), or a new key kept in memory
    only, in which case notes do not outlive the service (keys that survive restarts
    belong to ring 1, not built). Tested: aios/ai/memory_test.nn (labels, sealed files,
    recall per app, three section look-ups and one with no match, reopening with the
    same master key, another app seeing nothing, sharing, names with "..", a wrong
    master key refused) and agent_test.nn (NOTE, RECALL, a bad note, another app's
    RECALL finding nothing), interpreter = nunnc. Not yet: meaning (embedding) search
    beside the keywords, the owner's tool for sharing and forgetting, the duress wipe of
    the memory keys (row 46).

94. Owner Gates and ring key rotation, version 1 (4 Dec 2026; tracker row 45):
    aios/lotus/owner.nn, as the spec describes them. Privileged access passes five
    gates in order; each takes a one-time code from the owner's authenticator: TOTP
    (RFC 6238) with HMAC-SHA-512, 8 digits, 30-second steps, one secret per gate (a
    public, vetted algorithm; otpauth:// lines with base32 secrets, RFC 4648, set the
    authenticator up). A code is good only in its own step (the previous step's code is
    refused: "valid for 30 s") and only once per gate (the last accepted step of each
    gate is kept); the five must come within 120 s of the first. A wrong code, a code
    for another gate, a reused code or the 120 s running out is a failure: the gates
    lock for 60 s, then 300 s, then 3600 s for each failure after (until the gates
    next open), the failure is an alert line in the gates' log for the owner, and the
    ring is re-keyed (rekeys counts up). While locked nothing is checked, so guessing
    gives nothing and does not lengthen the lock. Codes are compared digit by digit
    with no early exit. Ring keys: ring_key(master, ring, now, rekeys) is HKDF-SHA-512
    of the device's master key with the ring, the period number and the re-key count;
    rings 1-5 rotate every 24 h, 6 h, 1 h, 15 min and 2 min (next_rotation()). The time
    comes from the kernel (/proc/stat's btime plus /proc/uptime), since Nunn has no
    wall-clock built-in. Tests: aios/lotus/owner_test.nn (RFC 6238's six SHA-512
    vectors, RFC 4648's seven base32 vectors, opening, the three lock lengths, nothing
    checked while locked, a replayed code, an old code, the 120 s window, every ring's
    schedule and re-key) and 30 random TOTP cases in tests/compare_crypto.py against
    Python's hmac/hashlib, all agreeing. There is no master code, recovery code or other
    way in. Not yet: where the gate secrets live (they belong in ring 1, sealed by the
    hardware key core; for now the caller keeps them), the service's privileged
    actions asking for the gates, alerts reaching the owner's phone, the timing test of
    the code comparison in the attack lab.

95. The duress PIN, version 1 (4 Dec 2026; tracker row 46): aios/lotus/duress.nn, as
    the spec describes it (after GrapheneOS). The owner's PIN and the duress PIN (which
    must differ; at least 4 characters) are kept only as Argon2id tags (RFC 9106, the
    library's own Argon2id, checked against RFC 9106's vectors) under one random salt,
    so checking a PIN is one Argon2id run compared with both tags, every byte looked
    at, and the time does not tell which PIN was typed (tests/attack/timing.py now also
    times this comparison and the Owner Gates' code comparison: |t| < 0.5, while the
    leaky control shows |t| = 85). From the fifth wrong PIN in a row no PIN is checked
    for 30 s, doubling with each further wrong one up to 1 h, the duress PIN included,
    so waiting gives nothing away. On the duress PIN the caller runs wipe(key files,
    key holders): the files are deleted and the holders (functions such as the prefix
    caches' forget_all()) forget their keys; what those keys sealed (memory notes, KV
    pages) can no longer be opened, which duress_test.nn shows. Argon2id costs are
    t = 2, m = 1 MiB by default because Nunn's Argon2id takes 1.4 s for that natively
    (it becomes faster when bit operations are machine instructions); a 4-6 digit PIN
    under such costs is only safe with the rate limit and with the tags readable by
    root alone, so the real protection for PINs is the hardware key core (a secure
    element's own attempt counter), as the spec plans. Deleting a key file on flash
    storage may leave its old blocks: also a job for the hardware key core. Not yet:
    the PIN prompt itself (it belongs to the AIOS lock screen) and secure boot.

96. A faster 2-bit product (4 Dec 2026; tracker row 36). A ternary matrix times a vector
    (every token of a Bonsai model) now runs eight rows at once with their sums
    interleaved value by value; each row's sum still adds its values in order, so the
    results are the same to the last bit (compare_bonsai.py's 2-bit check and
    compare_gguf.py pass unchanged). Before, the rows took turns a block at a time and
    each sum waited for its last addition. Measured here, one thread: a 6144 x 2048
    Q2_0 matrix times a vector 5.6 ms -> 3.35 ms (4 rows interleaved: 4.7 ms; 16: 5.6
    ms, too many registers); the 2B-shaped file 1.24 s -> 0.71 s a token (another test
    was running on the second core, so both numbers carry some noise).
    Tried later the same day and dropped (no gain measured, same bits): working out
    (code - 1) x scale instead of the table look-up, a small row-interleaved copy of
    each block's codes, and the eight rows in SSE2 vectors. Each step still gathers
    the eight rows' code bytes from eight places and unpacks them, which costs what the
    vector arithmetic saves. A real gain needs the codes stored row-interleaved when a
    file is read (eight rows' bytes side by side), which changes the 2-bit storage that
    row views share: a job of its own.

97. Fewer-bit KV rows kept around their midpoints (4 Dec 2026; tracker row 35). KIVI's
    observation is that keys have a few channels far larger than the rest, often with a
    steady sign, so one symmetric scale per token row spends most of its codes on values
    the row never takes. KIVI's answer (per-channel scales over groups of tokens, with
    zero points) needs a new kind of quantized storage in all four implementations.
    Measured first in numpy on keys with outlier channels and offsets (head 64, 512
    tokens, 4-bit, softmax output error): rows as they are 0.12-0.53, KIVI 0.04-0.19,
    each row kept around its midpoint 0.09-0.24 - most of KIVI's gain with the storage
    Nunn has. So llama.kv_mid(true), the default: a row of an 8- or 4-bit cache is kept
    as row - m, m = (largest + smallest) / 2 in f32 beside it; attention adds back
    m * sum(q) to each score and att · m to each value element. The half-range is never
    larger than the row's largest size, so the rounding step is never coarser. Each
    prompt's midpoints are one extra matrix after its key (and value) caches, so prefix
    caches and their sealed pages carry them; a kept cache is reused only under the same
    setting. Cost: 4 bytes a token per head and layer for each fewer-bit cache (8-bit
    64-wide rows 68 -> 72 bytes, 4-bit 36 -> 40). Tried and dropped: dividing each key
    channel by a scale taken from the f32 window (the query multiplied back) - it moved
    random models' scores more (47% vs 31%) and was worse with large outliers, because
    it moves the error onto the channels the query weighs most.
    Checked: compare_llama.py matches numpy in every setting (with and without window
    and midpoints; f32 caches unchanged to the bit), compare_prefix.py (8-bit reuse =
    whole answers), fuzz_prefix.py. On the random test models (head 8) the worst-case
    drift moves 2.91% -> 2.36% (8/8), 19.6% -> 17.5% (8/4), 14.4% -> 14.0% (8/4, window
    5), but 41.9% -> 46.4% (4/4): random weights have no outlier channels and 8-wide
    heads leave little room, so these numbers are noise around equal. Mean drift over
    random models with key biases (head 64): 8/8 1.45% -> 1.24%, 4/4 17.2% -> 15.5%
    (bias 2) but 22.5% -> 23.8% with no bias. The real test is real weights:
    check_real_model.py now reports both, in numpy, on SmolLM-135M in CI ("info KV
    cache" lines). If those show no gain, turn the default off (one line).

98. Token savers in the agent loop (4 Dec 2026; tracker row 42). What the model is shown
    of a READ goes through savers.nn: a .log file through filter_output() (progress
    lines and repeats out, every error/warning/security line kept as it is), a .md or
    .txt file through less_filler() (fenced and inline code, names and numbers
    untouched); every other file, code included, as it is, because filter_output()
    folds repeated lines and code must never change. The Data Gate's scanner and the
    copied-command check still see the whole text, so a saver can hide neither personal
    data nor an injected command. Agent.savers (default true) turns it off; Agent.saved
    counts what was taken out (100 of 265 characters on the test build log).
    agent_test.nn section 9. Fixed on the way: tests/attack/fuzz_agent.py had not
    copied memory.nn next to agent.nn since the memory petal (decision 93), so every
    round failed to build; it copies the agent's modules now and passes.

99. The model router, version 1 (4 Dec 2026; tracker row 44; merged into decision 104,
    which says what changed). With a folder of models,
    aios-ai loads beside the largest model that fits (models.choose) the smallest one of
    the same kind (base or instruction-tuned: a base model's line is no answer to a chat
    question) that fits in the memory left (models.first_for), signed and checked like
    the first. Every request goes to the small model; llama.SURE gives, for each prompt
    of a run, the geometric mean of the probabilities of the tokens it wrote (worked out
    from the same scores it chose by, after soft caps); an answer below the bar (aios-ai
    --sure P, default 50%) is asked again of the larger model, whose answer stands. Each
    model plans its own prompt (chat form and tokens), and only the small one uses the
    apps' prefix caches, because kept key/value rows belong to the model that made them.
    The agent loop runs on the small model. Nothing leaves the device: the spec allows a
    cloud model only through the Data Gate, which would be one more rung once the network
    edge exists. --no-router keeps one model. Cost: both models' weights in memory (the
    small one is chosen to fit beside the large) and, for an answer that goes on, the
    small model's time. Why the geometric mean: a single unsure token (a name, a number)
    should not send every answer on, while a line written mostly in doubt should; the
    bar is a setting because the right one differs per model pair (to be measured on
    real pairs, e.g. SmolLM2-135M/360M, on the founder's machines).
    tests/compare_router.py: two random models; Nunn's sureness = numpy's (within 3e-8,
    interpreter, nunnc run, native) and every routed answer is exactly the right model's
    own answer; a single request routes the same.

100. Meaning search in the memory petal (4 Dec 2026; tracker row 43). recall() still gives
    the lines sharing the most words with a question first; the places left go to lines
    close to it in meaning. Each app has its own vector store of its notes' lines (the
    built-in embedder: words and their three-letter parts, so "slowness" and "runners"
    find "the ARM64 runner is slow"), built in memory from the decrypted notes exactly
    like the keyword index (never written anywhere, never shared between apps; a shared
    note enters the other app's store only through the owner's share()). A store cannot
    drop entries, so a line found by meaning is given only while its note still holds it
    (checked against the note's current text). The bar for a meaning-only hit is cosine
    0.2: on test lines, related questions scored 0.24-0.62 and unrelated ones at most
    0.13. Common English words ("the", "when", "do"...) no longer count as keyword
    matches (memory.COMMON): "When do we ship the release?" had also brought back an
    unrelated line for its "the". Not yet: the BERT embedder (bert.nn) for real
    synonyms when one is installed. memory_test.nn checks all of it, interpreted and
    compiled.

101. Speculative decoding, version 1 (4 Dec 2026; tracker row 47), and a faster product
    for a few columns. llama.speculate(draft, k): for one prompt at a time, greedy, a
    draft model with the same vocabulary guesses k tokens one by one; the model in use
    reads its newest token and the k guesses in one pass, keeps the guesses it would
    have chosen itself, then adds its own next token. Rejected guesses are hidden again
    in both caches (each model's cache is its own and belongs to the one request; the
    two are moved, never copied, between turns) and written over later. The text, the
    ids, the last scores and llama.SURE are the same to the last bit as the model alone:
    a pass over several rows gives each row exactly what one row gives, and the caches
    are as long as a plain run's (they had been k + 1 longer at first, which changed the
    attention sums' length and so their last bits: compare_spec.py caught it). So a draft
    can only change the time, never the text, even a poor or mismatched one. Not used
    with the f32 window or for Qwen3.5 (its delta-net state cannot be taken back).
    In the service: aios-ai --speculate K makes the router's larger model write with
    the smaller guessing K ahead (one request at a time); off by default.
    The kernel: a matrix times 2 to 8 columns (a step's tokens, a draft to check) took
    one weight row at a time, so each addition waited for the one before; it now takes
    2 to 8 rows side by side (at most 16 sums in flight), each sum still in order, the
    same bits (tensor.rs few_kernel; f32 and per-row quantized matrices). 2048 x 768
    times 2 columns 1.85 -> 0.85 ms, 4 columns 2.5 -> 1.0 ms; a pass over 2 rows of a
    768-wide 6-layer model 76 -> 40 ms (as fast as 1 row), 3 rows 95 -> 47 ms. Batches
    of requests gain the same way. Wider products (prompts) go in blocks of 8 columns,
    the last few columns now in registers too (they had been summed through memory):
    best of 30 runs, 2048 x 768 times 9 columns 5.3 -> 2.3 ms, 17 columns 6.6 -> 3.4
    ms; 8, 16 and 64 columns unchanged (two rows side by side measured slower there).
    Measured (native, one core free, random 768-wide model): 64 tokens alone 2.7-2.9 s.
    Random models almost never agree, so no draft here keeps its guesses (the tiny
    model 0 of 125, the model's own 4-bit copy 3 of 119): with a near-free draft, k = 2
    costs 3.7 s (1.4x slower) because a pass over k + 1 rows still costs more than one
    (3 rows 1.15x, 5 rows 1.7x). With the model as its own draft (every guess kept, the
    draft as dear as the model) k = 4 costs 3.4 s, as these costs predict. For a real
    pair sharing a tokenizer (SmolLM2-135M drafting for SmolLM2-1.7B: the draft about a
    tenth of the cost) and 70% of guesses kept, they predict about 1.6x faster at k = 2
    and 1.3x at k = 4; that has to be measured with real models (CI or the founder's
    machines) before it becomes a default.
    tests/compare_spec.py: three drafts (the small model, the 8-bit copy, the model
    itself) x k = 1, 2, 4, 7: every text the same, interpreter, nunnc run and native;
    compare_router.py checks the service with --speculate.

102. ONNX models are read by read() (4 Dec 2026; tracker row 37, the "small ONNX loader"
    OCRia-nano-1 needs). read("x.onnx") parses protobuf's wire format directly (written
    here from the encoding rules and onnx.proto's field numbers; no outside package) in
    the interpreter (weights.py) and the runtime (weights.rs), the same maps and the
    same messages: opsets, metadata, typed inputs and outputs (sizes or named sizes),
    nodes with their attributes (float, int, string, tensor, graph and lists of them;
    the type taken from the field present when an older file leaves it out) and the
    initializers as tensors (float, double, float16, bfloat16 -> f32, int8, int16 /
    uint8 / uint16 -> i32, int32, int64, uint32 / uint64 -> i64 (uint64 wraps), bool ->
    i8), from raw_data or the typed fields, packed or not. read(path, sha512: h) works
    on it, so a model's hash can be pinned, as the spec asks for OCRia's weights. Values
    in another file (data_location EXTERNAL) and string tensors are refused with a
    message, and graphs nested more than 32 deep are refused (a hostile file nesting
    100000 If bodies would otherwise exhaust the stack); like GGUF, an .onnx file is
    signed, not sealed. tests/compare_onnx.py builds random models with Google's
    protobuf library (the ONNX messages declared from onnx.proto, packed and unpacked)
    and checks that the interpreter reads exactly what was encoded and that `nunnc run`
    prints exactly what the interpreter prints, broken files included (220 models, 0
    differ). Running the models (Conv, LSTM, ... in Nunn) is the next step of row 37;
    the licence rules for OCRia's weights stand (optional download, never in the image).

103. Running ONNX graphs, version 1 (4 Dec 2026; tracker row 37): aios/ai/onnx.nn.
    onnx.run(model, inputs) runs the nodes in the file's order (ONNX keeps them sorted)
    over the initializers and the inputs given, and gives [outputs by name, ""] or
    [{}, why]: an op it does not run, a domain other than the standard one, an input
    nothing made, or a graph output no node makes is reported, never guessed at (a
    model is data). Version 1 runs dense graphs: Constant, Identity, MatMul, Gemm
    (alpha, beta, transA, transB), Add, Sub, Mul, Div, Neg, Relu, Sigmoid, Tanh
    (2 sigmoid(2x) - 1: no overflow at either end), Exp, Sqrt, Softmax (last axis),
    Reshape (0 and -1), Flatten and Transpose of two sizes, in plain Nunn over the
    language's tensors. tests/compare_onnx_run.py: random graphs of those ops (encoded
    by Google's protobuf library) against numpy following each op's ONNX definition:
    within 4.4e-7 relative, interpreter = nunnc run, the graphs to refuse refused. Next
    for OCRia: Conv, pooling, normalization, LSTM/GRU or attention, Concat, Gather,
    Squeeze/Unsqueeze and tensors of more than two sizes, chosen by what its seven
    models actually use (founder: the licence and the download).

104. The model router, version 1 (4 Dec 2026; tracker row 44): aios/ai/router.nn and
    the AI service. Plain rules first: a request's difficulty (0-10) is scored from its
    length, code, mathematical signs, words that ask for proof or working (prove,
    derive, step by step, solve, integral, algorithm, debug...: +4 each) or reasoning
    (why, explain, compare...: +2) and several questions; from 4 it goes to the
    largest model loaded, else to the smallest. Then the model's own word: llama.CONF
    holds, for each prompt of the last run, the mean probability the model's softmax
    gave the tokens it chose (compare_llama.py checks it against numpy within 5e-8),
    and an answer below `sure` (0.5 by default) is asked again of the next larger
    model. Several models stay loaded at once (llama.keep_loaded()/select(k): the same
    values, nothing copied; compare_llama.py checks that two switched models give what
    each gives alone). aios-ai --router m1,m2 loads them (each signature-checked like
    the main model); the service sends each request to its first model and re-asks
    the unsure ones; prefix caches are not used with the router (a cache belongs to one
    model). A cloud model is never chosen on its own: router.cloud() only builds the
    Data Gate request that would send it, declaring no personal data, so the gate
    refuses a request holding any and otherwise asks the owner, who sees the exact
    data. Tested: aios/ai/router_test.nn (difficulties, choices, escalation, the gate's
    answers) and by hand with two random models (an easy request re-asked of the larger
    model when unsure; a hard one sent to it at once). Not yet: a confidence threshold
    measured on real models, the planner choosing which pair to keep loaded.

    Merged the same day with decision 99 (two sessions had each built a router on the
    same base): one router, this one, with what 99 added: aios-ai picks the smaller
    model itself from a folder of models when --router is not given (models.first_for:
    the smallest of the same kind that fits beside the chosen one, signed like it;
    --no-router), --sure P sets the bar, prefix caches stay on for the smallest model
    (they had been off with the router: kept rows belong to the model that made them),
    and --speculate K lets a larger model write with the smallest as its draft
    (decision 101). llama.CONF (the mean probability of the chosen tokens) is the one
    measure of sureness; decision 99's geometric mean (llama.SURE) was dropped for it,
    and speculative decoding gives CONF the same bits as the model alone.

105. Saved recipes (4 Dec 2026; tracker row 41, the spec's last agent technique). A
    workflow that succeeded is kept so that it is not worked out again:
    agent.recipe() gives its successful tool steps (READ, LIST, WRITE, NOTE; refused
    steps and the answer left out) as text, sign_recipe() signs it with the owner's
    device key (ML-DSA-87 over the exact text, context "aios-recipe-v1", the key's id
    beside the signature), and replay() runs it with no model at all. Bindings: a recipe
    changed after signing, an unsigned one, or one signed by a key that is not trusted
    is refused before any step runs; every step is still checked against the agent's
    own permissions, so a recipe grants nothing (an agent that may not write stops at
    the WRITE). aios/ai/recipe_test.nn shows each (run compiled by run_tests.py: ML-DSA
    is slow interpreted).

106. Bonsai's formats checked against public descriptions; grouped value heads (10 Dec
    2026; tracker row 36). The real-model test (tests/check_real_bonsai.py) still cannot
    run here: the sandbox has no network for the 0.55 GB file, and since the repository
    was renamed to nunn the session's GitHub access no longer reaches the CI results
    (the API answers for the old name only). So each assumption of decision 87 was held
    against what PrismML and llama.cpp publish: Q2_0 is upstream llama.cpp's type 42,
    64 values, f16 scale first, value j at bits 2*(j%4) of byte j/4, code q meaning q - 1
    (llama.cpp's ggml-common.h); PQ2_0 is type 142, the same with 128 values (34 bytes);
    PTQ1_0 is type 143, 24 bytes of five trits, 2 bytes of four, then the f16 scale (28
    bytes, upstream TQ1_0's packing at 128 values; a public reading of PrismML's fork at
    tag prism-b10683-d8f26ee in llama.cpp issue 29058); the file names in CI are the ones
    PrismML publishes (Ternary-Bonsai-2-2B-Q2_0.gguf and -PTQ1_0.gguf, besides -PQ2_0);
    the rotation is y = W' (H (s x)), signs first, H the Sylvester matrix with entries
    +-1/sqrt(n), a weight's signs the vector whose length is its input width, and the
    embedding row turned back as s (H z); the delta net tiles q and k over the value
    heads, scales q by 1/sqrt(key size) after the L2 norm and applies RMS norm then
    SiLU(z) (llama.cpp's qwen35.cpp). All of these match. One thing was missing:
    prism.hadamard.gdn_v_grouped (true in the 27B, where 48 value heads read 16 key
    heads): ssm_out's rotation was made with the value heads grouped (head k*rep + j
    reading key head k) while the file keeps them tiled (head k + nk*j), so the fork
    puts that input back in grouped order before the signs. llama.nn now does the same
    when the flag is set (only for a rotated ssm_out and more value heads than key
    heads, so the 2B, 16 and 16, is unchanged); compare_bonsai.py's Q2_0 model sets the
    flag (2 value heads a key head) and fails if the reordering is left out. Bonsai is
    still In progress until the real-model run is seen (founder: the CI page of the
    renamed repository, or GitHub access for the scheduled sessions under the new name).

107. Convolutions in the language, and ONNX graphs version 2 (10 Dec 2026; tracker row 37).
    OCRia-nano-1's paper (arXiv 2611.38018) says its line detector is a DBNet-style net of
    depthwise-separable convolutions and its four recognisers are convolution-only CTC
    nets, so convolution came first. Done in plain Nunn over the tensors that exist it
    would be element by element (Nunn has no slices), far too slow for a page, so three
    built-ins were added, the same in the interpreter, nunnc run and native code:
    conv(x, w, stride, pads, dilations, groups) (ONNX's Conv without the bias, over one
    image x [C, H, W] with w [M, C/groups, kh, kw], pads [top, left, bottom, right] of
    zeros; the products added in the order channel, kernel row, kernel column, each
    rounded to the type, so every way of running gives the same bits; f32 when both are
    f32), pool(x, kind, kernel, stride, pads) ("max"; "avg" over the values inside x;
    "avg_pad" counting the pads as zeros, ONNX's count_include_pad) and concat(ts, axis).
    aios/ai/onnx.nn runs, on images [N, C, H, W]: Conv (groups, strides, pads, dilations,
    auto_pad SAME_UPPER, SAME_LOWER and VALID, bias), MaxPool and AveragePool (ceil_mode,
    dilations and MaxPool's indices are refused, never guessed), GlobalAveragePool,
    GlobalMaxPool, BatchNormalization (inference; training mode refused), Concat,
    Squeeze and Unsqueeze (axes as attribute or input), Clip, LeakyRelu, HardSigmoid and
    HardSwish. tests/compare_onnx_run.py now writes random convolutional graphs too and
    checks them against numpy written straight from the ONNX definitions: within 3.6e-7,
    interpreter = nunnc run, the graphs to refuse refused; tests/cases/conv.nn checks the
    built-ins (interpreter, nunnc run and native the same). Then two more built-ins
    that move values without arithmetic: permute(t, order) (any rank, ONNX's Transpose)
    and take(t, positions, axis) (ONNX's Gather with a list; -1 from the end). With them
    onnx.nn runs Transpose of any rank, Gather (a position of no sizes, which read()
    gives as a plain number, drops that size), Slice (starts, ends, axes, steps, negative
    steps, clamped ends), Pad (constant with its value, edge, reflect; negative pads
    cut), Resize (nearest with its four rounding modes, and linear done one size at a
    time; half_pixel, pytorch_half_pixel, asymmetric, align_corners; cubic, antialias and
    tf_crop_and_resize refused) and ArgMax (first largest; keepdims). compare_onnx_run.py
    writes a third kind of random graph of these, against numpy point by point (Resize
    from its formula): 90 graphs on each of three seeds within 1.1e-6, interpreter =
    nunnc run; a wrong align_corners or reflect formula is caught. Found on the way: the
    interpreter reports an error inside an imported module at the caller's last
    top-level line (left as it is; noted here). Then quantized and transformer layers:
    QuantizeLinear and DequantizeLinear (per tensor or per axis; round half to even done
    exactly by adding and taking away 1.5 * 2^23 in f32; saturation to uint8 or int8;
    quantized values kept as whole numbers in f32, since Nunn has no unsigned bytes),
    LayerNormalization, ReduceMean/Sum/Max/Min (axes as attribute or input, keepdims),
    Shape, Cast (to f32, f64, i64), Pow, Gelu in its tanh form (exact Gelu needs erf,
    refused), MatMul over batches and Softmax over any axis. The int8/uint8 choice is
    the zero point's type, which read() lost for a zero point of no sizes (read as a
    plain number), so read("x.onnx") now also gives "types": each initializer's ONNX
    type (interpreter and runtime; compare_onnx.py checks it). A two-input op missing
    its second input is now refused instead of failing on none. compare_onnx_run.py
    writes a fourth kind of graph (QDQ on the input and int8 weights a scale a column,
    attention without projections, LayerNormalization, the reductions): 120 graphs on
    each of three seeds within 6.9e-7; treating int8 as uint8 or leaving out the
    rounding is caught. Next for OCRia: the licence and the download (founder), then
    running its seven real models and measuring time and memory on a real page; ops
    they turn out to need beyond these are added then.

108. Paging one long live context (11 Dec 2026; tracker row 41; idea: diskllm). llama.
    kv_paging(rows, folder) keeps only the newest page of `rows` rows of each key and
    value cache of a request in memory. When a page is full it is sealed to `folder`
    (write(path, v, key: k): AES-256-GCM) with a key made for that request alone from
    random bytes and held only in memory, and the file's SHA-512 is kept beside it.
    Attention reads the sealed pages back one at a time and combines them with the page
    in memory by a running softmax (the largest score so far; the sums and the weighted
    values rescaled whenever a larger one comes), so memory holds one page a cache
    whatever the length of the context. Security bindings: a page whose file was changed,
    swapped or removed (its SHA-512 differs) is refused and the run gives nothing
    (llama.page_error() says why); a page is never shared across requests or apps; when
    the run ends every page is deleted and the key forgotten, so a disk that keeps the
    bytes keeps nothing anyone can open. Used with f32 caches only, without the f32
    window, without keeping caches for prefix reuse and without speculation (they need
    every row in memory); otherwise caches stay whole. aios-ai --kv-page-rows N with
    --kv-pages folder turns it on and turns prefix caches off. tests/compare_paging.py:
    4 prompts continued greedily in pages of 3 rows give the same ids as whole caches
    and scores within 1.1e-6 of numpy's (interpreter, nunnc run, native); several prompts
    at once each the same; a page changed during a run is refused; no page is left after
    a run; leaving out the rescaling is caught. Measured on the 2-layer test model
    (natively, 300 tokens, the cost being the pages read back and their SHA-512): 0.36 ms
    a token with whole caches, 0.88 ms with pages of 64 rows, 1.93 ms with pages of 16;
    the cache memory falls from all the context's rows to one page (for Llama-3.2-1B at
    4096 tokens in f32, 256 MiB to 8 MiB with pages of 128 rows). Not yet: keeping the
    most recently read pages in memory (fewer reads), paging the fewer-bit caches, and
    measuring on a real model.

109. App petals, version 1 (11 Dec 2026; tracker row 43): aios/lotus/aios-petal. The
    sandboxes that keep apps from going around the Data Gate. Following the write-less-
    code ladder, it is the kernel's own isolation (rung 4) driven by a short shell
    program, not new built-ins: `aios-petal NAME UID HOME [--mem MiB] [--procs N]
    [--files N] [--cpu S] [--socket PATH]... -- PROGRAM ARGS`, started by root. The app
    runs as UID (1000 or more; root and system users refused) in new mount, network,
    process, IPC and host-name namespaces, in a root of its own: /usr, /bin, /lib...
    bound read-only, a minimal /etc written for it (passwd, group, hosts, the loader's
    cache: no keys, policies or passwords), /dev with null, zero, random and urandom
    only, its own /proc, a private /tmp, no /sys, and HOME (a folder that must belong to
    UID and not be a symbolic link) as /home, the only place it can keep anything. Its
    network namespace has not even loopback up, so it reaches nothing (TCP, UDP or the
    host's abstract Unix sockets); the only ways out are the sockets named with
    --socket (under /run, real sockets, bound in at the same path), where the kernel
    still names it by UID, so the AI service and the Data Gate know which app asks.
    Then chroot, and util-linux's setpriv drops to UID with no groups, an empty
    capability bounding set and no_new_privs (a setuid program cannot raise it), and a
    clean environment; prlimit sets the address space (default 1024 MiB), processes for
    the uid (64), open files (256), CPU seconds (none) and no core files. The program is
    process 1 of its namespace, so everything it started ends when it ends. It fails
    closed: a bad argument, a missing tool or a failed step stops it (status 125) before
    the program runs. util-linux is needed because busybox's setpriv cannot change the
    uid, so tools/make_image.sh copies unshare, setpriv and prlimit (with their
    libraries) into the image's /usr/lib/aios, and the image's /init now runs an app in
    a petal that asks the AI service through its socket (CI greps "petal answer" and
    "petal secrets: hidden"; untested here, as this sandbox has no qemu or busybox; the
    same steps run against the real aios-ai natively here answer "At 0 degrees
    Celsius."). Attack lab: tests/attack/fuzz_petal.py (root): a hostile probe inside
    tries to write /usr, /etc, /, /bin, /dev and /run; read the owner's key, another
    app's folder, /etc/shadow and the repository; kill or open the memory of a host
    process; reach TCP on loopback, UDP out and an abstract socket; setuid(0), chroot,
    mount, make a user namespace; take 1.5 GiB; fork 200 times; leave a daemon behind.
    Each is refused, while its own folder, its own /tmp, the socket it was given (named
    by its uid) and a natively built Nunn program work, and --cpu stops a busy loop; 16
    kinds of bad arguments and a caller that is not root are refused. 55 checks, 0
    findings; leaving out the network namespace, the bounding set or no_new_privs is
    caught. Not yet: seccomp and Landlock filters (setpriv 2.39 cannot set them),
    memory limits by cgroup rather than address space, the AI service starting apps'
    agent command tools in petals (tracker row 44), and the gate carrying traffic (the
    network edge).

110. The lock screen, version 1 (11 Dec 2026; tracker row 49): aios/lotus/aios-pin.nn and
    aios/lotus/aios-lock. Decision 95 checked PINs but nothing asked for one. aios-pin
    (Nunn, built natively) does the checks: `aios-pin set STATE [t m]` and `aios-pin
    check STATE KEYS`, with the PINs only on standard input (a program's arguments can
    be read by other users), read through read("/dev/stdin") (no new built-in). STATE
    is a small text file of the salt, the Argon2id tags, the costs, the count of wrong
    PINs and the time to wait until; it is rewritten before each answer, so a restart
    does not reset the waiting, and one that is not exactly what aios-pin writes (cut,
    padded, another version, a short or non-hex tag, costs out of range, numbers that
    are not whole) is "locked: ..." and unlocks nothing (fail closed). A duress PIN
    deletes the key files listed in KEYS and is answered "wrong", word for word as a
    wrong PIN; duress.check() now also counts it as a wrong PIN, so the waits after it
    give nothing away (duress_test.nn checks it). Changing the PINs needs the current
    owner PIN, which counts as a try. Paths must be absolute (a relative path in
    compiled Nunn starts from the source file's folder). The time is the kernel's (boot
    time plus uptime, owner.unix_now()). aios-lock is the console prompt around it
    (sh): the PIN read without echo, Ctrl-C ignored, "Unlocked." only on the owner PIN;
    `aios-lock --set` sets or changes the PINs; its files are made with umask 077.
    Attack lab: tests/attack/fuzz_lock.py, 34 checks, 0 findings (duress = wrong and
    wipes; a folder in the key list kept; five wrong PINs make every PIN wait, the duress
    PIN wiping nothing while waiting; 12 kinds of damaged state; changing needs the
    current PIN; short and equal PINs refused; empty, 100 KB and non-UTF-8 input; the
    wrapper). Limits: someone with the disk can rewrite STATE to reset the wrong count
    or the wait (the file holds no secret, the tags are Argon2id, but the count needs
    anchoring in the hardware key core, ring 1, like the gate log), and setting the
    clock forward shortens a wait. Not yet: secure boot, the hardware key core
    (founder: devices), a graphical lock screen.

111. The founder's USB test image (11 Dec 2026; tracker AIOS row 8 and Roadmap row 38;
    docs/test-image.md). tools/make_usb_image.sh builds the AIOS image
    (tools/make_image.sh) and wraps it with grub-mkrescue into one hybrid disk image,
    aios-usb.img: an El Torito image that is also a disk with an MBR and an EFI system
    partition, so the same file, written byte for byte to a stick (Rufus in DD mode, or
    dd), boots with a BIOS and with UEFI (Ponytail: GRUB already does both; no boot
    loader of our own). It runs entirely from memory and never mounts the laptop's disk.
    make_image.sh now also puts nunnc and the examples in the image (Nunn on the console:
    `nunnc run`), and with AIOS_MODELS=folder copies real models in and signs them with
    an image key made once in the build folder (the secret half never enters the image;
    the public half goes to /etc/aios/keys, so the AI service checks every model and the
    tiny one is signed too). /init starts the service on the models folder (it picks the
    largest model that fits, the planner's rule) and prints what to try. CI (job
    usb-image) downloads SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, builds the
    image, boots it as a USB stick (qemu-xhci + usb-storage) in a 4 GB machine with
    SeaBIOS and with OVMF, checks the self-test lines (the model chosen, signatures
    checked, an answer), and uploads a non-test image for the founder (30 days). Two
    models, not Bonsai 2 2B: they are the ones already checked against numpy on real
    weights in CI; Bonsai joins when its known-answer test passes. Not yet: the first
    green CI run (this session cannot read GitHub's results since the rename), the
    models read from the stick instead of the initramfs (they now take ~1.3 GB of the
    4 GB), Wi-Fi, a keyboard layout other than US.

112. The founder's phone test (11 Dec 2026; tracker AIOS row 9 and Roadmap row 39;
    docs/phone-test.md). tools/termux-install.sh, run in Termux (Android, ARM64, no root)
    with one line (curl ... | sh), installs Termux's git, rust and clang, fetches and
    builds nunnc, builds the AIOS programs (planner, AI service, aios-ask, aios-sign) as
    native ARM64 code with it (each falls back to a `nunnc run` wrapper if native linking
    fails on bionic: shortcut, same answers, slower), downloads small models by the
    phone's memory (SmolLM2-135M-Instruct; Qwen2.5-0.5B-Instruct too from 3 GB) of which
    the service runs the largest that fits when it starts (models.nn, the planner's
    rule), signs them with a key made on the phone (the service checks them), and
    installs nunn, aios-plan, aios-ai-start/-stop and aios-ask in Termux's bin. Everything
    lives under ~/nunn and ~/.aios. Checked here on x86-64 Linux with NUNN_TEST_HOST=1
    (no pkg) and a random model standing in for a real one: nunnc built, the four
    programs built natively, the model signed and checked, the service started and
    answered through aios-ask. CI (job termux, informative) runs it inside the
    termux-docker image (Termux's bionic userland) on an ARM64 runner with
    SmolLM2-135M-Instruct. Found on the way: aios-sign takes a relative path from its
    source folder, so `cd keys && aios-sign keygen name` wrote the keys next to the
    source; both scripts now pass whole paths. Not yet: a real phone (founder), petals
    and the Data Gate on Android (need Linux features an ordinary app does not get).

113. Long prompts through the layers in chunks (11 Dec 2026; with tracker row 41). A
    prompt's rows all went through each layer at once, so the working matrices of a
    long prompt, not its caches, set the peak memory. llama.prefill_chunk(n) (256 by
    default): a prompt longer than that goes through in chunks, each through every layer
    before the next (the last row of each prompt, whose scores are wanted, goes last as
    before). The same numbers to the last bit: each row's products do not depend on the
    rows beside it, and attention goes row by row over the cache as it stands after that
    row's token. Natively, a random 8-layer model (512 wide; f32 caches, 16 KiB a token),
    a 2048-token prompt: 424 MiB peak and 73 s all at once, 152 MiB and 39 s in chunks
    of 256 (smaller matrices are also faster here). tests/compare_prefill.py: a 161-token
    prompt and a short one, chunks of 32, 7 and 1 rows against all at once, with whole
    caches, 8/4-bit caches with the f32 window, and paged (kv_paging): the same ids and
    scores to the last bit; interpreter, nunnc run and native print the same.

    (This session had also built live-context paging, the Bonsai grouped-heads fix and
    app petals, then found that a parallel session had pushed all three first
    (decisions 106, 108 and 109): its versions were kept and this session's dropped, all
    but this chunking. What this session's paging had and 108's has not yet, for later:
    fewer-bit caches and the f32 window in pages, and the key replaced every 15 minutes
    during a long run.)

114. Qwen3 models, and with them MiniMind-3 (11 Dec 2026; tracker row 40, step (a) for
    the dense model). MiniMind-3 (jingyaogong/minimind-3, 63.9M weights, Apache 2.0) is
    published in the Hugging Face layout as a Qwen3ForCausalLM (8 layers, 768 wide, 8
    heads of 96, 4 key/value heads, 6400 tokens, tied embeddings; its model card), so the
    least code that runs it is Qwen3 support in llama.nn, which Qwen3-0.6B also needs:
    each head's query and key go through an RMSNorm (self_attn.q_norm / k_norm) before
    the rotation, and head_dim is read apart from hidden_size / heads (already so). Seven
    lines in forward_rows, used when the weights are there. tests/compare_qwen3.py: a
    random Qwen3-shaped model (48 wide, 4 heads of 16: head_dim set apart, q/k
    norms, tied): scores within 6.3e-7 of numpy, greedy text the same, 8-bit matrices
    within 4.8e-2 with the same first token; interpreter, nunnc run, native the same;
    with the norms left out it fails. compare_llama.py's reference applies the norms
    when a model has them, so check_real_model.py checks real Qwen3 models: CI
    downloads Qwen3-0.6B and MiniMind-3 and runs it (informative until its first green
    run; this session cannot download models or read CI). Like every model they are
    signed before the service loads them, and models.nn picks them by size. Not yet:
    MiniMind-3-MoE (needs mixture-of-experts layers, with tracker row 50), the router's
    Agent-CISPO first step, and training in Nunn (row 40 (b)).

115. Commands in petals: execute() and the agent's RUN tool (11 Dec 2026; tracker row 44).
    Decision 92 left "tools that run commands, each in its own sandbox" for later; the
    petals of decision 109 are that sandbox, but Nunn could not start a program. One
    built-in was added, the same in the interpreter, nunnc run and native code:
    execute(argv[, input]) -> [status, output] (docs/grammar.md, rule 10): a list of
    words, never a shell line, the program an absolute path; standard output then
    standard error, each cut at 1 MiB; a signal is 128 + its number
    (tests/cases/execute.nn: interpreter = nunnc run = native). It has no time limit of
    its own: limits are the petal's. The agent's new tool `RUN <name> [words]` runs one
    of the commands the owner's policy allows that app by name ("<app> run <name>
    <program> [words...]" in /etc/aios/agents; a program that is not an absolute path
    is left out), with the model's words added at the end, through `aios-petal agent
    <uid> <first write folder> --cpu 10 --mem 512 --procs 16 -- <program> <words...>`:
    as the app's own uid, its first write folder as /home, no network, and nothing it
    starts outliving it. Refused: a name the owner did not allow, an app with no write
    folder (the petal needs one), an app the kernel did not name (the ask folder), and
    a RUN copied from data the agent read (the prompt-injection check that WRITE and
    SEND have). What it prints reaches the model through savers.filter_output and
    labelled as untrusted data, like a file read. agent.use_petal(path, cpu, mem,
    procs) sets the petal (agent_test.nn uses /bin/echo to see the exact command the
    petal would get); a petal that cannot be made (status 125, as when the service is
    not root) is "refused: the petal could not be made: ...". fuzz_petal.py runs a
    native Nunn program whose execute() goes through the real petal: its uid, no
    secrets. Not yet: tools as tasks with memory and latency contracts.

116. Mixture-of-experts layers, and with them MiniMind-3-MoE (11 Dec 2026; tracker row 40,
    step (a), and row 50). MiniMind-3-MoE (jingyaogong/minimind-3-moe, Apache 2.0; its
    model card: 198M weights of which 64M work on each token, tagged qwen3_moe, 4 experts,
    top-1 routing, no shared expert, 8 layers, 768 wide) is a Qwen3-MoE, so llama.nn got
    Qwen3-MoE's sparse MLP, which larger Qwen3-MoE models (Qwen3-30B-A3B) also need: a
    layer with mlp.gate.weight scores each token for every expert (the router), the
    softmax of those scores gives the experts' weights, the token goes through the
    num_experts_per_tok experts weighted most (weights scaled to add up to 1 when
    norm_topk_prob), and the result is their SwiGLU MLPs' results times their weights,
    added in the experts' order (transformers' Qwen3MoeSparseMoeBlock). Each expert runs
    once over the rows routed to it; a row's result depends on that row alone, so a
    prompt sent in chunks gives the same bits. Layers without a router stay dense
    (mlp_only_layers). Llama records carry moe = [experts a token, norm_topk_prob] from
    config.json. tests/compare_moe.py: a MiniMind-3-MoE-shaped model (4 experts, top-1)
    and a Qwen3-MoE one (6 experts, top-2, renormalised, dense first layer) against
    compare_llama.forward's numpy moe(): scores within 1.2e-6, greedy text the same,
    8-bit matrices within 1e-4 of numpy with the same per-row quantization (later the
    same day; first held loosely to the f32 scores, which failed when 8 bits tipped a
    token to another expert), a 3-row chunked prompt the same to the last bit; interpreter, nunnc run and
    native print the same; leaving out the renormalisation or the routing makes it fail.
    compare_qwen3.py now also checks the chunked prompt. CI's real-model job downloads
    MiniMind-3-MoE beside MiniMind-3 and Qwen3-0.6B (informative; this session cannot
    download models or read CI). Not yet: experts kept in GGUF files (ffn_*_exps, 3-D
    tensors) and transformers 5's fused expert tensors (mlp.experts.gate_up_proj): per-row
    8-bit scales of a 3-D tensor would be per expert, so they wait for a published model
    that needs them; expert offload (experts read from disk when routed, row 50); the
    router's Agent-CISPO first step; training in Nunn (row 40 (b)).

117. The paging key replaced every 15 minutes during a long run (11 Dec 2026; tracker row
    41, one of decision 113's extras). The spec rotates per-app keys every 15 minutes;
    the paging of one live context (decision 108) made one key per request and kept it
    to the end. Now, before a page is sealed, a key older than llama.kv_page_rotate(s)
    seconds (900 by default) is replaced: each sealed page is checked against its
    SHA-512, opened with the old key and sealed with a new random key, its hash renewed,
    and the old key forgotten; a page whose hash does not match is never sealed again
    (that would launder a changed page): it stays as it is and attention refuses it.
    tests/compare_paging.py: with the key replaced before every page, the same ids as
    whole caches; a page changed before the key is replaced is still refused; pages
    deleted after the run (interpreter, nunnc run, native). The cost: each replacement
    reads and writes every page once (a 4096-token Llama-3.2-1B run in 128-row pages:
    256 MiB, about 0.4 s at the measured 0.7 GB/s, once each 15 minutes). Still not
    done of 113's list: fewer-bit caches and the f32 window in pages.

118. Expert offload for mixture-of-experts models (11 Dec 2026; tracker row 50). A MoE
    model's experts are most of its weights (MiniMind-3-MoE: about 134M of 198M) but a
    token uses one of four, so on a small device they need not all be in memory.
    llama.split_experts(src, dst) copies a Qwen3-MoE model with each expert in a file of
    its own (expert-L-E.safetensors: its gate, up and down matrices) and the rest in
    model.safetensors, flat in the model's folder so the model's signature covers every
    expert file (signing.manifest lists the folder's files). It reads the whole model
    once, so it is done where the model is installed. A run of the split model reads an
    expert when a token is first routed to it, through checked.nn (the bytes used are the
    bytes signed: an expert file changed after the signature check is refused, and the
    run stops rather than use it), and keeps the llama.expert_cache(n) most recently
    used in memory (0: every expert read); aios-ai --experts N. The answers are the same
    to the last bit (the same matrices, read later). Chosen over memory-mapping the
    experts (Nunn converts weights while reading, so mapped file pages could not be
    used as they are) and over a new partial-read built-in (three implementations to
    keep the same): the least code, all in Nunn. tests/compare_moe.py: both test models
    split and run with 1 expert kept: the same bits as whole, every expert file read;
    a signed expert file changed after the check is refused (interpreter and nunnc run).
    Measured (native, random 4-layer 384-wide model, 8 experts of 1024, top-1, 32-token
    prompt + 32 tokens; files in the page cache): whole 167 MiB peak, 0.42 s; split with
    every expert kept 150 MiB, 0.42 s (30 of 32 experts read); 4 kept 33 MiB, 0.59 s (127
    reads); 1 kept 25 MiB, 0.64 s (151 reads). The cache is shared by all layers, so 4
    kept barely beats 1 here (each pass meets 4 layers' experts in turn): n should be a
    multiple of the layers to keep experts between tokens. Found on the way: models.size()
    counted a MoE model's dense MLP only (intermediate_size), so the service could choose
    one that does not fit; it now counts the router and every expert (moe_intermediate_size,
    mlp_only_layers, decoder_sparse_step; models_test.nn, checked by hand). Not yet: the planner choosing
    n by free memory, a real model's numbers (reads from a real disk cost more), GGUF
    MoE files.

119. Tool calls in the form Qwen3 and MiniMind-3 were trained on (11 Dec 2026; tracker rows
    44 and 40). The agent loop's one-line protocol (decision 92) suits any small model;
    Qwen3 and MiniMind-3 (whose Agent-CISPO variant was trained with reinforcement
    learning for multi-turn tool use; its model card) were instead trained to call tools
    as <tool_call>{"name": ..., "arguments": {...}}</tool_call>, with the tools listed
    between <tools> and </tools> in the system prompt. agent.nn now takes that form too:
    an Agent with calls set is shown the tools that way (read, list, write, send,
    recall, note), and a reply without a call is its answer; whatever the setting, the
    first <tool_call> of a reply is turned into the one-line command, so it meets exactly
    the same checks (permissions walked in code, the copied-text check against prompt
    injection, the Data Gate). A model's reply is untrusted, and from_json() stops the
    program on text that is not JSON, so agent.json_ok() first checks the call is strict
    JSON (nesting at most 16 deep, no control characters in strings, no surrogate
    escapes, JSON's number grammar); anything else (bad JSON, an unknown tool, a missing
    argument) is a line that is no command. The RUN tool of decision 115 is a call too
    ("run" with "command" and "words"). agent_test.nn section 10; attack lab
    tests/attack/fuzz_toolcall.py: 406 mutated tool calls, the program never stops
    (interpreter and nunnc run agree) and json_ok() never accepts what Python's json
    refuses; with the end-of-text check removed it stops the program. Not yet: the
    service choosing this form for a model whose tokenizer has <tool_call> (needs the
    chat template around the prompt and a turn that does not stop at the added token;
    to be tried on real Qwen3-0.6B / MiniMind-3 output, which this session cannot run),
    and MiniMind's agent weights, published only as PyTorch .pth files (Nunn does not
    read pickles, which can run code).

120. Agents ask chat models for tool calls in their own form (11 Dec 2026; tracker rows 44
    and 40). With aios-ai --tool-calls, an agent run on a chat model whose tokenizer has
    <tool_call> (llama.tool_calls(): Qwen2.5 and Qwen3 instruct models, MiniMind-3; the
    founder's test devices carry Qwen2.5-0.5B-Instruct) gets decision 119's <tools>
    prompt inside the model's chat template and up to 160 tokens of turn, so it can
    answer <tool_call>{...}</tool_call>; a turn no longer ends at <tool_call> or
    </tool_call> (llama.turn_stops(): every other added token still ends it), which
    before cut a call off before its JSON. Off by default: whether small models call the
    tools well is to be seen on real output (the founder's test, or a session that can
    run real models); the one-line commands stay the default. compare_qwen3.py and
    compare_moe.py check tool_calls() and the stop set on a tokenizer with the two
    tokens; compare_qwen3.check now holds 8-bit scores to numpy with the same per-row
    quantization within 1e-4 (they were held loosely to the f32 scores).

121. Training in Nunn, on the device (17 Dec 2026; tracker row 40, MiniMind (b)). The first
    step of MiniMind's recipe rebuilt in Nunn: aios/ai/train.nn trains the tiny model
    llm.nn runs (and train_tiny.py first made in numpy), with its gradients written out by
    hand, layer by layer (reverse mode: RMSNorm, causal multi-head attention, ReLU MLP,
    embeddings, softmax cross-entropy), and Adam. No autodiff engine yet: hand-written
    backward passes are what train_tiny.py already checks against finite differences, and
    they are easy to compare to the last bit. tests/compare_train.py: train.init() after
    seed(n) gives exactly numpy's default_rng(n) weights; logits, loss and every gradient
    of a random batch = train_tiny.py's within 2e-15 (relative); five Adam steps move the
    weights as numpy's loop within 2e-13; interpreter, nunnc run and native write the
    same bits; a changed gradient is caught. aios/ai/aios-train.nn is the owner's tool:
    `aios-train notes.txt out.safetensors [--from model.safetensors] [--steps N]` reads
    lines "fact|question|answer" (or plain lines), makes the same two blocks per note
    train_tiny.py does, and trains a new model or the given one further (its own
    vocabulary; an unknown character becomes a space). Nothing leaves the machine, and
    the service loads the result only once the owner has signed it (aios-sign), as every
    model. llm.load() now takes "heads" as a tensor of one too (write() saves tensors
    only). Windows are picked by a fixed stride through the blocks (shortcut, marked),
    not at random. Measured (native, 2 shared cores, while other checks ran): the
    built-in model's shape (64 wide, 2 layers, 176 characters) about 0.08 s a sequence,
    1.9 s a step of 24; the built-in model taught one new owner note beside its 40
    (400 steps of 8, rate 0.001): 245 s, after which it answers "What is the owner's
    cat called?" with "It is called Tilu." and still "It is called nunnc." (before: noise).
    Found on the way and fixed in the runtime, the same bits as before: f64 products were
    worked out one result at a time down b's columns on one thread (now a row at a time,
    each sum still in order, rows split among threads), and + - * / on plain f64 or f32
    tensors went value by value through generic numbers (now read straight from storage;
    quantized and mixed types take the old way). Also in train.nn, each checked against
    numpy in compare_train.py (within 3e-15): answer-only training (SFT; grads_w and
    batch_grads_w weigh each position's loss, pair() makes a prompt + answer sequence
    weighted 1 on the answer), LoRA (lora_init/merge/grads: W + A·B×scale, only A and B
    learn; B starts at zero), and DPO (dpo_grads: one preference pair against the frozen
    starting weights, -log σ(β(Δ log π - Δ log ref))). aios-train --answers trains on the
    notes' answers only, --lora R (with --from) trains rank-R adapters on every layer's
    wq and wv and writes the model with them added in: the built-in model with the
    owner's note, --answers --lora 4, 200 steps of 8, rate 0.01: 83 s, answers "It is
    called Tilu." and "It is called nunnc." (free text after "Nunn is" frays, as expected
    of answer-only training). aios-train --prefer prefs.txt (lines "prompt|preferred|
    rejected", \n for a line break) trains by DPO with, each step, the preferred
    answer's own loss (as RPO: DPO alone on one pair lifted nothing and frayed every
    answer) and --batch windows of the notes (so the rest is kept): the built-in model
    told to prefer "A language." to its "A programming language for mathematics,
    science and AI." answers "A language." after 60 steps (28 s) and still "It is called
    nunnc."; its free text after "Nunn is" frays, as that sentence is the one it was told
    to avoid. The tokenizer step of the recipe: train.train_bpe(text, n) learns byte-level
    BPE merges (GPT-2's bytes and pieces, llama.pieces) and tokenizer_json() writes them
    as tokenizer.json, which llama.tokenizer() reads (aios-train --bpe N text.txt
    tokenizer.json; 500 merges of the notes in 0.7 s with nunnc run); compare_train.py:
    the 300 merges compare_llama.train_bpe() learns from the notes, exactly, and the
    encodings of every test prompt. (Llama-family models: decisions 122, 127, 128.)

122. LoRA fine-tuning of Llama-family models on the device (17 Dec 2026; tracker row 40,
    MiniMind (b)). aios/ai/tune.nn has its own forward pass over a whole sequence (every
    position's scores, as training needs) and its backward pass, written out by hand, for
    the dense models llama.nn runs from a Hugging Face folder: Llama, SmolLM, TinyLlama,
    Qwen2 (q/k/v biases), Qwen3 and MiniMind-3 (each head's q and k normed); grouped-query
    attention, rotary positions (rope_scaling's frequencies too), SwiGLU, tied or untied
    output. The published weights never change: only LoRA adapters learn (W + (A·B ×
    scale)ᵀ on any of q/k/v/o/gate/up/down_proj; B starts at zero), with train.nn's Adam,
    answer-only weights and pairs. A projection is worked out as (W · Xᵀ)ᵀ so a weight
    matrix is never transposed or copied, and everything stays in the weights' own number
    type (f32 for published models). tests/compare_tune.py, on random Llama (grouped-query,
    untied), Qwen2 (biases, tied) and Qwen3 (q/k norms) models in f64 with random
    adapters on five projections: every position's scores = compare_llama.forward()
    (transformers' way) within 1.1e-15, the loss within 5e-16, the adapters' gradients =
    numpy central differences within 3.4e-8 (the differences' own error), merged weights
    within 2e-16; interpreter, nunnc run and native the same bits; a changed gradient is
    caught. End to end: aios-tune --answers teaches a random BF16 chat model (ChatML) one
    note in 60 steps (0.8 s), and llama.nn loading the folder it wrote then answers
    "Tilu." (before: noise). aios/ai/aios-tune.nn is the owner's tool: `aios-tune
    model-folder notes.txt out-folder [--answers] [--steps N] [--rank R] [--targets ...]`;
    --answers asks as the AI service does (the chat form with the note as background, the
    turn ended with the form's end token, or rag.nn's line); it writes the model with the
    adapters added in (with config and tokenizer, so the service loads it like any model
    once the owner signs it) and the adapters alone. llama.chat_prompt_of(chat, system,
    user) gives the chat form of a tokenizer without loading its model. Measured on a
    random model of SmolLM2-135M's shape (30 layers, 576 wide, 49 152 tokens; native, 2
    shared cores): a 40-token answer pair takes 13 s a step, peak memory 1.85 GiB with
    the f32 weights (0.54 GiB) and the merged copy written at the end (decision 127: 8-bit
    frozen weights). CI's real-model job
    teaches the real SmolLM2-135M-Instruct one note and asks the AI service (informative
    until its first green run). Not yet: memory-saving (activations recomputed, 8-bit
    base weights), Gemma, mixture-of-experts layers and Qwen3.5 (Bonsai), the service
    loading adapters apart from the model.

123. Every cache setting pages (17 Dec 2026; tracker row 41). Paging one long live context
    (decision 108) worked with f32 caches only; now llama.kv_paging() also pages caches
    kept in 8 or 4 bits (kv_bits), kept around their midpoints (kv_mid) and with the f32
    window (kv_window). The page in memory is a fewer-bit matrix like the whole caches
    (cache_matrix(p, ...)); a full page is sealed as the f32 values its rows stand for,
    because write() keeps no quantized tensors and a quantized product gives exactly the
    numbers of its dequantized values (shortcut, marked: a sealed page takes f32's room on
    disk; memory is what paging saves). The midpoints (4 bytes a row) stay in memory,
    indexed by position. Rows leaving the f32 window go into the page (store_row), and the
    window's rows join the running softmax over the pages. paging_on() now only refuses
    while caches are kept for prefix reuse (and speculation, as before); aios-ai's
    --kv-page-rows works with any --kv-bits and --kv-window. tests/compare_paging.py:
    five settings (8/8 bits with midpoints, 8/4 with a 3-row window, 4/4 without
    midpoints, 4/4 with a 2-row window, f32 keys and 8-bit values with a 4-row window):
    paged runs give the same ids as whole caches with the same setting, scores within
    5.7e-7, every page deleted, interpreter = nunnc run (= native with --native); with
    the values' midpoints left out of the sealed pages three settings fail. Memory
    (worked out, Llama-3.2-1B, 4096 tokens, pages of 128 rows): whole 8/8 caches 68 MiB,
    paged 8/8 6.2 MiB (2.1 MiB of pages + 4 MiB of midpoints), paged f32 8 MiB. Still
    not: keys surviving restarts (ring 1), measurements on a real model.

124. The memory petal finds lines by meaning with the embedding model (17 Dec 2026;
    tracker row 46). With an embedding model in use (bert.use(); the AI service's
    --embedder or the quickest one installed), memory.nn stores each app's lines with
    that model's vectors and searches with the question's, instead of the built-in
    embedder's word parts, so synonyms that share no letters can be found; each app's
    store is still its own and rebuilt from its sealed notes, and a line is given only
    while its note holds it. The bar for such a line is memory.NEAR_MODEL = 0.4 (the
    built-in embedder keeps 0.2): taken from all-MiniLM-L6-v2's usual range (unrelated
    sentences mostly below 0.3, paraphrases above 0.5) because this session cannot run
    the real model; check_real_embedder.py (CI's real-model job) now says whether 0.4
    separates its related and unrelated memory pairs, and the bar is to be moved to what
    it prints if not. tests/compare_bert.py: with a random BERT model in use, a question
    sharing no word with five lines recalls the three numpy's cosines rank first (above
    the bar), interpreter = nunnc run (= native with --native); memory_test.nn (built-in
    embedder) unchanged.

125. The planner keeps as many experts as fit (17 Dec 2026; tracker row 50). An expert-
    offloaded mixture-of-experts model (llama.split_experts, decision 118) was chosen by
    its whole size, so on a machine where only part of it fits it was never chosen, and
    --experts N had to be given by hand. Now models.size() of a split model (its expert
    files are there) also gives each expert's bytes (as published and in 8 bits), the
    MoE layers, experts a layer and top_k; models.choose() takes such a model when it
    does not fit whole (nor whole in 8 bits) but does with only some experts in memory, in
    8 bits, keeping experts_fitting(): as many as fit beside everything else, a whole
    number for each MoE layer (decision 118 measured that fewer for some layers only
    makes them read again sooner), at least top_k a layer. aios-ai uses that number for
    --experts when it is not given and says so. models_test.nn: a made-up MiniMind-3-MoE-
    shaped model (7 MoE layers, 4 experts, 4.97 MiB an expert in 8 bits): 1 GB takes it
    whole, 0.2 GB keeps 21 experts, 0.15 GB 14, 0.12 GB 7 (one a layer), 0.1 GB nothing
    (worked out by hand from the formulas). Not yet: GGUF MoE files.

126. Mixture-of-experts models from GGUF files (17 Dec 2026; tracker row 50). llama.cpp
    keeps each MoE layer's experts stacked in one tensor of three sizes ([experts, rows,
    columns]: blk.N.ffn_{gate,up,down}_exps.weight) beside the router ffn_gate_inp.
    llama.load_gguf() now gives each expert's matrix its Hugging Face name (a view of the
    stacked tensor, nothing copied; in 8 or 4 bits each slice is quantized again row by
    row, shortcut, marked), names the router mlp.gate.weight, and for arch "qwen3moe"
    sets top-k from expert_used_count and renormalises the chosen experts' weights as
    llama.cpp does (expert_weights_norm when the file says otherwise). Heads are
    attention.key_length wide when the file says so (Qwen3's 128 need not be dim /
    heads). tests/compare_moe.py: a random Qwen3-MoE model (6 experts, top 2, every layer
    MoE) written as llama.cpp's converter writes it: each prompt's scores = numpy's
    forward on the Hugging Face weights within 1.7e-6, the 8-bit model's greedy token the
    same, interpreter = nunnc run (= native with --native). Not yet: offloading a GGUF
    model's experts (split_experts reads Hugging Face folders), MoE GGUF files of other
    architectures.

127. LoRA on 8-bit frozen weights (17 Dec 2026; tracker row 40). tune.load_bits(folder, 8)
    (aios-tune --bits 8 or 4) keeps the published matrices in 8 (4) bits per row while the
    adapters learn in f32 (QLoRA's idea; its own NF4 format is not used): the backward
    pass multiplies f32 gradients by a quantized matrix on the right, which went value by
    value through the generic product; the runtime now does it a row of the matrix at a
    time (dequantized once for every row on the left, each sum still in order: the same
    bits as before and as the interpreter). The model written at the end is the published
    weights, read again in full, with the adapters added in. compare_tune.py: scores and
    adapter gradients on 8-bit weights = numpy's on the same quantized weights (within
    1e-15 and finite-difference error 5e-9); end to end with --bits 8 the tuned model
    answers "Tilu." too. Measured on the random SmolLM2-135M-shaped model (40-token pair,
    native, 2 shared cores): f32 weights 14 s a step, 1040 MiB peak while training;
    8-bit 5.7 s a step, 499 MiB; writing the merged model then peaks at 1.8 GiB (the
    published weights read again in f32). Not yet: writing the merged model a tensor at a
    time, or the service adding the adapters itself, so the end needs no full copy.

128. The service adds the owner's adapters itself (17 Dec 2026; tracker row 40).
    llama.add_adapter(path) adds aios-tune's lora.safetensors (now with its "lora.scale")
    to the model in use as it loads: W + (A · B × scale)ᵀ, the very numbers tune.merged()
    writes; a matrix kept in 8 or 4 bits is dequantized, added to and quantized again.
    aios-ai --adapter file does it for the service's model (one model: not with the
    router, which keeps other copies); with trusted keys installed the adapter file must be
    signed with aios-sign like a model, and is read only as signed. So an owner keeps the
    published model and a small signed adapter instead of a second full model, and the
    merged copy (decision 127's 1.8 GiB peak) is not needed: aios-tune --adapter-only
    writes only the adapters (the random SmolLM2-135M-shaped model, --bits 8: 499 MiB
    peak from start to end). compare_tune.py: the
    published model with the adapter gives exactly the merged model's scores and answers
    "Tilu."; on its 8-bit weights too.

129. LoRA on mixture-of-experts models (17 Dec 2026; tracker row 40: MiniMind-3-MoE).
    tune.nn's forward and backward pass now take Qwen3-MoE layers (MiniMind-3-MoE,
    Qwen3-30B-A3B): the router's softmax, each token's top-k experts (the lower number
    first on a tie), their weights (renormalised when norm_topk_prob), each expert's
    SwiGLU result times its weight added in the experts' order, as llama.nn and
    transformers compute it. The gradient flows back through every chosen expert and
    through the router (the chosen weights depend on the input through the softmax and
    the renormalisation); experts themselves get no adapters (attention and dense layers
    do; tune.adapters() skips the projections a MoE layer lacks). compare_tune.py: a random
    Qwen3-MoE model (dense first layer, then 4 experts, top 2, renormalised): scores =
    numpy's within 6e-16, adapter gradients = finite differences within 1e-9 (2e-9 on
    8-bit weights); with the router's part of the gradient left out it fails (0.97).

130. A control group for each petal (17 Dec 2026; tracker row 43). An app petal's limits
    were rlimits only: RLIMIT_AS counts address space, not memory used (a petal's files in
    its /tmp, which is memory, were not counted), and RLIMIT_NPROC counts the uid's
    processes anywhere. aios-petal now also makes a control group of its own when the
    kernel has them (cgroup v2 at /sys/fs/cgroup, or v1's memory and pids hierarchies):
    --mem as the memory it may really use (no swap), --procs as its processes, every
    process of the petal in it; once the group is being made any failure stops the petal
    before the app runs (fails closed). The script still becomes unshare (so a signal
    reaches the petal at once), so an ended petal's group, empty, is removed by the next
    aios-petal (rmdir removes only empty groups). The AIOS image mounts cgroup2 at boot.
    tests/attack/fuzz_petal.py (as root): the probe is in its own group, and the next
    petal removes it; every earlier check still passes
    (here: cgroup v1). Not yet: seccomp and Landlock (util-linux 2.39's setpriv has
    neither; they need a small helper of our own or a newer setpriv), the network edge.

131. TCP sockets to the owner's own network (17 Dec 2026; tracker row 51). listen() and
    connect() also take "tcp:HOST:PORT" (the interpreter and the runtime alike; no new
    built-in, so neither checker changes): HOST must be an IPv4 address on this machine
    (127.x) or a private network (10.x, 172.16-31.x, 192.168.x), PORT 1-65535; anything
    else (public addresses, names, which would need DNS, IPv6, octal/hex/short spellings,
    leading signs or spaces, ports out of range) is refused with one message before any
    connection is tried. peer() gives -1 on TCP (no uid across machines: pool.nn
    authenticates by key). tests/cases/tcp_sockets.nn and error_tcp_public.nn;
    tests/attack/fuzz_tcp.py: 34 bad addresses refused, 2 allowed ones only fail to
    connect, the same message interpreted and compiled.

132. Device pooling v1 (17 Dec 2026; tracker row 51; idea: prima.cpp). A model's layers
    split between the owner's devices: aios/ai/pool.nn. split_layers() writes the part a
    device needs (a worker: some layers; the head: the other layers with the embeddings
    and output), so neither holds the whole model. llama.nn's forward pass now goes
    through the layers in ranges (forward_layers(rows, X, from, to)); a range in
    llama.REMOTE is sent to another device (the hidden rows to the last bit, as each
    value's 64 bits) and comes back after its layers; start() and end_run() tell the
    worker too, and a device keeps caches only for the layers it runs (one row for the
    others). Speculation and prefix reuse are off while pooled. The channel: each
    connection starts with the Lotus's hybrid KEM (ML-KEM-1024 + X25519, a new key pair
    each time, so a recorded session cannot be opened later even with the pool key), its
    secret and the owner's pool key (32 bytes copied to each device) through HKDF-SHA-512
    give a key for each direction, both sides prove they have it ("hello"), and every
    message is sealed with ChaCha20-Poly1305 with a counter as nonce: a message changed,
    replayed, reordered or from a device without the pool key ends the connection.
    aios-pool key | split | serve, and aios-ai --pool tcp:HOST:PORT,FROM,TO --pool-key
    file. tests/compare_pool.py (two processes on 127.0.0.1; nunnc run and native: ML-KEM
    is slow interpreted): a 4-layer model, layers 2-3 on the worker: every id and every
    score's bits the same as the whole model; a head with another key is refused; a proxy
    that flips one bit of a message makes the worker refuse it and stop; no plaintext on
    the wire; a chain of three devices (layer 1 on one worker, 2-3 on another; aios-ai
    takes --pool once for each) gives the same bits too. Not yet: measured speed between two real
    devices (the founder's), the channel's ChaCha20 in Nunn (about 4 ms a KB natively: a
    576-wide row costs ~20 ms a hop), GPU (hot/cold neurons).

133. PyTorch checkpoints read without running them (17 Dec 2026; tracker row 40: MiniMind's
    agent weights are published only as .pth). A pickle can call any Python function, so
    Nunn never unpickles: read("model.pth") (or .pt), in the interpreter and the runtime
    alike, reads torch.save's zip layout (stored entries; zip64 and big-endian files
    refused) and runs data.pkl on a small pickle machine of its own that knows only the
    opcodes torch.save writes (protocol 2, and protocol 4's framing) and only these names:
    collections.OrderedDict, torch._utils._rebuild_tensor_v2 and _rebuild_parameter, and
    torch's ten storage types; any other name (os.system, builtins.eval, ...) refuses the
    whole file before anything is made. Tensors must be stored in order (contiguous) and
    fit their storage; the top-level map's tensors and numbers come back by name, in the
    file's order (a state_dict's _metadata and any other value left out). BF16 loads as
    f32, F16 as f16, like .safetensors. read(path, sha512: h) works on them too.
    tests/compare_pth.py (no torch needed: stand-in torch classes make pickle write
    torch's own opcodes): every storage type, views sharing a storage, a parameter, a
    scalar, numbers, BUILD of _metadata, read exactly, interpreter = nunnc run; pickles
    naming os.system (protocols 2 and 4), builtins.eval or subprocess refused with nothing
    run; compressed, non-contiguous, too-small and missing storages refused; 300 mutated
    files give the same answer or message in both, no crash (the fuzzing found that the
    two decoded broken UTF-8 names differently; both now replace as Python does). CI's
    real-model job reads MiniMind2's published full_sft_512.pth (jingyaogong/MiniMind2-
    Pytorch; tests/check_real_pth.py, informative until its first green run). Not yet:
    zip64 (checkpoints over 4 GB), running MiniMind2's own layout (its names differ from
    the Hugging Face ones llama.nn reads).

134. Device pooling made robust (18 Dec 2026; tracker row 51). An independent review of
    decision 132 found: the head carried on without the worker's layers after any channel
    error (wrong answers instead of none), and any message over ~512 KiB broke (receive()
    gives lines in 1 MiB pieces), so real-size prompts would have failed silently; anyone
    on the network could stall the worker (no deadlines), and junk connections counted as
    served; a peer with the key could hang or crash the other side (negative counts,
    rows not in threes, sizes taken from the message); nothing tied a connection to its
    layer range or model. Now: messages travel in sealed pieces of at most 64 KiB (each
    piece its own nonce, a flag for "more follow"), up to 256 MiB; the key exchange must
    finish in 30 s and a forward step's answer come within 10 minutes, and only heads
    that get through the key exchange count; both sealed hellos name the layer range and
    the model's shape ("hello layers 2-4 of 4, 48 wide, 4/2 heads of 12"), so a head
    asking for other layers is refused; the worker checks every message against the run
    it serves (counts that fit the bytes, rows in threes, positions within each prompt,
    rows exactly the model's width, a start of at most 64 prompts of at most 32768
    tokens, nothing after the end) and ends the connection on anything else; the head
    checks the rows that come back. Once a device fails, llama.remote_error() is set and
    every run gives nothing (the service answers "(not answered: the pooled device ...
    failed ...)") until the pool is joined again. The pool key must be exactly 64
    hexadecimal digits. Refused connections and ended sessions are logged. compare_pool.py
    adds: a head without the key, a head asking for other layers and a silent connection
    (dropped after 30 s) are refused without stopping the owner's head; a tampered
    message makes the head withhold its answers; seven kinds of malformed message from a
    head with the key each end their connection while the worker stays up; a 780-token
    prompt 512 wide (3 MiB of rows in one message) gives the same bits as the whole model.
    The review's points on the TCP check (octal and non-ASCII digits) and aios-petal are
    fixed in 41ec2b5. Not yet: a busy attacker on the home network can still make the
    worker spend ~0.6 s of key generation per connection (one at a time).

135. The .pth reader hardened (18 Dec 2026; tracker row 40). The same review found that a
    small crafted .pth could still cost far more than its size, though it could run
    nothing: nesting a few million deep overflowed the runtime's stack when freed; one
    storage named in a thousand tensors (or one tensor under a thousand names) made a
    thousand copies; a string fetched from the memo again and again was copied each
    time; a tensor of 40000 sizes took quadratic time; the runtime searched maps and the
    zip directory linearly (100000 keys: minutes); offsets could wrap on 32-bit builds;
    and a name with control characters could write lines of its own into an error.
    Now, the same in the interpreter and the runtime, with the same messages: at most 4
    million opcodes; a tensor has at most 64 sizes and 2^34 values, each size checked
    before they are multiplied; the tensor values made (each rebuilt tensor, and each
    extra name of the same tensor) come to at most 4 times the bytes the storages hold,
    plus 16 MiB ("... makes far more tensor values than it stores"); offsets in 64-bit
    arithmetic; strings shared, not copied; maps and the zip directory indexed; deep
    values freed without recursion; names shown with control characters as \xNN. A
    tensor under two names is two tensors (changing one leaves the other). compare_pth.py
    adds each attack (3 million deep, 4.1 million opcodes, 1000 tensors of one 4 MB
    storage, a 1 MB string fetched 5000 times, 40000 and 65 sizes, 2^40 x 0 values,
    100000 keys, a forged error line): the same message in both, each within 2 GiB and
    a few seconds.

136. MiniMind's published checkpoints run as models (18 Dec 2026; tracker row 40). A
    model folder may hold model.pth in place of model.safetensors (llama.weights()), so
    MiniMind's .pth weights run in llama.nn, aios-ai and aios-tune with the folder's
    config.json and tokenizer.json. Two naming schemes: the Hugging Face names that
    MiniMind's current code and MiniMind-3 use, read as they are; and the names of its
    model.py from before the 2025 rewrite (tok_embeddings, layers.N.attention.wq/wk/wv/wo,
    attention_norm, ffn_norm, feed_forward.w1/w2/w3, norm, output), mapped to them. That
    older model rotates each head's query and key on pairs (2i, 2i+1) (complex numbers in
    torch); rather than a second rotation in llama.nn, the query and key rows are put in
    the order of halves as Hugging Face's own Llama conversion does (the same scores:
    q·k is unchanged when both take the same order), so everything downstream (paging,
    pooling, adapters) sees an ordinary model. f16 checkpoints (MiniMind's scripts save
    with .half()) become f32 to compute; --bits 8/4 quantizes each matrix per row as a
    .safetensors file would be (shortcut: after reading it whole; fine at MiniMind's
    26-104M weights); a checkpoint without lm_head has it tied to the embeddings.
    tests/compare_minimind.py: a random model in each layout, written as torch.save
    writes it (one tensor under two names; two tensors of one storage), against numpy
    (the older layout against that model.py's own forward pass, complex rotation and
    all), interpreter = nunnc run = native; the older checkpoint gives exactly the
    scores of its Hugging Face-layout .safetensors copy at full width and in 8 and 4
    bits; with the permutation taken out, 7 checks fail. check_real_model.py reads
    model.pth too, and CI runs MiniMind2's full_sft_512.pth with MiniMind's tokenizer
    against numpy (informative; config.json for MiniMind2-Small in docs/on-device.md).
    Not yet: MiniMind's mixture-of-experts checkpoints (shared experts), the real model's
    output confirmed (CI).

137. More than eight values in a call on ARM64 and RISC-V (23 Dec 2026; CI). The
    first time a session could read CI (the scheduled task now reaches GitHub's Actions
    logs), the test job (an ARM64 runner) and image-arm64 had failed since 17 Dec at the
    same place: train.fit_with (10 whole-number or val parameters), tune.fit (9) and
    tune.attention_back (12) could not be built for ARM64 ("a call with more than 8
    values"). Rather than bundle those parameters into maps to dodge the limit, the
    limit went: as x86-64 already passes its 7th value on on the stack, ARM64 and
    RISC-V now pass the 9th on there (8-byte slots in order, sp kept 16-byte aligned, the
    callee reading them above its saved frame pointer, x29 or s0); the caller lowers sp
    only after x0-x7 / a0-a7 are loaded and reads its own slots shifted by that much (one
    bias in mem()/addr(), only x9/x17 or t0/t4 touched). Our own calling convention
    between Nunn functions (as before), so no C ABI question. The self-hosted code
    generators (selfhost/arm64.nn, riscv64.nn) do the same, line for line
    (compare_selfhost_asm.py). Decimal values stay at 8 registers; a call of more than
    250 values is refused. tests/cases/many_args.nn has a 13-value call (4 on the stack,
    a decimal between) and a 9-value recursion. Every AIOS program now builds for all
    five targets. Checked here by assembling with llvm-mc and reading the code (this
    sandbox cannot run ARM64 or RISC-V); CI's ARM64 runner runs it.

138. F16 safetensors compute in f32 (23 Dec 2026; tracker row 40). CI's real-model job
    showed MiniMind-3 (published in F16) 0.5% off numpy at full width while its 8-bit
    form matched within 3e-6: llama.read_weights kept F16 tensors as f16, so products and
    norms were rounded to f16. They now become f32 as they load (as .pth weights already
    did, decision 136); memory for F16 models doubles at full width (shortcut: fine for
    the small F16 models in use; load_bits(8) is the low-memory way). compare_qwen3.py now
    writes its model in F16 as MiniMind-3 is published (4 differ before, 0 after). Also
    read from CI: MiniMind-3's English continuations repeat words (" is is is") in Nunn
    and numpy alike: the model's own behaviour (it is trained mostly on Chinese), not a
    loading fault.

139. GGUF Q4_1, Q5_0 and Q5_1 (23 Dec 2026; CI). bartowski's SmolLM2-135M Q4_K_M file
    holds Q5_0 tensors (llama.cpp falls back to it where a row of 576 values is not a
    whole number of 256-value K-blocks), which Nunn refused. The three legacy 32-value
    block formats now load as ggml dequantizes them (Q5_0: d * (q - 16) with the fifth
    bit from a 32-bit word; Q4_1 and Q5_1: d * q + m), in the interpreter and the runtime
    alike; compare_gguf.py makes random blocks of each and holds them against a decoder
    written value by value. Also: the CI step that measures aios-tune used /usr/bin/time,
    which hid aios-tune's own messages in a file; it now measures with Python's
    getrusage and shows them.

140. The petal's own kernel guards: Landlock and seccomp (23 Dec 2026; tracker row 43).
    util-linux 2.39's setpriv has neither, so the last step into a petal is a small
    program of our own, aios-confine (compiler/src/bin/aios-confine.rs: Rust's standard
    library and the C library it already links, no crates; built by cargo beside nunnc,
    carried in /usr/lib/aios, which the petal's root has). It sets no_new_privs, then
    Landlock: every file-system right the kernel's ABI knows is handled; "/" may be read
    and run, only /home and /tmp written (no device nodes made), /dev/null and /dev/zero
    written; ABI 4 on: no TCP bind or connect; ABI 6 on: no signal to a process outside
    the petal's domain, no abstract Unix socket outside it. Then a seccomp filter for
    this machine's own calls (another architecture's, and x32, kill the process): EPERM
    for ptrace, process_vm_*, kcmp, kexec and module loading, bpf, perf_event_open,
    userfaultfd, io_uring, key rings, mount and the new mount calls, pivot_root, chroot,
    unshare, setns, clone with a namespace flag, open_by_handle_at, personality, swap,
    reboot, clock and host-name setting, acct, quotactl, syslog, iopl/ioperm,
    fanotify_init, vhangup; ENOSYS for clone3 (its flags are behind a pointer, so the C
    library falls back to clone); EAFNOSUPPORT for socket() of any family but Unix. Then it
    becomes the app (exec), which keeps both, with all it starts. A deny-list, not an
    allow-list: an allow-list for every program an owner may run (Python, shells, native
    Nunn programs) would break them in ways no test here would see; the namespaces, the
    read-only root and the dropped uid and capabilities stay the main walls, these are
    the kernel-attack surface taken away behind them. x86-64, ARM64 and RISC-V 64 (the
    generic call table); any other architecture stops the petal (fails closed). A kernel
    without Landlock (ENOSYS or EOPNOTSUPP) is said on standard error and the petal goes
    on: its mounts already make the file system read-only (shortcut: owners on such old
    kernels keep the seccomp filter only). aios-petal refuses an aios-confine outside
    /usr. tests/attack/fuzz_petal.py's probe now also tries /proc/self/comm, IPv6 and
    netlink sockets, clone with CLONE_NEWUSER and ten refused calls by number (x86-64 or
    the generic table), and checks Seccomp: 2 in /proc/self/status: with aios-confine
    taken out of the petal 13 checks fail; with it, 0 findings (here as root on x86-64;
    CI runs it on its ARM64 runner).

141. The memory petal's meaning bar for all-MiniLM-L6-v2 is 0.15 (23 Dec 2026; tracker
    row 46). Decision 124 took 0.4 until CI could measure it. The real-model job's
    check_real_embedder.py measured memory-style pairs that share no word: related
    0.21-0.58, unrelated -0.01-0.08, and said 0.4 does not separate them (it dropped
    related pairs). memory.NEAR_MODEL is now 0.15, between the two ranges (a little
    nearer the unrelated top, 0.07 from it, 0.06 from the related bottom); the check and
    compare_bert.py read the bar from memory.nn instead of carrying their own copy.

142. GGUF Q2_K and Q3_K (23 Dec 2026). With Q4_1/Q5_0/Q5_1 (decision 139) these were the
    common llama.cpp block formats Nunn still refused: Q3_K_M and Q2_K files (the
    smallest an owner of a 4 GB machine is likely to download) are mostly these. They
    load as ggml's dequantize_row_q2_K / q3_K give them (Q2_K: 16 sub-blocks of 16 with a
    4-bit scale and a 4-bit minimum, d * s * q - dmin * m; Q3_K: 2 low bits, a third
    from hmask, set meaning no 4 taken away, and 16 six-bit scales less 32 packed in 12
    bytes as ggml packs them), every product in f32, interpreter and runtime alike.
    compare_gguf.py decodes them independently, walking a block the way ggml-quants.c
    does (pointers and shifts, not the index arithmetic of the readers); two mutations
    (the Q3 offset, the Q2 minimum's bits) are caught. error_gguf_type.nn now names an
    IQ format (IQ2_XXS), still refused. CI loads SmolLM2-135M-Instruct's Q4_K_M, Q3_K_M,
    Q2_K and IQ4_XS files against its safetensors (check_real_gguf.py, informative). The
    first run showed that Q3_K_M files also hold IQ4_NL tensors (where a row of 576
    values is not a whole number of 256-value blocks), so IQ4_NL (32 values: an f16 d and
    4-bit numbers of 16 fixed levels, kvalues_iq4nl) and IQ4_XS (256 values: d, eight
    6-bit sub-block scales less 32, the same levels) load too, (d * scale) * level in f32;
    compare_gguf.py decodes them value by value (two mutations caught).

143. 8-bit keys scaled by channel from the weights (23 Dec 2026; tracker row 35). The
    real-model job's KV drift (decision 97's report) showed Qwen models far worse than
    others with 8/8-bit caches: Qwen3-0.6B 12.5%, Qwen2.5-0.5B 27% of the largest score
    (SmolLM, TinyLlama, Llama 3.2, MiniMind 0.6-1.4%): a few key channels are far larger
    than the rest (Qwen2.5's key biases, Qwen3's k_norm), and one scale per row rounds
    the others away. Four remedies were measured in numpy on the seven real models (CI,
    check_real_model.py): keys centred by channel over the prompt, centred and scaled,
    scaled only (by rotation pair; scales from the prompt, a calibration text, spread
    token ids, or the weights alone), and keys in f32. Centred and scaled from the prompt
    did best (Qwen3 1.1%, Qwen2.5 0.8%), but needs each request's keys before its first
    row is rounded, a mean that the rotation would move, and a correction for Gemma 2's
    soft cap; scaled from the weights alone came next at 8 bits (Qwen3 3.3%, Qwen2.5
    2.5%, MiniMind-3-MoE 7.0% -> 1.5%, the others within 0.3 points of before) and needs
    nothing per request. So llama.nn does that, with 8-bit keys only (at 4 bits it
    helped Qwen3, 87% -> 44%, and hurt Qwen2.5 and Llama 3.2, 41% -> 46%, 13% -> 16%): s
    per channel is the k_norm weight's size (Qwen3, MiniMind-3) or the k_proj row times
    the norm before it plus the bias (a channel's size for a unit-sized input), the larger
    of each rotation pair (halves, interleaved pairs or only the rotated dims), rounded to
    the nearest power of two; kv_put divides each key by s, kv_attend multiplies the query
    by s, so q · k is unchanged and, s being a power of two, exactly so at full width. The
    scales are one more matrix after the caches (all 1 when not scaled), so a kept
    prefix cache is reused only with the same scales. kv_key_scales(false) turns it off.
    compare_qwen3.py's model now has one rotation pair of key channels 24 times the rest
    and checks 8/8 and 4/4-bit caches against numpy with the same scales (with the
    scaling taken out, 4 differ). CI then measured llama.nn's own (power-of-two) scales:
    Qwen3-0.6B 12.5% -> 4.0%, Qwen2.5-0.5B 27% -> 2.7%, the others within 0.15 points of
    before (MiniMind-3-MoE stays at 7.1%: its rows around their midpoints are what hurt
    it, 1.75% without). Centring each channel by the prompt's mean on top would give
    Qwen3 2.8%, Qwen2.5 2.3%, MiniMind-3-MoE 1.4%: the next step, if those matter.

144. What CI measured on real models (23 Dec 2026; tracker rows 36, 40, 50). Bonsai:
    check_real_bonsai.py passed on Ternary-Bonsai-2-2B in Q2_0 and PTQ1_0 (3 known
    answers right each; peak 1.2 GiB, 1.4-1.8 tokens/s on the runner), so row 36 is done.
    Speculative decoding (check_real_spec.py): SmolLM2-135M drafting for SmolLM2-360M kept
    78% of 2-token and 68% of 4-token guesses, the same ids, but ran at 0.82x and 0.79x
    the larger model alone (10.1 tokens/s). With SmolLM2-1.7B (the draft a twelfth of its
    size) it kept 59% and 49% and still ran at 0.85x and 0.87x (2.95 tokens/s alone): on
    the runner's CPU the pass that checks k + 1 tokens costs nearly k + 1 single passes,
    so guessing does not pay yet. Speculation stays off by default (decision 101); making
    a pass over several rows cheaper than that many single ones is what would change it. Expert offload (check_real_moe.py, MiniMind-3-MoE, 32
    experts): peak memory 1.52 GiB whole -> 138 MiB keeping 2 or 1 experts (11 times
    less), 2.4-2.5 times slower, the same ids. LoRA on the device (aios-tune, SmolLM2-135M,
    8-bit frozen weights, 30 steps): 66 s, 381 MiB peak, and the service then answers the
    owner's note ("It is called Tilu."). MiniMind-3 and the GGUF Q4_K_M file now match
    (decisions 138, 139). SmolLM2-135M-Instruct's GGUF files all load and agree with its
    safetensors on the best next token: Q4_K_M 6 of 6 prompts, Q3_K_M (with IQ4_NL) 6 of
    6, Q2_K 5 of 6, IQ4_XS 6 of 6 (decisions 139, 142).

145. Bonsai on the founder's USB stick: GGUF models in a folder of models (23 Dec 2026;
    tracker rows 36, 38). The founder asked for Bonsai 2 2B or smaller on the 4 GB
    laptop's stick; Bonsai passed its known-answer test (decision 144), so the usb-image
    job now puts Ternary-Bonsai-2-2B (Apache 2.0) in its smallest packing, PTQ1_0 (0.43
    GB), beside SmolLM2-135M-Instruct. A folder of models could hold only Hugging Face
    folders; now a folder may hold model.gguf and aios-model.json, which
    tools/gguf_size.py writes at install time from the file's header alone (plain
    Python: the weights counted from the tensors' sizes; the bytes the service holds: ternary matrices in 2 bits, the rest f32, the
    caches for 512 tokens, a tenth on top), so the planner sizes it without reading 0.4
    GB of weights at every start. models.size() reads it; aios-ai keeps a chosen GGUF
    folder's ternary matrices in 2 bits (as for a .gguf file); service.model_file() loads
    folder/model.gguf; aios-sign signs the folder as any other, and checked reads see
    the signed hashes. Found on the way: a model with padding rows past its tokens (Qwen
    pads 151669 tokens to 151936 rows) could choose one, and decode() then stopped the
    service; continuation() now skips ids with no token. compare_bonsai.py builds a
    synthetic Bonsai folder, signs it and has the natively built service choose it, check
    it, keep it in 2 bits and answer. Shortcut: a model whose initrd would pass GRUB's
    ~900 MB limit (SmolLM2 0.27 GB + Bonsai 0.43 GB + the rest stays under) is not
    checked for here; CI's boot log says which model was chosen.

146. Thinking models asked with thinking off (23 Dec 2026; tracker rows 36, 38). The
    first USB boot with Bonsai chose it and checked its signature, but the model's answer
    was empty: Qwen3-family chat models (Qwen3, Bonsai's Qwen3.5) write <think> first,
    an added token, and the service ends a turn at any added token but the tool-call ones
    (decision 120), so the turn ended at once. A ChatML tokenizer that has <think> is now
    the chat form "chatml_think", which asks as Qwen3's own template does with thinking
    off: the assistant's turn opens with an empty thought, "<think>\n\n</think>\n\n",
    and the answer follows; <think> and </think> no longer end a turn (a model that
    thinks anyway goes on to its answer). aios-tune trains with the same prompt form, so
    adapters learn what the service asks. compare_qwen3.py's tokenizer has the two tokens
    and checks both. CI asks Bonsai through the service from a folder of models, as the
    image holds it (bonsai-service.log), and the image's self-test prints the service's
    last lines when an answer is empty.

147. Narrow products through wider kernels (23 Dec 2026; tracker row 50). Timing W · X
    for a 2560 x 960 matrix and X of m columns (one thread) showed the column counts the
    kernels serve badly: f32 three columns 1.31 ms against four 1.12, five 1.83 against
    eight 1.50; 8-bit rows one column 1.83 ms against two 1.31. Speculation's check of
    k + 1 rows hits exactly these (decision 144: k = 2 is three columns), and every
    8-bit model's decoding is one column. Such products now go through the wider kernel
    with zero columns beside X's and keep only X's: each result is its own sum of
    products in order, so the bits are the same (compare_llama/qwen3/spec.py native =
    interpreter). After: f32 three columns 1.00 ms, five 1.58; 8-bit one column 1.14 ms;
    an 8-bit SmolLM2-360M-shaped model decodes 13% faster here.

148. SIMD for decoding's products, the same bits (23 Dec 2026; tracker rows 35, 50).
    Timing a SmolLM2-360M-shaped model token by token (instrumented llama.nn) put 94% of
    a token's time in the weight products, one column each, run as scalar loops so each
    sum stays 0 + w0·x0 + w1·x1 + ... in order (the interpreter's _matmul, so every
    machine gives the same answer). The lanes of a SIMD register can each hold a
    different row's sum: four rows' next four values are loaded and transposed in
    registers (SSE2's unpack/movelh/movehl; NEON's zip), then each lane adds its row's
    products one value at a time, multiply and add rounded apart as the scalar loop
    does: exactly its bits (a cargo test against the scalar loops over lengths that are
    not whole numbers of 4 or of the 512-value blocks; a swapped shuffle fails it;
    compare_llama/qwen3/spec/paging/tensors.py native = interpreter). For 8-bit rows (one
    scale a row) the values are made f32 (exact) 512 at a time and the sums go on block
    after block. x86-64 (SSE2, every one) and ARM64 (NEON, every one); 32-bit x86, 32-bit
    ARM and RISC-V keep the scalar loops. One 8-bit 2560 x 960 product: 1.83 ms -> 0.75
    ms; an 8-bit 360M-shaped model decodes 0.20 -> 0.11 s a token here (f32 weights are
    held back by memory: 0.13 -> 0.115). Bonsai's 2-bit rows were tried the same way
    (codes to (c - 1) x scale in lanes) and gave nothing over the scalar 8-row loop (4.0
    ms both for a 6144 x 2048 Q2_0 matrix): left as they were. Not done: FMA or wider
    registers (AVX) need a check of the CPU at run time; the f32 products of several
    columns (prompts) stay as the compiler vectorizes them.

149. Ternary products add in four lanes a row (23 Dec 2026; tracker rows 36, 38). A
    Bonsai-2B-shaped model (synthetic, 28 layers, Q2_0) took 0.61 s a token here, 80% of
    it in the ternary products, and two attempts to vectorize the old order (each row's
    sum one value at a time) gained 0-10%: the order itself was the limit. So the
    product of a ternary matrix (2-bit values v = c - 1, one scale a group of g values, g
    a multiple of 4: every Bonsai file) is now defined as: group by group in order,
    s = s + fold x scale, where fold = ((L0 + L1) + L2) + L3 and lane L_l is the sum in
    order of v · b over the group's values l, l + 4, l + 8, ... Each v · b is exact (v is
    -1, 0, 1 or 2), so only sums round, and four lanes are four SIMD lanes adding a row's
    next four values at once (each byte's four codes made the four lane values from a
    256-entry table). The interpreter adds in exactly this order (tensors.py
    ternary_matmul), so interpreter, nunnc run and native agree to the bit; a column or
    many, a row's result is the same (a prompt's columns are worked one at a time through
    the same kernel). What changes: the 2-bit model's scores are no longer the bits of the
    same model read at full width (dequantized, summed one value at a time), only within
    rounding (compare_bonsai.py: 2.0e-6 and 1.6e-6 relative; that check was equality
    before). A cargo test holds the fast path (aligned bytes, one and three columns) and
    the general one (codes unpacked, an unaligned start) to the definition written out
    plainly. Here: one 6144 x 2048 product 4.0 -> 1.6 ms; the Bonsai-shaped model decodes
    0.64 -> 0.26 s a token (2.5x) and reads an 8-token prompt in 1.9 s (was 3.2). Tried
    and dropped: eight rows in AVX2 registers (two rows a register, the same sums) was
    slower here (1.6 -> 2.8 ms a product), the switches between the SSE code around it
    and the AVX code costing more than the wider registers gave; it would need the whole
    row loop in AVX code, with the CPU asked at run time.

150. GPU and hot/cold neurons: where they stand (23 Dec 2026; tracker row 51). Nothing
    here can run or test a GPU (this sandbox and GitHub's runners have none), and no
    outside crates may be used, so a GPU path would be Vulkan compute reached through the
    system's own libvulkan by hand (dlopen and its function pointers) with compute
    shaders written as SPIR-V by Nunn itself: possible, but only worth starting with a
    device to measure on (the founder's laptop's integrated GPU, a phone's Adreno or
    Mali). PowerInfer's hot and cold neurons rely on ReLU models, where most of the MLP's
    neurons are zero for a given token and can be skipped; the models AIOS runs (Llama,
    Qwen, SmolLM, Bonsai) use SwiGLU, whose neurons are rarely zero, so there is little
    to skip without retraining (PowerInfer's own ReLU-fied models). The CPU path is what
    the founder's 4 GB laptop and phone will use, so the work went there (decisions
    147-149: 8-bit decoding 1.75x, Bonsai 2.5x faster). Next for row 51, with a device:
    measure Vulkan's matrix-vector speed against these CPU kernels on the founder's
    hardware before writing more.

151. A tool is a task with a contract (23 Dec 2026; tracker row 44). The agent's RUN
    commands already ran with a memory limit (the petal's control group and --mem) and a
    CPU-time limit (--cpu); a command that only waits (sleep, a read that never ends)
    used no CPU and could hold the agent, and so the app, for good. aios-petal now takes
    --wall SECONDS: the program runs under timeout -s KILL (coreutils' or busybox's, from
    the system's /usr or /bin, which the petal's root has; it refuses one found
    elsewhere), started inside the petal after its limits and before aios-confine, so it
    is the program's parent within the petal and kills it when the time is up. RUN
    passes --wall 30 by default (agent.use_wall(seconds) changes it; 0: none), so every
    tool command has a memory, a CPU and a latency contract, as tasks have in Nunn
    (memory <=, latency <). fuzz_petal.py: a petal with --wall 2 running sleep 30 ends in
    a few seconds; --wall 0 is refused. Shortcut: the in-process tools (READ, LIST,
    WRITE, RECALL, NOTE) keep their size limits and are not timed; they do not wait on
    anything outside the agent.

152. Privileged actions behind the Owner Gates (23 Dec 2026; tracker row 48). owner.nn
    had the five gates (decision 94) but nothing used them. aios-owner (Nunn) does:
    `enroll STATE` makes five 20-byte secrets and prints the otpauth:// line of each for
    an authenticator app (SHA-512, 8 digits, 30 s; Aegis and FreeOTP take these, Google
    Authenticator does not), and never writes over an existing STATE; `run STATE --
    PROGRAM ...` reads the five codes on standard input and runs PROGRAM (execute(): no
    shell) only when all five pass, as owner.nn's try_code says: each code in its own
    30 s step and once, all five within 120 s, any failure locking the gates (1 min, 5
    min, then 1 h), alerting and re-keying the ring; `alerts STATE` lists the failures.
    STATE (the secrets, each gate's last accepted step, the failures, the lock, the
    alerts) is written before any answer, so a restart forgets neither a lock nor a used
    code; a damaged or cut STATE opens nothing. Typing five 8-digit codes in one 30 s
    step is too much to ask, so a code may come with the Unix second it was typed and is
    checked at that second: such a time must lie in the last 120 s, not in the future
    (2 s for the clock's lag: owner.unix_now reads boot time + uptime), and no earlier
    than the code before it; a time outside that refuses the whole try without checking
    any code (so it neither locks nor tells anything). aios-gates (sh) is the console
    prompt: it asks gate by gate with echo off and adds each code's second. The secrets
    sit in STATE, readable by root alone (umask 077), until the hardware key core (ring
    1) can hold them. tests/attack/fuzz_owner.py drives it with codes made by Python's
    own HMAC-SHA-512: right codes open once (also typed over a minute), the same codes
    again, a wrong code at gate 1 or 3, the right codes while locked, four codes, times
    in the future, too old or out of order, a damaged or cut STATE, a second enrolment:
    0 findings; without the time checks, 5 fail. The image carries aios-owner and
    aios-gates. Not yet: the service's own settings changed only through it (the service
    reads them at start, so for now an owner runs, e.g., aios-gates STATE -- aios-sign
    model ...), alerts sent to the owner's phone.

153. The network edge, part 1: a TLS 1.3 client in Nunn (23 Dec 2026; tracker row 43).
    The Data Gate can only carry what an owner allows to the internet if the gate itself
    can speak to the internet, and today that means TLS. Nothing outside the language may
    be used (no OpenSSL library, no outside crates), so the client is written in Nunn
    from the RFCs, on the Lotus's ciphers, plus what other people's servers need: SHA-256
    (sha2.nn; HKDF's extract and expand apart, as TLS uses them), whole numbers of any
    size (bignum.nn: 26-bit limbs, Montgomery multiplication), RSA verification
    (rsa.nn: PKCS #1 v1.5 and PSS, SHA-256/384/512; 2048-8192-bit keys), ECDSA
    verification on P-256 and P-384 (ecdsa.nn: Jacobian points, Shamir's trick, the
    public key checked to be on the curve), X.509 (x509.nn: strict DER; issuer and
    subject compared as bytes; validity; basicConstraints with path lengths; keyUsage;
    extKeyUsage serverAuth; host names only from subjectAltName, "*" only as the whole
    left-most label of a name with two dots after it; an unknown critical extension
    refuses the certificate; SHA-1 and MD5 signatures fail; the system's PEM bundle as
    roots) and tls.nn itself: TLS 1.3 only, TLS_AES_256_GCM_SHA384 and
    TLS_CHACHA20_POLY1305_SHA256, X25519 with a new key each time, CertificateVerify by
    ECDSA or RSA-PSS, both Finished messages checked, KeyUpdate followed,
    NewSessionTicket passed over; no TLS 1.2, no resumption, no early data, no client
    certificates, no HelloRetryRequest (a server that will not take X25519 is refused).
    Everything is verification of public values, so none of it needs constant time; the
    one secret (the X25519 key) goes through x25519.nn's constant-time ladder. Two
    built-ins carry the bytes: send_bytes(c, bytes) and receive_bytes(c, n), and
    connect("net:HOST:PORT") reaches any machine by name (tcp: stays for the owner's own
    network); interpreter and runtime alike. Checked: sha2_test.nn (FIPS 180-4, RFC 4231
    and RFC 5869 vectors for SHA-256), bignum_test.nn (against Python's integers),
    compare_crypto.py (SHA-256, HMAC and HKDF against hashlib: 410 cases, 0 differ),
    tests/compare_pki.py (OpenSSL signs with RSA 2048/3072/4096, PKCS #1 and PSS, and
    ECDSA P-256/P-384: every signature accepted, every changed one refused; a test PKI
    of 19 chains judged exactly as `openssl verify -x509_strict -purpose sslserver
    -verify_hostname` judges them; 300 chains with changed bytes: none accepted that
    OpenSSL refuses; 114 of the 115 system roots read, the other is on P-521) and
    tests/compare_tls.py (against `openssl s_server`: both suites with P-256, P-384
    behind an intermediate and RSA certificates answer; TLS 1.2, AES-128 only, P-256
    only, a client certificate asked for, another name, an untrusted root and a missing
    intermediate refused; a proxy changing one bit of what the server sends: 40 of 40
    noticed). Not tested by a hostile server: a CertificateVerify signed by the wrong key
    (OpenSSL will not serve one; the signature check itself is compare_pki's). CI runs
    compare_tls.py --internet against github.com, huggingface.co and wikipedia.org. A
    handshake takes about 1 s in compiled code here (ECDSA and RSA in plain Nunn). Next:
    the gate carrying an allowed request out over this (part 2, decision 154). Added on
    24 Dec: P-521 (ECDSA verification and ecdsa_secp521r1_sha512 handshakes), so all 115
    system roots now read; compare_pki.py and compare_tls.py check P-521 too.

154. The network edge, part 2: the Data Gate carries what the owner allows (23 Dec 2026;
    tracker row 43). Until now the gate only said allow / deny / ask and an app had no
    way out anyway. A request may now carry path= (with method=GET or POST, port=,
    default 443): when the gate allows it (the owner's rule or a once-grant, after the
    personal-data scan of the data, all as before), aios-gate itself opens TLS 1.3
    (decision 153) to to=, checks the certificate is for that name against its roots
    (--roots, default /etc/ssl/certs/ca-certificates.crt), sends "METHOD path HTTP/1.0"
    with Host, Connection: close and, for a POST, the data as a text/plain body, and
    answers the app "reply <status> <body in hexadecimal>" (at most 256 KiB) or "deny
    <why>". HTTP/1.0 keeps the answer whole (no chunks to undo). The app never names an
    address: the gate resolves to= itself, or uses the owner's --hosts pins ("address
    name" lines). Every carried request is a line of the hash-chained audit log
    ("carried uid-N to=... GET /path status=200 bytes=..." or "failed=why"). Refused
    before anything is sent: another method, a GET with data, a path not starting with
    "/" or holding spaces or control characters (so no header can be injected), a port
    outside 1-65535; a gate with no roots refuses to carry at all. connect("net:...")
    now gives 0, not a mistake, when no machine answers, so an unreachable name cannot
    stop the gate. tests/attack/fuzz_gate.py gains a local `openssl s_server` for
    gate.test: asked first, carried once with the server's page as the answer, not a
    second time, the four bad requests refused, a server under another root refused,
    the audit log holding both; 33 checks, 0 findings (with the certificate check
    removed, the untrusted server's answer is caught). Not yet: the image runs no gate
    (it has no network), answers bigger than 256 KiB, the country of an address (the
    app's country= is still its own word), HTTP/2.

155. The router's bar from a real pair, and the owner's alerts to the phone (23 Dec 2026;
    tracker rows 47 and 48). (a) tests/check_real_router.py ran in CI (run of 23 Dec on
    02c5327): 24 short questions with known answers, SmolLM2-135M-Instruct as the small
    model and SmolLM2-360M-Instruct as the large: 16 of 24 right alone, 19 of 24 for the
    large alone. At the old bar (an answer less than 50% sure goes to the larger model)
    the large model was never asked: the small model's sureness ran from 0.51 to 0.84,
    and its wrong answers were as sure as its right ones (0.51-0.79). At 0.60 the large
    model is asked 4 times in 24 and 18 are right; at 0.80, 22 times for 19. The default
    is now 0.60 (aios-ai --sure 60; service.nn): two thirds of the large model's gain
    for a sixth of its cost. Sureness (the mean probability of the chosen tokens) is a
    weak signal on models this small; a better one (the large model checking the small
    one's answer in one pass, as speculation does) is the next step if real use shows
    the need. (b) aios-owner notify STATE GATE HOST PATH COUNTRY sends each Owner Gate
    alert not sent before as a request the Data Gate carries (decision 154): a POST to
    https://HOST/PATH, such as a push service on the owner's phone (ntfy and the like);
    the gate asks the owner the first time, like any request, and the alert says what
    failed without its Unix second (ten digits in a row would be taken for a phone
    number by the gate's scan, and the push service stamps the time itself). What was
    sent is remembered in STATE.sent, written after each one, so nothing is sent twice.
    fuzz_owner.py drives it against a stand-in gate: it stops while the gate asks, sends
    the three alerts once as carried POSTs with no long digit runs, then sends nothing
    more (0 findings).

180. Gemma 3, sliding windows and Phi-3's long rope (24 Dec 2026; tracker row 26). The
    last families decisions 74 and 75 left out. Gemma 3 text models ("gemma3_text": 270M,
    1B): Gemma 2's extra norms without its soft caps, a norm on each head's query and key
    (Qwen3's code), and local layers (layer_types, or all but every sixth) that see only the
    newest sliding_window tokens and turn by rope_local_base_freq, while the global ones
    turn by rope_theta with rope_scaling. The window works for Gemma 2 (every other layer),
    Phi-3 and the first Mistral 7B too, which until now were run without it (their
    windows, 2047 to 4096 tokens, matter only past that). It is not a second mask to keep in
    step: a local layer's query adds past(positions), 0 for the rows it sees and -1e9 or
    less for older ones, worked out from the positions alone, so whole caches, the f32
    window, pages, a reused start and speculation need nothing more, and pages that lie
    wholly before the window are not read. Shortcut: a local layer's cache still holds every
    row (Gemma 3's memory saving on long contexts is not taken yet).
    Phi-3's "longrope" ("su" in its first config.json): each rotation pair slowed by its own
    short_factor, or long_factor once a sequence passes original_max_position_embeddings,
    and cos and sin times sqrt(1 + ln(max / original) / ln(original)) at every length.
    transformers changes over in the middle of an answer that passes the original context
    and works the whole text out again; llama.nn chooses once, for the prompt and all the
    tokens asked for (as llama.cpp does): a cache then holds rows turned one way, and a
    phone is not asked to read 4096 tokens twice. The two differ only for a prompt shorter
    than the original context whose answer may pass it. A kept prefix cache says which
    factors its rows were turned by and is not reused with the others. partial_rotary_factor
    (Phi-4-mini turns 3/4 of each head) is followed too.
    tests/compare_gemma3.py: four random models (Gemma 3, Gemma 2 with a window of 4, Phi-3
    with fused matrices and a window, Phi-4-mini's layout) = numpy within 5e-6 of the
    largest score, in f32, 8-bit weights, four cache settings, whole and paged; chunked
    prompts and prompts run together the same bits; reused starts within 3e-6 (attention
    then sums over another number of hidden zeros: so on main before this too); speculation
    the same text; six mutations (the window one off, the local base, a page skipped, the
    window's slots not hidden, the long factors' reuse, the size of cos) all caught.
    Measured here (2 cores, a random model of Gemma 3 270M's shape): 0.13-0.15 s a token in
    f32 with 1.07 GiB, 0.11 s in 8 bits with 295 MiB (context 32); about 0.23-0.25 s a token
    after 1000 tokens (377 MiB in 8 bits), which take 38 s to read; with the window off the
    same within the noise. Real models: tests/check_real_longrope.py runs Phi-3-mini-128k
    (MIT, 3.8B weights) in CI in 8 bits against numpy's 8-bit model with both lists of
    factors, and asks it two questions: first run (24 Dec 2026, fc7e6a7) scores within
    2.9e-6 with either list, "Paris" and "42" answered, 68 s with loading, 6.6 GiB at the
    peak (so not for the 4 GB laptop). No real Gemma 3 is checked: Google's are published
    only under the Gemma terms, which the owner must accept himself (the ungated copies are
    the same weights), and the one Apache 2.0 model found
    (sleeping-ai/Gemma3-270M-Tinystories) is a bare .pt file without a config or tokenizer.
    Once accepted: python3 tests/check_real_model.py <folder of gemma-3-270m>. Not yet:
    Gemma 3's picture models (4B on), Gemma and Phi-3 from GGUF files (their tokenizers
    there are SentencePiece with scores, which llama.nn does not read yet), LoRA on either.

181. OpenQASM 3's classical code (24 Dec 2026; tracker row 29). quantum/qasm3.nn reads
    OpenQASM 3 into statements and walks them: int, uint, float, angle, bool and bit
    values with their widths, every operator of the specification in its order, casts,
    assignments, for over ranges, sets and bit registers, while, if / else, break,
    continue, end, gate definitions with loops, and indices worked out. The same walk
    serves two ends. If nothing depends on a measured bit, from_qasm() gives a plain list of
    gates (loops unrolled), so everything a circuit could do still works, to_qasm()
    included. If something does (repeat until a qubit reads 1, a counter of measured bits),
    the circuit keeps the program and counts(), noisy_counts() and device_counts() run it
    for each shot. A plain if (c == n) of gates stays a gate's condition, as before.
    Whole numbers wrap at their width and divide towards zero as in C (32 bits when no
    width is given, at most 62), and types meet as in C. Parsing is apart from quantum.nn's
    OpenQASM 2 reader because the two languages disagree: ^ is a power in 2 and exclusive or
    in 3, 1/2 is 0.5 in 2 and 0 in 3. Two faults this showed: to_qasm3() wrote ^ for a
    power (other tools would read exclusive or) and now writes **, or the number where the
    text would mean something else; and a parameter worked out from an expression was
    written with 10 digits (text()'s), so a circuit read back was 1e-10 off: num_text() now
    writes the 17 digits that give the same number. A program stops with a mistake after a
    million statements (most_statements(n)); counts() also no longer walks through every
    possible outcome to sort them (2^32 steps for a 32-bit register).
    tests/compare_qasm3.py: random expressions at 3 to 60 bits = Python's exact integers,
    random programs' amplitudes = numpy within 1.2e-16, and the counts of programs that
    depend on their measurements within five deviations of the exact chances (every result
    of every measurement followed), with readout errors too; interpreter = nunnc run =
    native. Mutated programs (45000, not kept as a test) end in a mistake or a circuit, never
    a crash: this found seven overflows and endless loops, now closed. Not read, each said so: def, extern,
    arrays, let, input / output, timing, switch, gate modifiers (ctrl @). An angle is not
    rounded to its n bits. Real hardware needs an account with a provider (the founder's).

182. The AI service shares turns and memory (24 Dec 2026; tracker row 25). Row 25 asked for
    one local service for every app; its parts were on main (files and socket, batches,
    prefix caches per app, router, agents, signed models). Two things an app could still do
    to the others were left. (1) serve() took every request waiting and answered none until
    all were done: an app that left a hundred made everyone wait for them. It now takes at
    most eight, one of each app in turn (turns(); the app is the uid the kernel gives; the
    ask folder's files count as one app), and the rest wait. (2) The model is chosen so that
    caches for models.CONTEXT (2048) tokens fit, but a request may be 4000 characters, which
    in Tamil is several times as many tokens, and eight are worked on at once: together they
    could take many times that memory. aios-ai now gives the service that room
    (use_room(), counted in the bits the caches are kept in: 8-bit caches hold more
    tokens); requests are worked on together only as far as they fit, with the same
    answers, and one that needs more alone is refused with both numbers. Paged caches keep
    one page in memory and have no such limit. tests/compare_service.py checks both;
    fuzz_service.py and fuzz_prefix.py: 0 findings, as before. With this the row is done.
    Not in it, for whoever owns those files: the ask and answers folders are open to every
    app (aios-ai.service makes them 0777), so an app can read another's file requests and
    answers; the socket has no such hole, and apps with secrets should use it. An agent's
    own prompts are bounded by agent.nn, not by this room.

183. Pictures: MiniMind-3V (24 Dec 2026; tracker row 40, step (c)). Its weights are
    published under Apache 2.0 (jingyaogong/minimind-3v: 65M weights with the projector, a
    PyTorch .bin; jingyaogong/siglip2-base-p32-256-ve: the frozen SigLIP 2 encoder, 95M),
    so vision.nn runs it: the picture resized to 256 x 256 (Pillow's BILINEAR as two
    matrices), cut into 64 squares, twelve transformer layers, a norm; a norm and two layers
    to the language model's width; and those 64 vectors in place of a run of <|image_pad|>
    tokens (llama.set_images). The language model is MiniMind-3 as it is. aios-see MODEL
    ENCODER picture.png question... asks from the command line, signed models checked as
    aios-ai checks them. Security: the tokens under a picture are the same for every
    picture, so a kept prefix cache would give one picture's rows to another: such a run
    neither takes nor leaves one, and the pictures are forgotten when it ends (each with a
    test). The service does not take pictures from apps yet: a request can only name a file,
    and the service must not read for one app what that app may not read itself; the picture
    has to come through the socket first. tests/compare_vision.py: random small models on
    four PNGs (colour, grey, alpha, larger and smaller) = numpy within 7e-6, the resized
    picture within one level of Pillow's, answers the same, interpreter = nunnc run =
    native. Measured here on random weights of the real sizes: 1.2 s a picture for the
    encoder, 1.4 s for a 95-token prompt and 20 tokens, 1.02 GiB in all (everything in f32).
    tests/check_real_vision.py runs the published weights in CI on the project's own
    evaluation pictures: first run (24 Dec 2026, fc7e6a7) on six pictures, scores within
    2.3e-6 of numpy's, 1.3 s a picture, 1.05 GiB; it names the golden retriever, the
    umbrella, the bicycle, the yellow sports car, the superhero and the race car, and
    invents details (the race car is "a Ford F-150"), more so in English than in Chinese,
    as its makers say. Compiled Nunn reads PNG, not JPEG: a photo has to be converted
    first. Not yet: MiniMind-O (speech), the MoE picture model, the encoder in 8 bits.

190. The network edge reviewed as an attacker (24 Dec 2026; tracker row 43; decisions 153
    and 154). A second agent, which had not written it, attacked the TLS client and the
    carrying Data Gate with a TLS 1.3 server and a certificate maker of its own
    (tests/attack/hostile_tls.py, from the RFCs with Python's standard library; OpenSSL's
    s_server cannot be made to lie). What held: a server without the certificate's key,
    with another host's, an expired, an untrusted or a forged certificate never got a
    request; signatures, Finished, the transcript, version and suite choice, key shares,
    nonces and record sizes were right, and 463 ECDSA signatures at the curve's edges
    were judged as Python judges them. What broke, each now fixed with a test that fails
    on the code before it:
    (a) Anyone answering for a server the owner had allowed could stop the gate: a time
    with a Z in the middle or a keyUsage longer than 7 bytes, read before any signature
    is checked, was a mistake that ended the program. (b) An intermediate authority made
    only for e-mail or clients (extended key usage) could vouch for a web server, one
    limited to other names was taken as unlimited when its nameConstraints was not marked
    critical, and a "critical" flag not written as DER's 255 passed for "not critical".
    All refused now, as is a leaf good only for "any purpose" (as in OpenSSL). (c)
    Personal data in the path of a carried request was not looked at, shown or counted:
    an app allowed to send nothing personal could send an address book in the query. The
    path is now scanned (also with %40 written out), counts towards bytes= and is on the
    owner's list. (d) "always" and "once" covered any kind of data, any port and any
    size, whatever the owner had been shown. They now cover the kinds and the port shown
    (and for once the size); another kind or port asks again, and a rule line of before,
    which names no kinds, allows nothing. (e) A grant given once was given again if the
    gate stopped while carrying: the log is now on the disk before anything leaves. (f)
    The gate serves one request at a time and could be held for ever by a server sending
    a byte now and then, by empty records without end, by an app that never read its
    answer, or by silent connections. A carried request now has 60 s in all
    (--patience; a last silence of at most 30 s comes on top), send() on an accepted local
    connection gives up after 30 s (the one change outside the Lotus: runtime.rs and
    nunn.py), an app has at most 16 connections and 32 waiting requests, and the owner is
    always served first, so the owner waits for one request at most. (g) Every failed
    connection left a file open, so about a thousand of them ended the gate. (h) Smaller
    breaches of RFC 8446: handshake bytes in the clear behind the ServerHello, messages
    across a key change or cut by other records, unknown record types taken as the end of
    the answer, ChangeCipherSpec after Finished, certificate extensions not asked for.
    (i) Work a stranger could ask for: at most 8 signature checks a chain, RSA keys to
    4096 bits and exponents to 33, 32 KeyUpdates.
    Checked by tests/attack/fuzz_tls.py (scripts of a lying server, 60 kinds of bad
    certificate, changed insides signed again) and tests/attack/fuzz_gate.py; both, with
    compare_pki.py and compare_tls.py, run in CI's network-edge job. Known limits: the
    scan finds what looks like personal data and is no proof (an app can encode what it
    sends, so kinds= is still its word); how often (every=) and the country are shown but
    not enforced or checked; no revocation (OCSP, CRL) or certificate transparency; the
    client sends no alert when it refuses; DNS is not encrypted, so who is asked for is
    visible on the network. This was a review by the project itself, not an audit from
    outside.

191. The kernel is pinned (24 Dec 2026; tracker row 49). Images were built from whatever
    kernel the build machine happened to run, so nobody could say which one an image held.
    aios/image/kernel.pin now names it for each machine: release, SHA-256 of the kernel
    file, SHA-256 of Ubuntu's package and its address at Launchpad, which keeps every
    version. tools/get_kernel.sh gives that kernel or none: a package or file with another
    hash is refused and deleted, and there is no falling back to /boot (which is used only
    if it holds the very same file). make_image.sh and make_usb_image.sh use it unless a
    kernel is given by hand, which prints a warning; out/kernel.txt says what was used.
    Pinned: Ubuntu's 7.0.0-1024-azure (x86-64) and 7.0.0-1020-azure (ARM64), the same
    flavour the tested images had until now; the hashes came out the same from apt's
    signed index, from Launchpad and from the CI machine's own /boot. A pin also stands
    still while kernels get security fixes, so it must be moved about once a month: the
    kernel-facts job prints the new line. tests/attack/kernel_pin.py: 13 checks.

192. Secure Boot with the owner's own keys, in the emulator (24 Dec 2026; tracker row 49).
    tools/make_secure_image.sh makes AIOS one program for UEFI: systemd's EFI stub (the
    boot loader), the pinned kernel, the initramfs and the command line in a unified kernel
    image, under one Authenticode signature by the owner's db key, which the firmware
    checks before any of it runs. Chosen over GRUB (as in the test image) because GRUB
    would need a second kind of signature for the initramfs and its configuration, and
    more code before the check. The command line holds lockdown=integrity, so root cannot
    change the running kernel; with Secure Boot on the stub takes no other command line.
    tools/make_secure_keys.sh makes PK, KEK and db (RSA-2048, SHA-256: what every firmware
    takes) on the owner's machine, readable by the owner alone, never inside a git
    repository and never over keys that are there. Ready-made tools of the distribution
    do the building and signing (ukify, sbsign, efitools); nothing of them is in the
    repository. /init says "secure boot: on", "off" or "none".
    tests/attack/secure_boot.py, in QEMU with OVMF's Secure Boot build and a machine that
    trusts only the test's keys: the signed disk image starts with the kernel locked down,
    also with a real model inside, and from USB (where this emulated firmware finds the
    same stick only in about half its starts, so the test tries a few times);
    refused by the firmware are the image without a signature, with one bit changed in
    the loader, the kernel, the initramfs or the command line, signed with another key,
    and Ubuntu's own loader signed by Microsoft; a command line given from outside
    changes nothing; and the unsigned image does start with Secure Boot off, so the
    refusals are the firmware's. The workflow secure-boot runs it with keys made for the
    run and thrown away.
    Not done: no real laptop has tried it (docs/secure-boot.md has the steps for the
    founder and what could stop a laptop from starting: only add the db key, never
    replace the maker's); nothing stops an older signed image from starting (no
    revocation or version counter yet); no measured boot (TPM); ARM64; the kernel's
    package is trusted as Ubuntu built it.

210. The oldest processor (24 Dec 2026; tracker row 38). On 11 Dec the image died at once in
    the emulator's default processor, and the test was moved to `-cpu max`. The program was
    busybox and the instruction vmovdqa (AVX, 2011): GitHub's ubuntu-latest (26.04) installs
    amd64v3 packages, for processors from 2013 on, and the image takes busybox, util-linux
    and the C library from the machine that builds it. An older laptop would have stopped the
    same way. Images are now built on Ubuntu 24.04, whose packages run on every 64-bit
    processor, and make_image.sh refuses a machine with v2 to v4 packages. nunnc itself used
    one such instruction, roundsd (SSE4.1, 2008), for floor and ceil: now the C library's
    functions, in both compilers. So **the oldest processor is any 64-bit one**. The whole
    image with the real model starts and answers, emulated in software (which refuses what
    the processor lacks), as core2duo, Penryn, Nehalem, Westmere, SandyBridge, phenom
    and qemu64 (workflow `laptop`); native.yml's job `image` runs qemu64 on every branch.
    GRUB tells a 32-bit processor in plain words that AIOS cannot run. Seen on the way: the
    runtime uses SSE2 for models on every processor, so AVX2 would make newer ones faster.

211. A stick for real computers (24 Dec 2026; tracker rows 28 and 38). (a) The kernel is
    Ubuntu's generic one instead of the Azure one, which has no USB 2 (EHCI) driver at all
    and built-in NVMe; the image also held no drivers for USB keyboards and sticks. The same
    pinning (kernel.pin) covers its drivers (modules.pin, tools/get_modules.sh), and
    tools/pin_kernel.sh moves both, compared with apt's signed index. Only aios/image/modules
    goes into the image, in loading order. (b) The screen: VGA text with a BIOS, simpledrm on
    the firmware's own picture with UEFI; no Intel or AMD graphics drivers, which need
    firmware files and can turn a working screen black. (c) The stick is one FAT32 partition
    that starts three ways: BIOS GRUB in front of it; Ubuntu's shim (signed with Microsoft's
    2011 certificate, which old laptops know) and signed GRUB, so Secure Boot can stay on; and
    systemd's 32-bit loader for 32-bit UEFI, as Ubuntu's 32-bit GRUB 2.12 is reported
    not to start a 64-bit kernel (Launchpad 2043941); this last way is untested, since Ubuntu
    24.04's emulated 32-bit firmware crashes before it reads the stick and newer Ubuntus
    have none (check_image.py screen uefi32-ps2 is there for a firmware that works). These loaders are the distribution's packages, copied
    at build time (shim BSD-2-Clause, GRUB GPL-3, systemd LGPL-2.1); none is in the
    repository. (d) tests/check_image.py works the stick by its screen and its PS/2 or USB
    keyboard, reads the characters and checks a picture of the screen. secure_boot.py needs
    QEMU 10 or newer for its last check (older ones write into the program given with
    -kernel, which breaks the signature), so that workflow builds on 24.04 and tries on
    ubuntu-latest.

212. Models from the stick, and the computer's own disk (24 Dec 2026; tracker rows 28 and 38).
    The models were in the initramfs, twice in memory (1.3 GB of 4). /init now mounts the
    stick read-only (nodev, nosuid, noexec) and the service reads them from there: 2.6 GB are
    free after the start instead of about 1.3, and Bonsai answers in 4, 3 and 2 GB. It
    mounts only a disk on USB whose first partition is FAT32 with this image's own number,
    given on the command line. The computer's own disk: drivers for SATA (AHCI), NVMe and
    eMMC are not in the image, and the old IDE drivers that Ubuntu builds into the kernel give
    each disk up before reading it (libata.force=disable, in the signed image too). Tested
    beside IDE, AHCI, NVMe and eMMC disks: zero reads and zero writes counted by the
    emulator, and the same bytes after. What the firmware reads before AIOS starts is not
    in our hands. Models are still checked by signature; if the stick is not found, the menu
    has a line that lets GRUB copy them into memory.

213. aios-report (24 Dec 2026; tracker row 38): one screen (80 x 25) for a phone photo: model,
    firmware, Secure Boot, processor and its newest instructions, memory, kernel, screen,
    keyboard, disks seen, times, the model, its first answer and the last errors. Serial
    numbers, UUIDs and hardware addresses are left out. A second and third screen (Alt+F2, F3)
    are open from the start, since the first answer can take minutes on an old computer.
    Not done: I2C keyboards; Wi-Fi.

214. The owner's files on the stick, only when asked (24 Dec 2026; tracker row 38).
    `aios-keep` copies /root/files to the stick's own partition, and the next start copies
    them back; `aios-keep off` deletes them. Nothing is written unless the owner runs it,
    the stick is writable only for that moment, and a copy is whole before it replaces the
    last. Tested on a copy of the stick (tests/check_image.py keep): the rest of the stick
    and the computer's disk stay the same. Not encrypted (said each time): sealing them
    needs a passphrase or the key core of ring 1. A command, not a background save, so that
    pulling the stick out at any other time can lose nothing on it.

215. What an emulator cannot show (25 Dec 2026; tracker row 38). (a) Linux's plain USB
    keyboard driver leaves a list of keyboards (many Microsoft ones, Cherry CyMotion, some
    Logitech receivers, Lenovo, Chicony, Apple) to drivers of their own, which the image
    does not have, so they would have been dead at the prompt. /init now loads `hid` with
    ignore_special_drivers=1: the plain driver takes them all (extra keys may do nothing).
    QEMU has no such keyboard, so the test checks only that the option is on. (b) The kernel's
    messages no longer write over what is typed (dmesg -n 1); aios-report and the menu's
    second line still show them. (c) An answer from Bonsai takes 70 to 90 s on a server's two
    cores, so minutes on an old laptop: a dot every ten seconds while waiting, and a fourth
    menu line that offers only the smallest model (aios.small). (d) aios/image/modules names
    the drivers for the processor's speed and cooling, so a kernel without them stops the
    build; aios-report shows the speed. Not tried: any real keyboard.

216. A stick that is not read whole (25 Dec 2026; tracker rows 28 and 38). (a) The third menu
    line failed on a BIOS in about one start of eight on GitHub, also on main (24 Dec), and was
    taken for slowness. It was not: when the stick gives nothing for more than about 5 seconds,
    the emulator's BIOS gives up and every later read fails; GRUB then starts the kernel
    without the rest of AIOS, which stops with "Unable to mount root fs". Any menu line can
    meet it; the third reads twenty times as much. (b) The menu now starts nothing that was not
    read whole. It says in plain words that the stick could not be read, and Esc starts the
    computer again, which finds the stick again. (c) Reading again without a new start was
    tried and dropped: a BIOS that lost the stick answers no read, and after a read error that
    goes away GRUB's second `linux` started a kernel without its command line, so without
    libata.force=disable: it attached the computer's own disk (the emulated one; no stick was
    ever given out with this). (d) Tested with read errors made on purpose (check_image.py):
    bios-badread, 60 failing reads and then none (30 until 28 Dec: a start asks 10 to 31
    times by the machine, so some never saw the message and some needed more than the three
    starts allowed; now it presses Esc until the errors are used up); bios-stall, nothing for 20 seconds; and a
    stick that is never readable. When the message comes up in the other BIOS tests, they do
    what it says, at most twice, and print it.

Naming (30 Nov 2026): the founder chose **Nunn** (நுண், "fine, precise"; the root of
நுண்ணறிவு, intelligence, and நுண்கணிதம், calculus). Programs end in `.nn` (not `.nu`, which
Nushell uses), the compiler is `nunnc`, the interpreter `interpreter/nunn.py`. "Ganit" was
the working name until this date; older commit messages still use it.

Keywords (1 Dec 2026): the founder decided keywords stay **English** (`let`, `fn`, `if`...).
There are no keyword packs in other languages. Names, text and comments may still be
written in any script, so `let கணிதம் = 2` and `print("வணக்கம்")` work everywhere.

170. Packages (24 Dec 2026; tracker row 16). A package is a folder whose nunn.json gives its
    name, version, licence and the SHA-512 of every file in it. tools/package.nn (Nunn)
    writes it: `package.nn FOLDER NAME VERSION LICENCE`, later just `package.nn FOLDER`;
    dot files and symbolic links are left out. Nothing new in the syntax: `import
    shapes.area` already found shapes/area.nn, and `import shapes` now also finds
    shapes/main.nn when shapes is a package. On import the nearest nunn.json at or above
    the module's folder is read, and the import is refused when any listed file was changed
    or is missing, when the module is not listed, or when the manifest is damaged or names
    a file outside its folder. All files are checked, not just the imported one, so data
    that comes with the code is covered. A program inside the package's own folder is its
    author's at work, and is not held to it. The interpreter (packages.py), nunnc
    (package.rs) and the Nunn compiler (selfhost/packages.nn) say the same
    (tests/check_packages.py). A compiled program carries the checked code in it and checks
    nothing when it runs. Limits: SHA-512 in the manifest shows damage and changes, not who
    wrote it: someone can pack a changed copy under the same name. Before packages come
    from a network they need the owner's signature on nunn.json (aios/lotus/signing.nn has
    it). No versions are compared and no package asks for another yet. Shortcut: the Nunn
    compiler does not follow folders that are symbolic links to find a manifest, and stops
    with from_json's own mistake when nunn.json is not JSON.

171. A debugger in the interpreter (24 Dec 2026; tracker row 16). `nunn.py --trace
    program.nn` shows each line as it runs and every value that changed; `--debug` stops at
    a line (`b 12`), steps (Enter into functions, `n` over them, `o` out), shows the
    variables (`v`), the calls (`w`) and the source (`l`), runs Nunn typed at its prompt,
    and stops where a mistake happens with the variables as they were. It is the
    interpreter with a look before each statement (interpreter/debug.py), so programs do
    what they do without it, except that a task's latency limit is not kept (time at the
    prompt would count). Steps are statements, not expressions. Compiled programs have no
    debugger. tests/check_debug.py holds a whole session to the letter.

172. Mistakes from other languages explained (24 Dec 2026; tracker row 16). What someone
    used to Python, Rust or C writes first (tests/habits.md: 82 programs) got answers such
    as "did you mean 'cos'?" for const, or pointed at a later line. interpreter/habits.txt
    now says what to write instead for foreign words (def, elif, struct, None...),
    characters (# ; ' && !), methods (xs.append(4)) and symbols found in the wrong place
    (x += 1, if x = 5, f(a = 5), xs[0:2]). The same programs are accepted as before: a hint
    is only looked up once there is a mistake. When a file cannot be read and a foreign
    word stands before something on its own line, that word is reported ("Nunn has no
    'def'"), since the parser only trips later. A block never closed is reported where it
    was opened, not at the end of the file, and an unclosed bracket names its line. nunnc
    includes the same file; selfhost/habits.nn is a copy a test compares. The Nunn parser
    now gives every hint the other two give: compare_selfhost_check.py compared only the
    first line of parse mistakes and now compares all of it.

173. Open, for the founder: language changes that beginners' mistakes point to (24 Dec
    2026). None is made. (a) Two statements on one line with nothing between them are
    accepted, so `print "hi"` prints an empty line and does nothing with "hi", and
    `"""text"""` is three texts. Suggested: a statement must start on a new line or after a
    `{` or `}`. No program in this repository would change. This is the one mistake Nunn
    lets through in silence. (b) `7 // 2` is 7, as `//` starts a comment. Suggested: keep
    it, and add a built-in for whole division, or say floor(a / b) as now. (c) Asked for
    most and missing: part of a list (xs[0..2] could take a range, which has no meaning as
    a position today), sorting a list, default values for parameters (records have them),
    and reading a line the user types.

200. A kernel of our own, the first foundation (24 Dec 2026; tracker sheet AIOS, "Own kernel
    components"). kernel/ is a small x86-64 kernel that runs in the QEMU emulator only; it
    is in no AIOS image and Linux is replaced nowhere. docs/kernel.md has the design, how
    AIOS could move to it step by step, and why that is a work of years. It starts from a
    Multiboot loader, hands out and takes back memory pages, reports faults, has a clock of
    100 ticks a second, lets tasks take turns whether they give way or not, and runs
    programs in petals: address spaces of their own with one gate out and a right for each
    call. Chosen: Multiboot, because QEMU starts such a file by itself (starting from UEFI
    comes with the first real use); the whole kernel at the physical addresses of memory,
    programs from 512 GiB on, because the kernel then never needs a program's address; and
    traps as the only way to change tasks, so there is one piece of code for it.

201. The kernel is Nunn and assembly, with nunnc unchanged (24 Dec 2026). nunnc's code for
    int and bool needs about 15 runtime functions; kernel/x86-64/runtime.s has them with
    nothing under them, and kernel/bare.py adapts the assembly nunnc prints (functions
    named hw_... become processor instructions, copies to decimal registers go). Lists,
    maps, kept text and decimals do not link, so they cannot slip in. No Rust, no C, no
    outside crate. A compiler target of its own was the alternative; it would have to be
    kept in the Nunn-written compiler too, for no gain yet. Worth doing in nunnc one day,
    for all of Nunn: bit_and and its kind on whole numbers as one instruction, and
    hexadecimal numbers.

202. How the kernel is tested (24 Dec 2026). What gives the processor no orders (pages,
    address spaces, the program loader, the loader's memory map) runs as an ordinary
    program against simple models with random work, damaged program files and too little
    memory (kernel/tests/core.sh); planted mistakes were caught. The rest runs in QEMU in
    the workflow kernel (kernel/tests/run.py): with and without the processor's guards
    (SMEP, SMAP, UMIP), with 8 MiB, 128 MiB and 4 GiB of memory, 22 hostile programs, and
    five mistakes of the kernel itself that must be reported. The first start in QEMU
    showed one fault in the kernel: the table of pages went over the loader's command line,
    which lies right behind the kernel; it could have gone over the loader's memory map
    too. Not covered: attacks through caches and guessing (Spectre and its kind), several
    cores, real machines.

203. Time in the kernel (24 Dec 2026). A second look at the kernel found two holes, both
    closed. (a) A program could read the processor's time counter (rdtsc) without the right
    to the clock; it is now closed to programs (CR4.TSD), so trying is a fault. (b) Whoever
    ran when the clock ticked paid for the whole tick, so a program that always gave way
    just before was never charged and never stopped. Each turn is now charged when it ends,
    however it ends, with the time it really had by that same counter, the kernel's work for
    it included; a budget is given in ticks and measured against the clock at the start.
    kernel/tests/tasks_test.nn tests turns, charges and limits with a clock it moves itself;
    in QEMU a thief of time beside an honest endless program must be stopped first.
    That check failed at first (found 25 Dec 2026): the scheduler was right, the thief went
    first, but core/main.nn had not cleared away the program before it, so the two had the
    numbers 2 and 3 and not the 1 and 2 the test asks for. The script was put right, not
    the test.

204. Messages between petals (25 Dec 2026; kernel/core/messages.nn). Three calls: send a
    whole number to a petal, wait for one, and ask who sent the last. The right to send
    names one petal and one direction, is given when petals are started, and the sender's
    name comes from the kernel. Chosen: room for one message in each petal, and a sender
    that is told "full" and tries again, because a sender that waits could be held for ever
    by a hostile receiver; numbers of 0 or more only, so an answer below 0 is always the
    kernel's; and one number, not text, because larger things belong in shared memory (the
    next step). A petal over its time that ends each turn by waiting is stopped too: the
    old check looked only at tasks that were ready. Petals that wait when nobody can send
    are stopped. Tested with rights, limits, two that wait for each other and 20,000 random
    steps against a model; six planted mistakes were caught. Known: one allowed sender can
    keep a petal's room full and shut out the others.

205. Memory shared on purpose (25 Dec 2026; space_share in kernel/core/spaces.nn). The
    kernel can show one page to two petals when it starts them: the first may write it, the
    second only read it, neither may run it. Chosen: one way, because a page both can write
    lets each change what the other has just checked, and two pages do for both directions;
    decided by the kernel at the start, so there is no new call to attack; and the count of
    holders kept in the page table's own byte (2 to 255: 1 to 254 holders), so a page comes
    back exactly once, when its last holder ends. Giving a page back twice is still noticed
    unless it is shared. Tested with either side ending first, too little memory at every
    step and 254 holders; five planted mistakes were caught. In QEMU a petal reads what
    another left after that one ended, and is stopped when it tries to write.

220. One app cannot see another's questions (24 Dec 2026; tracker row 25). Decision 182 left
    a hole open: the AI service also took questions as files in /run/aios/ai/ask and left
    answers in /run/aios/ai/answers, and aios-ai.service made these open to every app
    (0777). tests/attack/service_privacy.py runs the service as that file says and attacks
    it as another uid. On the code as it was, it found sixteen things: an app could read
    another's question and its answer, take the question away, put an answer of its own
    where the other would look, and - not known before - (a) take the service's own socket
    away and put one of its own there, so that every app asked it instead; (b) read and
    replace files in the agents' memory folder (their contents are sealed; UMask=0000);
    (c) stop the service for everyone by holding about a thousand connections open (files()
    then failed: no file numbers left). Options: a folder for each app, made by root and
    named by its uid; or only the socket. The socket, because the kernel names the app
    there, nothing is written anywhere, no name can be guessed, no link planted, nothing
    left behind, and it is less code. Now: the folders are gone from service.nn, the image,
    Termux (aios-ai-start removes old ones) and CI; the service's folder is 0755 and what
    it writes is 0600 (UMask=0077), the agents' memory folder is 0700 (StateDirectory), and
    only the socket is opened to every app, by ExecStartPost, once it is there. One app may
    hold 32 connections, all together 512, and is told when it asks for more. aios-ai --ask
    question (instead of --once) answers and stops, for trying a model without a socket;
    aios-ask - reads the question from standard input, since other programs outside a petal
    can see a command line. The same test: 0 findings. fuzz_service.py still plants files
    and links where the folders were, and checks that they do nothing. What this does not
    do: two programs with the same uid are one app to the service (on a phone in Termux
    everything is); root sees everything; and an app can still notice that the service is
    busy, not with whose question or what.

290. Nunn on Windows and macOS (24 Dec 2026). nunnc builds on both from the same source, still
    without outside crates, and `nunnc run` runs every test program there except the ones
    tests/run_tests.py lists by name with the reason (12 on Windows; on macOS one,
    which reads Linux's /proc). What was
    Unix only: random numbers come from BCryptGenRandom on Windows; local sockets (a path)
    say they are not there on Windows yet, since Rust's library has none, and
    tcp:127.0.0.1:... works; execute() takes a Windows path; "x/." is a folder only, as on
    Linux; the program's folder is C:\... and not \\?\C:\... . On macOS local sockets get
    Linux's 208 KB instead of 8 KB, else a program that reads its own long line waits for
    ever. Everywhere: text appears at each print() on a terminal, not at the end; a mark
    (BOM) that Windows editors put before UTF-8 text is skipped by all three lexers; a
    program saved as UTF-16 is told to be saved as UTF-8. Tamil prints in the console
    whatever its code page (Rust writes UTF-16 to it). Installed as nunn, the same program
    runs a file without the word run. .gitattributes keeps every file's bytes the same.

291. Native .exe files: not done, and what they would take (24 Dec 2026). A Windows user has
    no assembler, linker or C library to link with: Microsoft's are several GB, MinGW some
    hundred MB. So nunnc build says it needs Linux. The way there: (a) the assembly can stay
    as it is, with Linux's calling convention, if the runtime's functions (capi.rs, about
    130) are declared extern "sysv64" on Windows, and so are the calls back into the program;
    (b) runtime/nunn_rt.c (127 lines) moves to Rust, so no C compiler is needed; (c) nunnc
    writes the .exe itself: an assembler for the instructions x86.rs uses and a PE writer
    that puts the program into a copy of the runtime made beforehand. (c) is the work, some
    weeks, and Linux would gain from it too (no gcc). A smaller step on the way: nunn.exe with
    the program behind it in one file, which runs like nunnc run and no faster.

292. Packages (24 Dec 2026). .github/workflows/platforms.yml builds them, runs all programs with
    them, installs and removes them as a user does, and keeps them with SHA256SUMS as the
    run's artifact nunn-packages for 90 days. It publishes nothing. Linux is built with GCC
    and glibc 2.17 of manylinux2014 (2014), and the workflow fails when a newer glibc is
    needed; it is tried on CentOS 7 to today's Fedora and Arch. A static program (musl) would
    also run on Alpine, but its library would not link on the user's glibc system, which
    nunnc build needs. Windows links Visual C++'s library in, so nothing is installed first,
    and is tried on Server 2022 and 2025 and on Windows 11.

293. Installers (24 Dec 2026). tools/install.sh and tools/install.ps1 install for the user alone,
    without root or administrator, refuse a package whose SHA-256 is not the one in
    SHA256SUMS, start the new nunnc before the old one is replaced, touch nothing that is
    not theirs, and remove everything again (tests/check_install.py). The numbers come from
    the same place as the package, so they find damage, not a taken-over account; that needs a
    signature.

294. Open, for the founder: publishing and signing (24 Dec 2026). Nothing is released.
    docs/install.md says what signing takes. Until a release exists the one-line installs
    say that they could not download.
    To publish: (a) on GitHub, Actions, platforms, the newest green run on main, Artifacts:
    download nunn-packages and unpack it (five files: four packages and SHA256SUMS); (b)
    Releases, Draft a new release, tag v0.1.0 on main, attach the five files under the names
    they have; (c) leave "Set as a pre-release" off, since the installers ask for the latest
    release and GitHub does not count pre-releases, and press Publish release. Then the
    status note at the top of docs/install.md can go. All five files must be from the same run.
295. sum(), mean() and norm() take numbers only, in the interpreter too (25 Dec 2026). It gave
    4 for sum([1, 2, true]), Python's answer, where compiled programs stop and where 1 + true
    is a mistake in both; and its message for text was Python's. Changed: the interpreter,
    not the test that found it (tests/compare_native.py, on the new windows_text.nn). Seen
    beside it and left for whoever owns the language: in the interpreter mean([]) ends in
    Python's own trace, min([1, true]) gives an answer and min([1, "a"]) shows Python's words;
    mean([1 m, 2 m]) works in the interpreter only.
    (28 Dec 2026: the code for it is now agent G's, decision 230, whose message names the item.)

296. nunn test and nunn fmt (25 Dec 2026). The packages hold devtools/, editor/vscode/, tools.md
    and the six files of selfhost/ the tools import (docs/findings-l.md). Options to start
    them: (a) their whole path, which a beginner cannot be asked for, and which left the test
    runner useless on Windows and macOS, where a Nunn program cannot learn the folder it was
    started in; (b) a new built-in for that folder, a change of the language in three
    places; (c) nunn knows the two names, starts the tool beside itself and passes it the
    folder and what runs a program (--started). (c). A file of the user's named just "test"
    or "fmt" comes first, and nunnc run is as before. tests/check_install.py tries both
    tools, and the language server over the socket VS Code uses on Windows, on every system.

297. Nunn's own library is in the packages (25 Dec 2026). lib/ is beside nunnc, where decision
    270 looks for it, and library.md is with the other pages. Windows and macOS have no
    /proc, so the parser in selfhost/, and with it the mistakes shown in VS Code, did not find
    it there and would have called `import dates` a mistake. Options: (a) hand the tools the
    folder, as --started does; (b) `../lib`: a program's paths start from its own folder, and
    lib/ is beside devtools/ and selfhost/, in the packages as here. (b), three lines.
    Limit: dates.now() and dates.today() stop with a message on Windows, which has no `date`
    program; the clock belongs in the language (docs/findings-k.md, missing 2).

221. An app's picture goes to the AI service through the socket (24 Dec 2026; tracker row
    40). A request is one line, `picture: <base64> question`; the service never opens a file
    for an app. Options for the bytes: (a) raw bytes after a line that says how many: then
    the service waits inside receive_bytes() for an app that stops half way, and everybody
    with it; (b) a file the app leaves and the service reads: a name, a link, a file left
    behind (decision 220); (c) one line of base64: waiting() already says when all of it has
    come, a line is at most 1 MiB, and nothing new is needed in the language. (c), so a
    picture may have 780 KB. aios-ask --picture photo.png (or base64 photo | aios-ask
    --picture - for a picture on standard input) reads the picture with the app's own
    rights and sends only its pixels, no side above 500, as a PPM: the model looks at
    256 x 256. aios/ai/picture.nn turns the bytes into pixels in memory, in Nunn: PNG (its
    own inflate), PPM, and JPEG since decision 223. The size a picture says it has is checked first (1,048,576 pixels
    in the service); what it unpacks to is never held whole, only 32 KB to copy from and the
    rows, a side above 1024 averaged on the way; it stops at the last row, so 300 MB packed
    into 300 KB cost 1.3 s and 175 MiB in all; at most 8192 blocks with codes of
    their own (45,000 empty ones would have taken 12 s). Metadata is stepped over: place,
    time, camera and preview reach neither the model nor the log. A picture of one app is
    never used for another: decoder and llama.nn forget it when it is answered, whatever
    way it ends (the test found a palette left after a broken PNG; fixed), and no prefix
    cache is made or used. Pictures take seconds, so each round answers the questions in
    words first and then one picture, the apps in turn. aios-ai --vision ENCODER
    --vision-model FOLDER, or both folders in the folder of models (used when they need at
    most half of the memory there is). An encoder in that folder stopped the service before
    (models.size wanted its vocabulary); now it is no language model.
    Measured (two cores, random weights of MiniMind-3V's sizes): a 1000 x 750 PNG 8.1 s in
    all, 256 x 256 6.5 s, of which the most is a 160-token answer (random weights never
    stop early); a 4000 x 3000 PNG through aios-ask 8.5 s in all; the service 1.05 GB, 5 MB more
    than before its first picture. The decoder alone: 4 to 5 s for a million colour pixels of
    PNG (list items have no type for the compiler, so each sum is worked out by the runtime).
    Found by a review before this reached main: a program that has made a vector store, as
    the service has for its notes, copies every list it hands to a function, whole
    (runtime.rs, Value::owned: deep_copy once STORES_MADE). The decoder handed the file to
    small functions, and one picture of 744 KB, thousands of empty pieces, kept every other
    app waiting for over 200 s. It now hands over places in the file, not the file; the
    same picture takes under 2 s. The test's reader makes a store too, and three such
    pictures are sent to the real service while another app asks (under 15 s, or it fails;
    with the decoder as it was the test did not end in 8 minutes). For whoever owns the
    runtime: copying only values that hold a store would make every program with one faster.
    tests/attack/fuzz_picture.py: every PNG filter and way of packing against Python's,
    1500 broken pictures, 30 hostile ones, and two apps at a real service.
    What it does not do: another app can notice that a picture is being worked on (its own
    answer is late, up to about 10 s); PNG checksums are not checked; no interlaced or
    16-bit PNG; what is written in a picture can mislead the model, as any text can.

222. The agents' memory survives a restart under the owner's PIN (24 Dec 2026; tracker row
    46). The key of the sealed notes was a plain file, readable by whoever reads the disk,
    or lived in memory only. Now it may be a random key kept in /etc/aios/memory.locked,
    sealed (ChaCha20-Poly1305) under a key Argon2id makes from the PIN: aios-key (Nunn).
    aios-lock, once aios-pin says the PIN is the owner's, has aios-key write the open key to
    /run/aios/memory.key; aios-key refuses a place that is not a tmpfs. The AI service keeps
    the memory open while that file is there, so a restart of the service needs no PIN, a
    restart of the machine does, and the duress PIN (which deletes both files: aios-lock
    lists them in key-files) shuts it: the service forgets the key and the apps' prefix
    caches as soon as the request it is working on is done. Changing the PIN seals the same
    key again. Options left: the notes' keys straight from the PIN (a changed PIN would mean
    sealing every note again); the PIN given to the service itself (then it lives there).
    What someone with the disk can still do, plainly: try PINs with no limit, since nothing
    in this hardware counts them. One try costs 1 MiB and two passes; Nunn needs 1.7 s for
    it, fast code perhaps 1 ms (an estimate, not measured), so a PIN of 4 digits falls in
    seconds and one of 6 in under an hour on one processor core, in less on many. The file
    of PINs (/etc/aios/pins) allows the same guessing. So a PIN keeps out a finder, not a
    laboratory; a passphrase of five or six random words does keep it out, and the lock
    screen takes one (up to 256 characters). They can also delete notes, put back an older
    locked file with an older PIN, and see how many notes there are and how long. Someone
    who is root while it is open reads everything. RAM that is swapped to a disk that is
    not encrypted could hold the open key: use no swap, or zram. Only the hardware key core
    ends the guessing.
    Found on the way, on main: a note sealed with another key stopped the AI service for
    every app, and did so again after every restart: read(key:) of a file that does not open
    ends the program, and with a key in memory only every restart leaves such notes. Now the
    notes of each master key are in a folder named after it (a name that says nothing about
    the key), notes of an earlier memory-only key are deleted, and each note has a sum beside
    it made with the app's key (HMAC-SHA-512), so one the disk damaged or somebody put there is
    left out instead of opened. (Notes made with a --memory-key file before today lie
    directly in the memory folder, stay there, and are not read; no installation of ours
    used one.) Also found: aios-pin set answered "duress" when
    the duress PIN was typed as the current PIN, and wiped nothing; aios-lock --set now
    checks it as the lock screen does, and the answer is "wrong".
    The review also found, and the test now holds: the duress PIN and then the owner's PIN
    while the service was busy left it working with the lost key (now a file named after the
    key lies beside the open one); a key-files list without an end of line ran into the next
    name, so the duress PIN missed two keys; a changed locked file could ask for hours of
    Argon2id (now at most four times ours, 7 s).
    tests/attack/fuzz_memory_key.py: 85 checks, 0 findings. Not yet: aios-lock in the image
    (nothing there outlives a restart), a locked key on phones (Termux has no lock screen of
    ours), the open key wiped from the service's memory byte by byte (Nunn frees it, it does
    not overwrite it).

223. JPEG pictures (24 Dec 2026; tracker row 40). Phones write JPEG, which nothing in Nunn
    read (decision 183). picture.nn now does, from the standard (ITU-T T.81): baseline, 8
    bits, grey or three colours, colours at full or half size, restart marks. The Huffman
    codes are read in Nunn; the rest (quantization, inverse cosine transform, averaging down
    by 2, 4 or 8 when a side is above 1024) is one 64 x 64 matrix a colour, multiplied with
    a whole row of blocks at once, so a 12-million-pixel photo is never held in full. From
    the notes in the file one number is used, how the camera was held, and not kept: phones
    save pictures lying on their side. Colours at half size are repeated, where most
    programs smooth them (2 of 255 on average, at most 15 at an edge). Refused with the
    reason: progressive (some web pictures), 12 bits, four colours, colours in scans of
    their own. A broken file is refused at the first block that needs bits it does not have.
    The service takes a JPEG up to 780 KB and 4,194,304 pixels; larger photos go through
    aios-ask, by standard input, since Nunn has no way to read a file as bytes (asked of the
    language: read(path) as bytes would let aios-ask take photo.jpg by its name).
    Measured (two cores): 1000 x 750 0.6 s, 1600 x 1200 (320 KB) 1.0 s, 4000 x 3000 of 1.7
    MB 6 s and of 3.9 MB 10 s with its base64, most of it the codes; memory 55 to 290 MiB
    in the app that asks. Through the service, answer of 160 tokens included (random weights
    of the real sizes): 1600 x 1200 7.0 s, a 4000 x 3000 JPEG by aios-ask 9.7 s; the service
    1.05 GB. fuzz_picture.py: 73 JPEGs against Pillow's reading (within 2 of 255 where no
    colour is at half size), broken ones among the 1500, 21 hostile ones: 1835 checks, 0
    findings.
    Found by the mutated copies of picture_test.nn, for whoever owns the language (old
    differences, nothing here depends on them): abs() of a list says why in the interpreter
    and only "could not use those values" compiled; round() of a boolean is 1 or 0 in the
    interpreter and a mistake compiled.

260. Built-ins that give a whole number give a machine number (25 Dec 2026). `int(k / 2)`,
    `floor(a / b)`, `bit_and(a, b)`, `has(m, k)`... gave a general value, and a variable that
    takes one was a general value everywhere. Now `int`, `floor`, `ceil`, `round`, `code`,
    `find`, `bits`, `has`, `exists`, `float`, `from_bits`, `abs`, `min` and `max` have the type
    they always had while running. `floor(a / b)` and `int(a / b)` of whole numbers are one
    operation (`floor_div`, `int_div`): the machine's division when both are below 2^53,
    where the quotient as a decimal can never round up to the next whole number, and the old
    way past that. The bit built-ins are one instruction, or one call for shifts.

261. The runtime takes a short way first (25 Dec 2026). The usual operators on two numbers or
    two texts, `xs[i]`, `xs[i] = v`, `push`, map changes and the checks of declared types are
    tried without looking up names or preparing the words of a mistake; only when that does
    not succeed does the old code run, with its messages. A list given to a function with a
    declared type (`list<int>`) was gone through at every call, an expensive step for each
    item: 100,000 calls with a list of 100,000 took more than 25 s (stopped there), now 0.016 s. The kinds of the
    last 64 long lists (64 items or more) are remembered by a Weak reference: Rust moves a
    list with one somewhere else before changing it, so a remembered list is an unchanged
    one. The same answers the question of decision 221: only values that hold a vector store
    are copied at once, not every value of a program that has one. A long text's being ASCII is remembered the same
    way (one text, kept until the next).

262. The compiler works out what lists hold (25 Dec 2026). Options: (a) say in the language
    that `list<f64>` holds only decimals: it would change answers (`type([1, 2.5][0])` is
    int, and declared lists keep it so); (b) look at every item's kind while running, inline:
    needs the layout of a value in ten code generators; (c) guess and check: a variable holds
    what it was given first, each change widens the guess (whole numbers and decimals together
    are "numbers"), and when lowered code had relied on a narrower one, everything is lowered
    again. (c): `[0.0, 5.2]` changed only by decimals is read and written without general
    values; `list<int>` the same; numbers of both kinds become decimals only where a decimal
    is the other side of + - * /, which gives the same result. Variables of more than one type
    are now found together, so the compiler lowers its own source 4 times instead of 24.
    Everything is the same in the Nunn compiler, to the letter.

263. Lists of numbers are tested by random programs (tests/compare_lists.py): interpreted,
    compiled and native must agree. Found on the way, an old mistake in native code: a
    variable that began as a whole number and became a general value (`var t = n`, then
    `t = t + 0.5`), divided into a declared `f64`, was read as it was at the start. The answer
    was wrong, without a mistake shown; lazy_regs in x86.rs now leaves out what is worked out
    from a variable. Also: max() and min() of values that cannot be compared
    now say why, as the interpreter does (in Nunn's words, decision 230). Loops that change
    the list they go through are among these programs since decision 232 is on main too.

270. Nunn's own library is a package named by its folder (25 Dec 2026). What a Python user
    misses first is in lib/, written in Nunn, and `import dates` finds it from any program.
    Options: (a) carry the library inside nunnc and the interpreter; (b) a path the user
    sets; (c) one more folder to look in. (c), as it is the smallest change and the same in
    all three: after the three folders of decision 170's rules comes the folder lib, with a
    nunn.json, at or above the program that reads Nunn (nunnc, interpreter/nunn.py). The
    user's own files come first, so a new module here never changes an old program. As lib/
    is a package, a changed file in it is refused, and whoever changes one packs it again
    (`tools/package.nn lib`; tests/check_library.py says when it was forgotten). A compiled
    program carries the modules in it and needs no lib/. Names are short, and Python's where
    Python's is clear: `csv`, `statistics`. Limit: the compiler written in Nunn learns where
    it is from Linux's /proc, so on other systems it finds only the program's own modules.

271. The library's mistakes (25 Dec 2026). Nunn has no way to stop with a message of one's
    own, so mistake.stop(why) looks `why` up in an empty map: the message reads
    `"February 2026 has no day 29; it has 28 days" is not in the map`. Options: give back
    none, or a list with a mistake, which a beginner forgets to look at; or a new built-in,
    which belongs to the language (docs/findings-k.md, 1). When there is one, one line in
    lib/mistake.nn changes.

272. Dates (lib/dates.nn, 25 Dec 2026). A Date is a day and a Moment a day, a time and a
    zone; there are no moments without a zone, the commonest mistake with Python's datetime.
    Moments are whole seconds. India is known by name with its history (one hour more in
    1941-42 and 1942-45; no single time before 1906), UTC too, every other zone by its
    offset. The time now comes from the system's `date` command, else from Linux's /proc.

273. CSV (lib/csv.nn, 25 Dec 2026). A table is a list of maps named by the first row, every
    value text; `numbers(table, name)` asks for decimals and names the row that has none.
    No type is guessed: a phone number or a PIN code that starts with 0 stays as written.
    Quotes follow Python's reader; three things are stricter, as silence loses data: a quote
    never closed, a row of another length and two columns of one name are mistakes (rows()
    reads the last two). Numbers are written with all their digits (lib/exact.nn).

274. Statistics (lib/statistics.nn, 25 Dec 2026). `deviation` and `variance` are of a sample
    (n - 1), as Python's; `..._of_all` divide by n, and the names say which. Quantiles are
    numpy's and Excel's. Sums keep what each addition rounds off, so values near each other
    and far from 0 keep 12 digits of their variance. Numbers may have units. Sorting is in
    lib/lists.nn, a sixth module, as statistics and tables need it and Nunn has none.

275. Text (lib/texts.nn, 25 Dec 2026). `len` counts Unicode characters; padding, wrapping,
    cutting and reversing count what a reader sees as a letter (Unicode's grapheme clusters,
    checked against node's), so தமிழ் is 3, क्ष is 1 and a family emoji is 1. A letter is one
    column wide, an emoji or a Chinese character two. Terminals differ about Indian scripts,
    so columns of Tamil may still be a little off on some. `lakhs(12345678)` is 1,23,45,678.
    `decimals(x, 2)` rounds the number as it is stored, as Python's f"{x:.2f}" does. Not
    there: patterns (regular expressions) and old Korean written in parts.

276. Linear algebra (lib/linear.nn, 25 Dec 2026). solve, inverse, determinant and
    least_squares, on lists of rows or tensors, in Nunn, row by row with tensors (400 unknowns in 0.3 s compiled): elimination with the largest
    pivot, Householder reflections, and exact determinants of small whole numbers (numpy
    gives 6.66e-16 where 0 is right). A matrix whose columns make each other up is a mistake
    that names the column; numpy gives huge numbers there. Next, if larger matrices are
    wanted: the same in blocks with the runtime's matrix product, and eigenvalues.

280. The tools for programmers are in devtools/, written in Nunn (24 Dec 2026). They import
    selfhost/'s lexer, parser and checker instead of having their own, so they follow the
    language when it changes. devtools/source.nn adds what the compiler throws away:
    comments, columns and each word as it was typed. docs/tools.md is their manual. Run by
    the interpreter they are slow (a few seconds for some hundred lines), so each can be
    built with nunnc. While writing them: `len(xs)` in the interpreter copied the list,
    which made loops over a list take time squared; `len`, `has` and `type` no longer copy
    outside a task (in one, copies still count against its memory).

281. Tests are plain Nunn (devtools/test.nn). Options: a library with check(a, b), new
    syntax, or what is there already. In a file ..._test.nn a line that is only a value is a
    check: `area(2) == 12`. Such a line has no other use in Nunn, needs no import, and lets
    the runner show both sides. The runner writes a changed copy beside the file (a dot
    file, so that imports and data are found), with each check wrapped where it stands: the
    comparison is still the programmer's own and lines keep their numbers. A line that gives
    false fails even when it is a call, so a check cannot be forgotten by leaving out
    `== true`. A test that stops the program fails and the run goes on after it.
    `// stops: words` says that a test must end in that mistake: a comment, since Nunn has
    no way to catch one. Limits: no time limit for a test; nunnc finds some mistakes before
    running, so those tests are reported first.

282. The formatter keeps each word on its line (devtools/fmt.nn). It sets spaces,
    indentation and empty lines, and no more: newlines have a meaning in Nunn (grammar.md
    section 4), and what stays on its line cannot change it. Before writing, it compares the
    lexer's tokens before and after, with what starts a line, and the comments; the parser
    sees nothing else, so the program is the same. tests/check_format.py also compares the
    Rust parser's trees on every .nn file, those files with other spaces, and random
    programs. The layout is what most of the repository does: 207 of its 258 files that
    parse would not change. The choices where files differed: no spaces around `^`, two
    before a comment after code, lines inside a bracket under its first item (or 4 spaces in
    when the bracket ends its line). **For the founder:** whether to format the repository
    (51 files, 1200 lines of differences, most of them the space before a comment), and
    whether CI should then hold files to it.

283. The language server connects to the editor, not the other way round
    (devtools/lsp.nn). Servers usually talk over standard input, which a Nunn program cannot
    read (decision 173). So the extension listens on a socket in a folder only the user can
    open and gives its path; on Windows, a port of the computer itself that takes one
    connection. The checker is selfhost/checker.nn, the same as `nunnc check`, mistake for
    mistake. The extension (editor/vscode/extension.js) is plain JavaScript without packages
    and runs only the Nunn it is part of, or one named in the user's own settings: never a
    program from the folder that happens to be open. Its colours are written for it, and
    tests/check_vscode.js compares them with Nunn's lexer on every file, and runs the
    extension against a stand-in for VS Code. It has not been tried in VS Code itself here.

284. The prompt is its own file (interpreter/prompt.py): history, lines that go on, Ctrl-C,
    Tab, `:v` and `:s`. It is in Python, because reading what is typed is not in Nunn. A
    name can be declared again there, and only there: at a prompt one corrects oneself.

230. What a built-in takes is Nunn's to say, not Python's (25 Dec 2026, agent G; tracker row
    16). tests/compare_random.py runs every built-in and operator on 36 kinds of value (some
    50,000 small programs) in the interpreter and compiled; 1 in 6 gave something else, most
    of them Python's own behaviour or words showing through. Now: a boolean is never a number
    (round(true), abs(true), sum([1.5, true]) are mistakes, as true + 1 always was; int(true)
    and float(true), which ask for a number, stay); keys() takes a map, sum() and mean() a
    list; the message says what was needed and what came ("abs(): this needs a number, not a
    list"). dot(a, b) is the operator a · b. mean() of quantities works compiled too. int()
    and float() read the digits of the nine scripts from Devanagari to Malayalam and of Urdu,
    since char_kind() calls them numbers, and no longer 1_000. For a program of its own the
    worst found was in none of these: compiled code forgot the declared type of a program's
    variable inside functions (docs/findings-g.md, 16).

231. A file that is not a program gets a message (25 Dec 2026, agent G). Not UTF-8, a folder,
    missing, a package's nunn.json damaged, a range longer than the memory: the interpreter
    and nunnc say the same, and the exit status is never 0 (tests/attack/broken_input.py). A
    mistake inside the interpreter itself still shows Python's report, so that it can be
    reported, but its exit status is 1 now; it was 0. The mark some Windows editors put first
    in a file (U+FEFF) is left out. A loop over a range counts instead of making the list. Text
    files keep their line ends when read ("\r\n" stays; lines() takes it as one end): the
    interpreter gave "\n", so read(write(x)) was not x. A picture whose size is a lie (4294867189
    x 1431689135 pixels in 100 bytes) ended compiled programs; it is a damaged picture now.

232. A loop and a call see values as they were when they started (25 Dec 2026, agent G). Value
    semantics (grammar.md, rule 6) did not say what `for x in xs { push(xs, x) }` does: the
    interpreter never ended, compiled code went through the list as it was. The second is
    right by the rule, so the interpreter copies a list that the loop's body could change
    (seen in the program's text; others are not copied). The other way round, compiled
    print(xs, grow()) showed the xs that grow() had changed. A function declared inside an if
    or a loop of the program itself may use the program's names, compiled too.

233. Programs of several files (25 Dec 2026, agent G). A mistake in a function of a module was
    shown with the module's line number and the program's name and text ("line 6" of a
    program of 3 lines), by all three. A line is now passed on as module number x 1,048,576 +
    line (compiler/src/error.rs), so no code generator changed: the runtime takes it apart
    when it tells the mistake; the interpreter adds the file where the function is left. The
    checker looked for the variables of a function by how deep it was defined, so one made by
    another function (`fn two() { let tick = counter()  return tick() }`) or taken from a
    module (`let up = c.up`) was refused: "'n' has not been declared". Scopes have numbers
    now. That was the one false alarm found; some 40,000 random programs had none, because
    none of them did this.

234. A place that changes is worked out once, with its type (25 Dec 2026, agent G). In
    `ps[next()].items[0] = 9` next() ran twice, in all three: once to find the place and once
    to look up what type items has. And compiled code did not check the type inside a map or
    behind a record's field (`counts["a"]["b"] = "x"` in a map<text, map<text, int>>,
    `p.grid[0][1] = "x"`), nor of a program's typed variable that a function changes: a wrong
    value went in silently, and stopped the program somewhere else or never. The compiler now
    keeps the record it went through and names the way on from it ("grid[]", an item of
    grid), so the code generators did not change.

235. One name, one meaning, for functions too (25 Dec 2026, agent G). `let`, `var`, `record`
    and `import` refused a name already declared in the same block; `fn` and `task` replaced
    it without a word. Interpreted, the later one won; compiled, `let a = 5  fn a(x) ...` kept
    the 5 and two functions were "cannot be built yet". Both are the mistake "already declared
    here" now, and so is a parameter named twice. Only the prompt lets a name be declared again
    (229). rand() gives the bell curve, as numpy's standard_normal, and always did; the
    editor's help said 0 to 1, so the help, the guide and the grammar now say what it is.

236. Output that cannot be written ends the program (25 Dec 2026, agent G). When nobody reads
    any more (`nunn prog.nn | head`) it ends without a word, status 141, as other programs
    do; on a full disk it says so, status 1. Native code said nothing and gave status 0,
    nunnc run panicked. nunnc run shows each line when it is printed, no longer all of them at
    the end. A program's text cannot hold the character with the number 0 (write char(0)). Ctrl-C ends an interpreted
    program at once, status 130; it ran on before. write() refuses a device or a socket: run
    by root it put a file in the place of /dev/null.

237. The interpreter lends values to functions (25 Dec 2026, agent G). A list given to a
    function was copied at every call, so a loop that looked at each square of a 100 x 100
    grid through a function copied 100 million numbers; people who learn Nunn only have the
    interpreter. A parameter cannot change, so the copy is only needed when the caller's
    variable may change while the function runs, or when a function inside it keeps the
    parameter. Both are seen in the program's text (changed_outside, has_function): then, in
    a task (copies count there) and at the prompt a copy is made as before. What a function
    gives back is a copy unless it was the function's own variable.

**Open proposals for the founder from decision 230's programs** (seventeen programs of 36 to
115 lines, now in examples/; none is done, each would add syntax or a built-in). In the order
in which they were missed:
    00. (The limit on while loops: done, decision 343.)
    0. `let g = 9.8 m/s²  70 kg * g` is 70 kilogram-grams, not 686 N, without a word: after a
       number with a unit, `* g` is the unit gram even when g is a variable. It is what the
       grammar says, so it was left; it is also the first formula of every physics book.
       Proposal: a mistake ("g is a unit here and also your variable: write 70 kg * (g)") when
       a variable of that name is in sight and the sign is `*` or `·`; `/` stays, since 100
       km/h is written everywhere. The guide warns of it meanwhile.
    1. sort(xs) by a function. (Sorting itself is in the library since 25 Dec: lists.sorted.)
    2. A part of a list or text: xs[1..3], which is a mistake today, so nothing would change.
    3. Reading the keyboard: input() or read_line(). Without it no program can ask anything.
    4. `<` between texts, in the order min() and max() already have.
    5. x += 1: 67 of the 1,254 lines are x = x + something or the like.
    6. A way to go on after a mistake (a file that cannot be read, int("abc")), such as
       int(t, else: 0).
    7. Joining lists: [1] + [2, 3] adds item by item, which surprises everyone who comes from
       Python, and ["a"] + ["b"] gives ["ab"] without a word. "marks: " + [1, 2] is a list of two texts.
    8. to_json(value), the way back from from_json().
    9. 1e5 and 1.6e-19 as numbers: science writes them so.
    10. (Done in the library: texts.left, texts.right, texts.decimals.)
    11. for i, x in xs, default values for parameters.
    12. `7 // 2` is silently 7. nunnc check could warn of a comment that begins with a number
        directly after a value.
    13. "\u0b95" and "\x41" silently lose their backslash: a mistake would be better.
    14. 1 == true is true, as in Python, while 1 + true is a mistake.
    15. Interpreted whole numbers have no limit, compiled ones 64 bits: a program can work
        while it is tried and stop when it is built.
    16. random(): a decimal from 0 to 1, each equally often, and random(1..6). rand() gives the
        bell curve, which nobody who writes a game expects; the guide has a dice to copy.
    17. A field or variable that may be empty: `next: Node or none`. Today a record that points
        to another of its kind (a linked list, a tree) needs a list of at most one.
    18. stop("the marks are missing"): a program cannot end itself with a message of its own,
        nor with an exit status; people reach for assert, exit or raise.
    19. Longer programs of several files: a record of another file is made as bank.Account(...)
        but its type is written Account; bank.Account as a type too would be what people try.

250. Files that lie (25 Dec 2026; tests/attack/fuzz_files.py). read() of GGUF, safetensors,
    ONNX, .pth, PNG, PPM and WAV files and from_json, attacked with some 400 files made by
    hand and thousands changed by chance, compiled and interpreted. Broken before: sizes
    whose product wraps past 2^64 (a crash, or 17 GB asked for by a file of 90 bytes), rows
    without columns, thousands of tensors on the same bytes (2 GB from a file of 1 MB),
    tables of 100,000 names (compared one with another: minutes), a small picture unpacked
    whole however much came out. Now a shape read from a file has at most 64 sizes, a
    product that fits, and, when it is empty, sizes no larger than the file or 2^20; the
    tensors together claim no more bytes than the file has (files that share bytes are
    refused: no program we know writes them, and .pth, where sharing is normal, keeps its
    own rule, decision 135); lengths are compared with what is left before memory is taken;
    lists in GGUF settings nest at most 32 deep and JSON 900 in both (the interpreter took
    more); a picture stops unpacking at its own size. The safetensors reader's own small JSON
    parser is gone (json.rs reads the header, so sizes and offsets must be whole numbers).
    A crash of the interpreter itself now ends with status 1, not 0. Whole models
    (tests/attack/fuzz_model.py): a config.json or GGUF setting of 2^40 heads or layers filled
    tables for hours, and an added token without a character was found everywhere, for ever;
    counts are now at most 65536 (no model has more), and such a token is left out.

251. Two ways out of an app petal, closed (25 Dec 2026; tests/attack/fuzz_petal.py). An app
    started from the owner's terminal could type into it (ioctl TIOCSTI): the owner's shell
    then ran the line, outside the petal, as the owner. Newer kernels can be built without
    that call, older ones have it; the seccomp filter now refuses it, and TIOCLINUX, by the
    32 bits the kernel reads. And a file or folder left open by whoever started the petal
    stayed open inside: an open folder is a way round the petal's own root. aios-confine now
    closes all but standard input, output and error. Not used by anything of ours (Nunn's
    files are closed when it starts a program). A new session for each petal (setsid) would
    also stop the typing, but would take Ctrl-C away from the owner. Also: HOME's owner is
    looked at again after it is bound, so changing it for a link in between gives nothing.
    Tried and held: memory through memfd, /tmp, System V shared memory and socket buffers,
    /proc's own switches, processes, other apps' files, the network. Not limited: how much
    an app writes into its own HOME (it can fill the disk), and its share of the processor.

252. The lock screen and the Owner Gates, attacked at the keyboard (25 Dec 2026;
    tests/attack/fuzz_lock.py, fuzz_owner.py). Broken before: tries at several consoles at the
    same moment were counted as one, so five wrong PINs were not the limit, and the same
    five codes opened the gates more than once; pulling the plug within seconds could take
    back a wrong PIN, or the deletion of the keys after a duress PIN; one key file that could
    not be deleted, or a state that could not be written, saved the keys after it; a clock
    set back (a dead battery) made a wait of an hour one of years; a terminal that went away
    counted as wrong PINs. Now aios-lock and aios-gates hold a lock (flock) for each try, and
    aios-lock has the disk written (sync) before it shows any answer; the keys are deleted
    first, by rm, which goes on after a failure, with the copies a power cut in the middle of
    a write may have left; no wait is longer than an hour; an empty line is not a try. The
    duress PIN and a wrong one do the same steps and take the same time (medians of 20 within
    2 ms). Programs that call aios-pin or aios-owner directly must take the lock themselves.
    flock is needed (util-linux or busybox): aios-lock --set says so before PINs are set. Still
    true (decisions 110, 222): whoever has the disk can guess PINs without limit, reset the
    count, or put back an older state; deleting is not erasing on flash storage; and after a
    duress PIN the agents' memory is visibly empty.

253. The stick before 4 January, looked at without an emulator (25 Dec 2026; decisions 210 to
    215; tests/attack/fuzz_stick.py). Changed: Ctrl+C in the middle of aios-keep left the
    stick writable; files that did not all fit into memory at the next start were brought
    back in part without a word, and the next aios-keep would have put those few in the place
    of all of them. Now the owner is told, and aios-keep refuses for that start. Read and
    found right: only a disk on USB with this image's own number is mounted, read-only; no
    drivers for the computer's own disks; nothing on the stick outside the image is run;
    models are checked by signature; aios-report shows no serial number, address or question.
    True, and worth knowing: whoever has the stick can change AIOS itself on it (with Secure
    Boot only the loaders and the kernel are checked, as the first screen says). And with
    UEFI, Ubuntu's loader (shim) may write one setting into the computer's firmware memory,
    not its disk: the oldest loaders it still accepts (SbatLevel, shim's sbat.c). Windows is
    not affected; an old Linux on the same computer may then refuse to start with Secure Boot
    on until it is updated.

254. One app against all the others (25 Dec 2026; tests/attack/fuzz_gate.py and
    fuzz_service.py). Broken before: a character whose small letter is two characters, in any
    app's request, stopped the Data Gate (nothing could leave until it was started again); an
    app that was refused, or asked the same thing, again and again made the audit log grow
    without end, and with it the time each request of anybody took; "complete:" with nothing
    after it stopped the AI service. Now letters are compared by their numbers; the log goes
    on in a new file every 2000 lines (a file missing from the middle stops the gate, as a
    changed line does); refused requests of one app get 100 lines an hour, the last of which
    says so; a question already waiting adds no line; an empty request gets an answer. As
    before, lines cut off the end of the log are not noticed: a chain cannot know its end.

255. An app in the background of the owner's terminal (25 Dec 2026;
    tests/attack/fuzz_petal.py). Started with "&", an app could make itself the one that
    reads the terminal, or leave its session, and got what the owner typed next at the
    shell: a PIN, say. The seccomp filter now refuses TIOCSPGRP, TIOCNOTTY, TIOCSCTTY and
    TIOCSETD, and setsid() when the petal has a terminal. Price: a shell inside a petal has
    no job control.

256. A petal's share of the processor (27 Dec 2026; tests/attack/fuzz_petal.py). Eight busy
    processes of an app left a program of the owner's 12% of a processor. The petal's control
    group now has a fifth of an ordinary share (cpu.weight 20; cpu.shares 205 in version 1),
    however many processes it starts, and all that nobody else wants. Chosen over a fixed
    limit (cpu.max), which would slow an app down on an idle machine. Where the kernel has no
    such group, each process gets a lower priority (nice 10), which is weaker against many.
    Not done: a limit on what an app writes into its HOME. That needs a file system with
    project quotas, or a disk image of a fixed size for each app; which, and how large, is for
    the founder to choose together with how apps are installed.

240. How speed is compared (25 Dec 2026; tests/bench/run.py, docs/benchmarks.md). The same
    answers first, then time; the programs take turns; median and spread; every program
    starts with a clean environment, because this one held numpy to one thread and old
    kernels through OPENBLAS_NUM_THREADS and OPENBLAS_CORETYPE. The matrix product is the
    mean of ten (one is too short for two threads), at 1024 and also at 1000, because 1024
    is a size at which Nunn's own column walk is at its worst.
241. Without the network the language model is a stand-in with SmolLM2-135M-Instruct's
    shape and random weights, and docs/benchmarks.md says so. Speed and memory carry over,
    text does not. `--model FOLDER` runs the real one.

300. A whole number that does not fit is a mistake in tensors too (25 Dec 2026, agent N;
    docs/findings-n.md). Plain whole numbers were always told ("too big for 64 bits"), but
    whole-number tensors wrapped as numpy's do: `tensor([100, 100], "i8") · tensor([100,
    100], "i8")` gave 32, not 20000, without a word. Now `+ - * ^ · -x abs sum` on i8, i32
    and i64 tensors are worked out exactly and must fit in the result's type, and a number
    put into such a tensor (`tensor(t, "i8")`, `t[0] = 300`, a declared type) must fit too;
    a decimal is still cut to a whole number first. Wrapping on purpose has its own names
    (wrap_add, wrap_mul). A line of tests/cases/tensor_compiled.nn that recorded the
    wrapping was changed. `int()`, `floor`, `ceil` and `round` of a decimal past 2^63 are
    mistakes in compiled programs; they gave 9223372036854775807 or -9223372036854775808.

301. What a tensor gives as one number is worked out in f64. `sum` and `mean` of f16 and f32
    tensors were rounded to the tensor's type: `sum(ones(100000, "f16"))` was infinite. The
    order of adding is still numpy's (pairwise). A product of f16 tensors adds in f32 and
    rounds once at the end (f16 alone cannot count past 2048). `sqrt`, `exp`, `log` and
    `softmax` of whole numbers give f64 (i8 gave f16: `exp` of 12 was infinite). An empty
    tensor has no max, min, mean or argmax. `x / 0` is a mistake for every x, 0 included.

302. Quantities: one rounding, and an order that agrees with `==`. The scale of `g/mL` is
    a whole number over a whole number, rounded once. A quantity is kept in SI units, so 7 cm
    came back as 7.000000000000001 and `floor(value(29 cm))` was 28: the amount is now the
    whole number when that is within the rounding of those two steps. `==` on quantities
    has always allowed one part in 10^12 (3 ft-long sums of rounded units would never be
    equal), but `0.1 m + 0.2 m` was both `==` and `>` 0.3 m; now what is `==` is neither
    `<` nor `>`. `5 m^-1` is five per metre: it was read as `(5 m)^-1`, 0.2. The power of a
    unit is a whole number (`m^0.5` silently became no unit at all).

303. Lists: `sum`, `mean` and `norm` keep what each addition rounds away (Neumaier), so
    [10^16, 1, -10^16] adds to 1. The interpreter did this only on Python 3.12 and later,
    and compiled code never. `∑` and `·` add plainly, in order, as a loop does.
    `norm` no longer overflows when only the squares do. Not-a-number in a list
    makes `max` and `min` not-a-number wherever it stands, as on tensors, and `argmax` says
    where. The `mean` of a whole-number tensor adds exactly, too.

304. Comparing a whole number with a decimal is exact: 9007199254740993 is not 9007199254740992.0.
    Compiled code made the whole number a decimal first. It still does so for a whole number
    written in the program (they fit), so `x > 0` is as fast as before; another whole number
    against a decimal goes through the runtime.

305. `^` follows `sqrt`: what is not a real number is a mistake (`(-8.0) ^ 0.5` printed a complex
    number in the interpreter, nan compiled), and `0 ^ -1` is a division by zero. Too
    large is infinite, as for `*`. `round(x, n)` rounds the decimal's exact value (2.675 is a
    little less than it looks: 2.67). `sqrt` and `log` of not-a-number are not-a-number in
    native programs too (they were a mistake there), and 1 to any power is 1.

306. Numbers with a power of ten: `6.022e23`, `1e-9`. `let dt = 1e-6` was accepted and gave 1:
    the line was read as `let dt = 1` and then `e - 6`, with e = 2.718... Of the two repairs,
    a mistake or what everybody means by it, the second. It is always a decimal, and one too
    large for a decimal is a mistake. The same trap stood open for `let c = 2 π`, `2x` and `2 sin(t)`
    (c = 2, and a π nobody asked for). So what follows a statement on the same line must be
    a statement that does something: a value alone, or a call to a function that only gives a
    result (sin, sqrt, sum...), is a mistake that says to write `*`. `f(1) print(2)` stays.
    Not caught: `let y = 2 f(x)` with one's own f, which may do something.

307. **Open, for the founder:** four questions of taste about numbers. (a) *How many digits print
    shows.* It shows 10, so 0.1 + 0.2 shows 0.3 but 12345678901.5 shows 1.23456789e+10, and
    text(x) read back is not x. Options: as now; the shortest digits that read back the same
    (Python, Rust, JavaScript: 0.30000000000000004); as now for print, plus a way to ask,
    say `text(x, digits: 17)`. Recommended: the last. (b) *The last digit of sin, cos, tan, exp, log and `^`.* They come from the C library, within
    1 unit in the last place of the truth, but about 1 answer in 1000 has another last digit
    on a processor with other instructions, and on another system's library. Everything else
    gives the same bits on all five processors. Our own versions would give the same bits
    everywhere; they cost some 300 lines and some speed. Recommended: only if reproducing
    results to the last bit matters for papers or for pooled devices. (c) *Temperatures.* Only
    kelvin: `C` is coulomb, and there is no way to write 20 °C. A temperature scale with
    another zero is not a unit; a function `celsius(20)` giving 293.15 K would be the
    simplest. (d) *`let a: f32 = 0.1`* keeps all 64 bits: outside tensors `f32` is only another
    name for f64. Options: as now (never less exact than asked), or round to f32 as a
    tensor does. Recommended: as now, said in the guide.

310. Every page of the kernel's memory has a name (25 Dec 2026; kernel/core/pages.nn and
    spaces.nn; step 1 of docs/kernel-memory.md). The kernel knew of a page only whether it was
    out and how often. By a mistake it would have shown a program its own page tables, and
    when a petal ended it gave back whatever its tables led to: 14 of 44 wrong entries were
    not noticed, 16 gave pages of others to the next petal. Now the page's byte is two names
    of 4 bits: who may write it and who may read it; the same name twice is a petal's own
    page, nobody and a name is a table. A page comes back only from who is named. Chosen
    over a kind, an owner and a number of holders in one byte, because a number cannot tell
    which petal gives the page back; and over one bit for each petal, which needs two bytes
    and does not say who writes. The price: a page has two holders at most, and not 254 as
    decision 205 had it; the kernel only ever used two. space_map, which showed any page it
    was told, is gone: space_add takes the page itself. New tests run the kernel's own
    machine code as a Linux program (kernel/tests/fast.sh): every byte with every call, every
    state that tiny machines can reach and 1.2 million random steps, with the rules of the
    plan checked. kernel/tests/mistakes.py plants mistakes; four of the first 27 went
    unnoticed and showed what the tests did not look at. They do now.

311. A petal's limit on memory is also a promise (25 Dec 2026; pages_promise in
    kernel/core/pages.nn; step 2 of docs/kernel-memory.md). A program file of 960 bytes could
    take 257 MiB, and with 14 of them nothing was left for anyone. Now a petal is started
    with a limit in pages, its page tables and the shared pages it holds counted (small
    parts far from each other need more tables than pages), and the kernel never promises
    more than there is. So: free pages = those promised to nobody + what each petal may
    still take + shared pages, after every step, and a petal below its limit always gets a
    page. Chosen over a limit alone, where four petals with a quarter each leave nothing;
    over setting the pages aside at the start, which takes 32 ms for 256 MiB; and over
    adding up what a file asks for, which says nothing about memory asked for later. The
    price: memory promised and not used lies idle until step 7 lowers promises. The kernel
    has a limit too: after its start it takes nothing more for itself. With 14 hostile files
    beside it, a petal that needs 100,000 pages got none before and gets all now. Tested as
    in decision 310, in 48,423 states of tiny machines; 48 planted mistakes were caught.

312. Nothing of a petal stays in memory after it (25 Dec 2026; pages_clean in
    kernel/core/pages.nn and clean_up in kernel/core/tasks.nn; step 3 of
    docs/kernel-memory.md). The kernel cleared a page only when it gave it to someone, so what
    a petal had written stayed until then, perhaps for ever. Now a page that comes back is
    dirty, and given to nobody until the kernel has cleaned it: when it has nothing else to do,
    and at every tick, at most 505 pages or 32,768 looks for them (0.3 ms). It goes round the
    map of all pages, so with N pages in the machine and D to clean, those counted that others
    leave meanwhile, all is clean after (N + 64 D) / 32,768 ticks: 1.6 s for a petal of 256 MiB
    in 4 GiB, 45 ms on an idle machine. Whatever others do it is 65 N / 32,768 ticks at most,
    21 s for 4 GiB (corrected the same day: this said 1.6 s whatever others do, and a larger
    petal that ends just after makes that wrong). Chosen over clearing at the end of a petal,
    which stops the clock for 40 ms, and over a list inside the dirty pages, which attackers
    change first. A clean page is trusted and not cleared twice; the tests look into every free
    page after every step. No petal pays for the cleaning with its own time. Also left behind,
    and now not: a petal's registers on the kernel's stack for it (gone at the next tick), the
    last message it was sent (gone when it takes it or ends), and a mark in four registers that
    nothing uses, by which one petal could tell the next something (cleared at each trap).
    Tested as in decision 310: 445,231 states of tiny machines, 24 more planted mistakes, and
    in QEMU the kernel looks for a petal's secret in all of its memory. A review the same day
    planted 17 mistakes of its own; 14 went unnoticed. They and seven more are among the 93
    that kernel/tests/mistakes.py plants now, and the kernel's own trap entry is tested as
    well. Not hidden: how long a tick takes tells that some petal has ended.

313. The clock never waits long for the kernel's memory work (25 Dec 2026; kernel/core/blocks.nn,
    space_give in spaces.nn, ends.nn; step 4 of docs/kernel-memory.md). A search for a free page
    looked at one page after another: a petal that gives a page back and takes it again could
    make each search a look at all 1,048,576 pages of 4 GiB, 8 to 10 ms, as often as it liked.
    Now two counts for every 2 MiB say how many of its pages are free and how many are dirty,
    so a search looks at 2,570 numbers at most, and the cleaner passes over blocks with nothing
    to clean. A petal gets blocks of its own while there are any, so whole blocks come back for
    large pages later (step 6). The counts are a second truth beside the bytes, so one function
    writes both, and the tests compare them in every state of tiny machines and at every step of
    whole lives; a wrong count could refuse a petal its pages, each time it asks, or leave one
    uncleaned, but never give away a page that somebody has. Chosen over a bit for each page (50
    looks, but each page's truth stands there twice), a third level of counts
    (1,040 looks; it comes with memory above 4 GiB) and a list of free pages (one look, but free
    pages would no longer hold only zeros, and attackers change such lists first). A petal
    that ended gives its memory back in slices at the ticks, who ended first is first, and keeps
    its place, its promise and what others may send to it until the last page is back; its page
    tables themselves say what is left to do. While a program is loaded the clock may tick after
    each page; the others have their turn when it is loaded, which is enough while only the kernel
    starts programs. The price: 256 MiB of an ended petal are gone after 2.1 s on a busy machine,
    not 1.6, and after 42 s at most, not 21, whatever others do in 4 GiB; 256 KiB after 0.03 s,
    not 0.33. At a tick giving back and cleaning share one bound, about half a millisecond at worst.
    Tested as in decision 310: 549,463 states of tiny machines, 1.2 million random steps with
    ends in slices of any size, wrong counts, and 37 more planted mistakes, 130 in all, all caught.
    A review on 27 Dec 2026 found no fault in the code, but 19 of its 38 planted mistakes went
    unnoticed, and it corrected sentences here and in the plan (the tests compared the counts less
    often than was said, half a millisecond is not a ceiling, a bit for each page would be 50 looks,
    not 41). All 19 are planted now, 151 in all, and the kernel's own stack has a mark at its end.

314. A petal can ask for memory while it runs, and says how much but never where (28 Dec
    2026; kernel/core/heap.nn, calls 9 and 10 in gate.nn; step 5 of docs/kernel-memory.md). A
    program had the memory of its file and nothing more, so it could not keep a list or a
    text. Now it asks for one to eight pages and gets them, cleaned and never to be run,
    right behind the last ones, or it gives the last ones back. What it asked for is one
    piece that grows and shrinks at its end, so no address is ever said, and a program cannot
    name its stack, its file, a shared page, another's page, the middle of one or one page
    twice. Chosen over a program that says where (as in seL4), where all of that can be said
    and must be refused; over a kernel that looks for a free place (as Linux does), which is
    the long search decision 313 did away with; and over never using a place twice, where
    there is none left after a minute. In the last three a petal can also need a page table
    for every page, and giving all of them back would take 5.6 minutes and not 13 seconds.
    The price: a page in the middle goes back only with all behind it, which costs nobody
    anything while a limit is a promise. It gets all it asked for or nothing, its page tables
    counted. Eight pages follow from the bound: with two tables ten searches and ten pages
    cleared, the work of 26,415 looks in 4 GiB, where a tick may do 32,768; measured 0.2 ms,
    the longest 0.26 (once 0.64 beside other tests), usually 2 to 7 microseconds. When pages
    go back while their petal runs, the processor may still know the way to them and through
    their page tables. On a nearly full machine such a table was a page the petal could write
    one call later, which would have been all of memory. So the processor is made to forget
    everything before the call ends, by one write to CR3. Then the call cleans the pages, in the
    petal's own time: eight take 5 to 6 microseconds instead of 1.3. Chosen over leaving that to the
    kernel's cleaner, as it was until a review the same day: a petal with 15 pages at most
    could keep every page of 1 GiB dirty for as long as it lived, nobody paid for the cleaning, and
    a secret of another that had ended was gone after 396 ticks and not after 1. Tested as in
    decision 310: 512,721 states of tiny machines with the two calls, also at the borders of page
    tables and at the end of a petal's part, 1.1 million random steps more, the worst call on
    purpose, 58 planted mistakes (209 in all), hostile programs beside one that finds primes in the
    memory it gets. The review found no fault that a program can reach, and two that show only when
    the kernel's own memory is damaged: call 10 could take the kernel's part out of the tables in
    use, so that the machine would have started again in silence, and call 9 went through tables
    that were not the petal's. Both are mended, and 16 of its 44 planted mistakes that no test had
    noticed are planted now. A slice of giving back can do more than 8 looks too much, 24
    (corrected in the tests; the bound of a tick holds). Not hidden: how long a call for memory takes
    tells whether clean pages are left. Not there yet: a memory manager in the program, which
    text, lists and maps need.

320. TinyASR may be used (30 Dec 2026; docs/speech.md). Its code and its weights are under
    Apache 2.0 since 29 Dec 2026, GPL-3.0-or-later before. AIOS pins the weights at revision
    0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239; the first revision holds the same bytes under
    the old licence. Its library is still not copied, translated or linked.
321. Wide matrix products: four rows and eight columns at a time, over strips of 112 columns
    (30 Dec 2026; in_strips in compiler/src/tensor.rs). An encoder multiplies by matrices of
    thousands of columns, which fell out of the cache between two rows. Strips of 256 were
    slower than none, since their rows all want the same places in the cache. Three times as
    fast on ARM64 (4 to 12 thousand million products a second on one thread); each sum is
    still added in the same order, so no bit changes (a test in tensor.rs, f32 and 8-bit).
    take, permute, transpose, concat, exp, log, abs, relu and softmax of f32 no longer pass
    through a tagged copy of 16 bytes a value. All models gain, not only speech.
322. Speech to text is the published Zipformer, and refuses what it does not know (30 Dec
    2026; aios/ai/speech.nn, docs/speech.md). TinyASR adds a language to choose and other
    parts, and its settings and tensor names could not be read from where this was written.
    Options: guess them, wait, or build what is published and check every tensor's name and
    sizes on loading. The last: a nearly right model writes wrong words without a sign. So no
    published pack runs yet. The Fourier transform is a matrix, for every frame at once with
    the window and pre-emphasis in it: 256 pitches of 400 samples are too few for a fast one
    to matter, and nothing new is needed in the language. Recordings are cut at the quietest
    tenth of a second before 20 s, and the decoder goes on where it was. Kernels of
    convolutions stay f32 when the rest is in 8 bits.
323. aios-listen hears a recording in a petal made for it alone (30 Dec 2026;
    tests/attack/fuzz_speech.py). A copy of the recording and of the model goes to a box in
    memory, which is the petal's home and goes when the command ends; a box that a killed
    command left goes at the next start. Without a memory file system it refuses, so that the
    recording never reaches a disk. The model is copied (its size in memory, for the time
    being) because a petal cannot be shown a folder read-only: that would change aios-petal,
    which is in the image the founder tests on 4 January. Found on the way: killing a petal's
    unshare does not end the program in it. The kernel forgets --kill-child when the petal
    changes its user. aios-listen ends the petal's process 1 itself; aios-petal and whoever
    stops petals should do the same after 4 January.
324. No download command for speech models yet (30 Dec 2026). It would fetch 265 MB that the
    engine then refuses. The hashes and the revision to pin are in docs/speech.md.
330. Sound drivers: the distribution's, loaded only where there is a sound device (30 Dec 2026,
    agent P; the founder asked for sound, so that a voice model can listen; docs/sound.md).
    aios/image/sound-modules names Intel HD Audio with its chips and USB audio, from the same
    pinned package; aios-sound-on loads them beside the start when the computer has an audio
    device on PCI or USB, and again when aios-play or aios-record is typed, for a headset
    plugged in later. Without a sound device the same drivers as before are loaded, no others
    (tested), and the start takes 0.02 s longer in the emulator, for 1.8 MB more to unpack.
    Two options no emulator would have asked for: `snd-hda-core gpu_bind=0`, because Linux's
    sound driver on Intel laptops since about 2013 otherwise waits for a graphics driver that
    AIOS does not have and never finds its card; and `snd-intel-dspcfg dsp_driver=1`, the plain driver
    also where Linux would leave the card to the one that needs Intel's firmware. So the
    loudspeaker and the headset work without firmware, and the digital built-in microphones of
    newer laptops do not. That firmware (9 MB packed, under Intel's own licence, not free
    software) is proposed in docs/sound.md, not taken.
331. aios-play and aios-record are one small Rust program, aios-sound, beside aios-confine: the
    kernel's own interface, no ALSA library, no crates. Nunn cannot make ioctl calls, build a
    sound from numbers, or write bytes to a file, and the change of the sampling rate is
    needed as the sound comes in; so it is all in one place instead of half here and half
    there. Records 16 kHz, mono, 16-bit (agreed for the voice model), whatever the card gives.
    Volume: three quarters of the range of the card's main volume; a card without one gets
    quieter samples. Three quarters is a guess that a real laptop has to confirm.
332. The microphone's guard, aios-mic (aios/lotus/aios-mic.nn). No petal has /dev/snd. An app asks
    through a socket the owner gave its petal; the kernel names the app; the owner's yes at the
    console is for one listening of at most 300 s. Root at the console is the owner here, as
    for the Data Gate; the five Owner Gates are for changes that last. Chosen over letting a
    petal have the device for a while: a file once open stays open, and no time limit could
    take it back. The guard passes the sound on itself, so it can stop. It runs from its source
    (nunnc run), 2 MB less in the image than a native program. An app that is told no
    waits ten minutes, one that goes away while asking or gets no answer half a minute.
333. The sign and the microphone are one program, so neither can go on without the other. The
    top line of the screen being looked at, in the screen's own memory (/dev/vcsa), ten times a
    second. It is looked at before it is drawn again: covered most of the time for about 1.5 s,
    or graphics over the text, and the microphone closes. That was not enough: an app could turn all
    colours black some 300 times a second, and the sign was in none of eight pictures of the
    screen. So the terminal's output is held (TCXONC) but for 0.015 s of each tick; programs
    wait and lose nothing, and the sign was in seven of eight. aios-confine now refuses a petal
    that call, and every call of linux/kd.h and linux/vt.h: before, an app started from the
    owner's console could freeze his screen with one of them, microphone or not. If aios-sound
    itself is killed with SIGKILL just then, the screen stays held until the microphone is used
    again on it or another screen is taken (Alt+F2). To do when AIOS has a desktop: a sign there.
334. Nothing of this is on main before the founder's laptop test of 4 January 2027, not even the
    parts that do not change the image by themselves: every push to compiler/, aios/ or tools/ on
    main builds a new image, and his tested one (run 52243111070) must stay the newest.
    Changed the same evening: he has downloaded that image and asked for the new work and a new
    image, so sound came to main on 31 Dec 2026, after its checks passed together with speech.
335. busybox in the image has no `flock`, so aios-gates (the console prompt of the Owner Gates, decision
    152) could never open there: it failed closed. Found on the way; the image now takes
    util-linux's flock.
336. A petal goes on when only its aios-petal is killed (SIGKILL): the kernel forgets
    unshare's --kill-child when the app's uid is set. Found on the way, not changed here. The microphone does
    not depend on it: it closes by the clock and with `aios-mic stop`.
340. Matrix products with the widest vectors the processor has (31 Dec 2026, agent Q;
    compiler/src/simd.rs). Until now SSE2 for a matrix times a vector and what the compiler
    made of plain loops for the rest. Now one set of kernels for SSE2, AVX, AVX-512 and NEON,
    f32 and f64, chosen while the program runs from what the processor says it has (std::arch,
    no new dependency); ordinary Rust where there are none (i686, armv7, RISC-V). AVX, not
    AVX2: only decimal arithmetic is needed, so processors from 2011 on gain too. A register
    holds sums of different results, never parts of one, and every product and every sum is
    rounded on its own, so the answers have the same bits on every processor, as decision 21
    promises. (The bits inside a NaN are not promised, as before.) b goes through in panels of
    three registers and 256 rows that stay in the first cache; this replaces the strips of
    decision 321. 1024 x 1024 f32 on one thread: 0.092 s before, 0.028 now, numpy 0.0135.
    unsafe is inside small functions that first check the lengths of what they are given. Tests in simd.rs and tensor.rs compare every width the machine has with the
    plain sums, on all sizes near the edges of the blocks, with NaN, infinities, -0.0 and
    subnormal numbers. **Open, for the founder: fused multiply-add.** numpy uses it: one
    instruction for a product and its sum, where Nunn needs two, so on a processor with
    AVX-512 numpy can be at most twice as fast, and is nearly that (docs/benchmarks.md; with
    it in Nunn's own kernel: 79 instead of 45 thousand million products a second on one
    thread; with AVX2 numpy gains 1.45 times from it). It rounds once instead of twice: answers would
    be a little nearer the truth, but other bits than today's, and on processors without it
    (before about 2013) either other bits than elsewhere or many times slower. Kept: the same
    bits everywhere.
341. Weights in 8 and 4 bits times a few columns are read straight from where they are stored
    (31 Dec 2026; `stored` in simd.rs). They were made f32 a stretch at a time first, or, in 4
    bits, one by one. Now sixteen bytes of each of 4, 8 or 16 rows are turned in registers and
    put in the top of 32-bit integers: 2^24 (or 2^28) times too large, which is exact, with a
    scale that much smaller, which is exact too, so each value is rounded as q x scale is. A
    row whose scale is below 1e-28 goes the old way. The next rows are asked for in advance
    (prefetch), since weights come from memory, not from the cache: this
    alone gave 1.8 times the speed. The language model answers 3 times as fast in 8 bits
    (docs/benchmarks.md).
342. The threads of a product stay for the next one (31 Dec 2026; in_parallel in tensor.rs).
    A model makes hundreds of products a token, and starting a thread took as long as a small
    product, so the second core gained nothing when answering. A thread looks for work for
    some 20 to 50 microseconds, then sleeps. Also, t[i] = row, `+ - * /` with a row that
    repeats, softmax and zeros of f32 and f64 no longer pass through tagged copies or lists of
    positions. The same bits.
343. A while loop has no limit (31 Dec 2026; the founder's yes to open proposal 00 of decision
    230). It was stopped after 10 million passes, interpreted and compiled, to help beginners
    with endless loops; but a compiled loop gets there in hundredths of a second, so it ended
    right programs, and every pass paid for the counting. Taken out of the interpreter, the IR
    (`loopguard`), the IR machine, the five code generators and their twins in selfhost/. A
    loop without end ends with Ctrl-C, at once and without a message, status 130. No test had
    expected the old mistake (a unit test in ssa.rs saw only the counter; it looks at a
    function's own variables now); tests/compare_loops.py is new: 10,000,019 passes and three loops
    without end, interpreted, by nunnc run and native on all five processors. Who relied on the
    limit: the random program generators make loops that end, but their runners had no time limit
    and have one now (compare_opt, compare_closures, compare_tasks); devtools/checks.nn could
    have looked for a missing bracket for ever and now stops at the program's end. Two programs
    were wrong because of it: aios-ai and aios-gate serve in a `while true`, so either would have
    stopped with a mistake after 10 million turns (a day or so of waiting for the service).
    Three of the 209 mistakes planted in the kernel's code make loops without end, which only
    the old limit had noticed: its tests now count what the code looks at and stop, with
    "FAILED", after 2^33 looks while the test itself looked at nothing (kernel/tests/count.s).
    Petals keep their own limits on processor time and wall time; kernel programs are cut off by
    the clock. Not done: `nunn test` waits for a test that never ends, until Ctrl-C.

350. The lock screen on the USB image (1 Jan 2027; tracker row 49). aios/image/aios-boot-lock
    runs from /init before any shell and before the owner's kept files are copied, on the
    stick only (`aios.stick=`). First start: the owner chooses a PIN and types it twice; no
    PIN is built in. Later starts: aios-lock (decision 110). The state (Argon2id tag, wrong
    tries, wait) is in lock/pins on the stick, writable only while it is written, and saved
    before the answer is given, so waits survive a restart. A damaged state unlocks nothing.
    The way out of a forgotten PIN is to write the stick again. Ways round it that were
    closed: editing a line or GRUB's prompt (superusers with no password, menu lines
    --unrestricted), systemd-boot's editor (editor no), Alt+SysRq (off), keys typed on
    another screen meanwhile (no shell is started there until the PIN), the third menu line
    (it now mounts the stick for the PIN too). Said plainly: this is a keyboard lock, not
    encryption. Whoever has the stick, or can change the firmware's start, reads the kept
    files or removes the state. A write-protected stick keeps the count of wrong PINs only
    until switched off; without the stick the PIN is for that start only. Not done: a duress
    PIN in the image (there is no key to destroy there), locking again while running, a lock
    for the images without a stick (QEMU's, the signed Secure Boot one).
    tests/attack/fuzz_boot_lock.py; tests/check_image.py lock.
