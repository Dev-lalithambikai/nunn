# Nunn, Rust and Python: where Nunn stands

Measured numbers only, made by `tests/bench/run.py`. Before any time is taken, every
program must give the same answer (the check it passed is named under each table). Each
program runs alone, the programs take turns, and each figure is the median with the
smallest and largest in brackets.

To run it again (nothing else running on the machine; about 10 minutes a test):

    cd compiler && cargo build --release && cd ..
    python3 tests/bench/run.py --rounds 9 [--only matmul] [--model SmolLM2-135M-Instruct]

**Measured on 25 Dec 2026.** Nunn: commit `1fe57cc`, `nunnc build` with no options (it has
none for speed).

| | |
| --- | --- |
| Machine | a virtual machine in the cloud (Firecracker): Intel Xeon 2.30 GHz (model 167, AVX-512, AMX), 2 cores seen, 7.8 GB |
| System | Linux 6.18.44, x86-64, glibc 2.39 |
| Python | 3.13.18, optimised build, numpy 2.5.3 from PyPI with its own OpenBLAS 0.3.34 (AVX-512 kernels) |
| Rust | 1.100.1, `-C opt-level=3`; "for this processor" adds `-C target-cpu=native`. Plain safe Rust, no crates |

The machine is shared with others we cannot see, and it shows: single runs move by up to
70%. With two threads the same numpy product takes either about 8 or about 14 ms from one
start to the next, with both cores busy; probably our two "cores" are sometimes the two
halves of one real core (we cannot see which). So differences below about 1.3 times mean
nothing here. A laptop or a phone will give other numbers.

## 1. The matrix product

Two square matrices of random f32 numbers; the mean of ten products after one to warm up;
9 runs. Every answer is within 1.3e-6 of the product in f64.

| Program | 1024 by 1024, ms | billion operations a second | 1000 by 1000, ms | billion operations a second |
| --- | --- | --- | --- | --- |
| numpy, 1 thread | 16.4 (14.2-22.3) | 131.2 | 14.7 (13.2-19.8) | 136.1 |
| Rust, 1 thread | 174.6 (158.5-199.3) | 12.3 | 165.9 (148.3-201.8) | 12.1 |
| Rust for this processor, 1 thread | 164.3 (148.6-199.1) | 13.1 | 148.1 (139.0-158.3) | 13.5 |
| Nunn, 1 thread | 805.4 (725.5-1363.4) | 2.7 | 330.2 (288.1-476.7) | 6.1 |
| numpy, 2 threads | 11.0 (7.7-14.9) | 195.8 | 10.6 (10.2-13.3) | 188.7 |
| Rust, 2 threads | 108.8 (101.8-121.3) | 19.7 | 108.9 (100.6-119.2) | 18.4 |
| Rust for this processor, 2 threads | 97.7 (89.0-125.4) | 22.0 | 92.3 (84.3-99.7) | 21.7 |
| Nunn, 2 threads | 370.9 (271.6-411.4) | 5.8 | 203.9 (188.6-245.8) | 9.8 |

**Nunn loses, clearly.** At 1024: 49 times slower than numpy with one thread and 34 times
with two; 4.6 and 3.4 times slower than plain Rust. At 1000: 22 and 19 times slower than
numpy; 2.0 and 1.9 times slower than plain Rust. The Rust here is three simple loops, not
a tuned library; Rust programmers who need speed would use a crate, and we did not.

Why (samples of the running program, `tests/bench/samples.c`): 98 to 99% of the time is in one
function, `rows_times` in compiler/src/tensor.rs, so nothing else matters. Three causes:

- **It walks down B's columns** through the whole matrix, 8 numbers wide, and touches new
  memory at every step. At 1024 the steps are exactly 4096 bytes, so they all fall on the
  same few places of the cache and push each other out: 1000 by 1000, almost the same
  work, takes 2.4 times less. Sizes of this kind (512, 1024, 2048, 4096) are the usual
  ones in AI. numpy first copies B into panels that are read straight through.
- **It uses 4 numbers at a time** (SSE, what every x86-64 processor has); numpy looks at
  the processor and uses 16 (AVX-512).
- **It adds in a fixed order and rounds every step**, so that the answer has the same bits
  on every machine and for any number of threads. numpy does not promise that, and joins
  multiply and add in one step. This is a choice, and it costs speed; but the next lines
  show that most of the loss is not due to it.

`tests/bench/ideas.rs` tries the cure in plain Rust, one thread, 1024 by 1024, **with
exactly the bits of the plain loop**: B in panels takes 71 ms (71-98), and 38 ms (37-46) when built
for this processor. Nunn's own product took 854 ms at best in the same minutes. So Nunn
can be about 12 times faster here without giving up its promise, 20 times if it also
looks at the processor. numpy would still be ahead, by about 2 times.

## 2. Everyday programs

One thread, the whole program from start to end; 9 runs (hello: 20). The same method in
each language: textbook code, nothing tuned. Answers: the same text for hello and the
words; within 1e-9 for the two numeric ones. "Under 19 MB" is the smallest the measuring
program can see.

| Test | Program | Time, ms | Peak memory, MB |
| --- | --- | --- | --- |
| hello world (start-up) | Python | 10.7 (10.3-17.3) | under 19 |
| hello world (start-up) | Rust | 1.2 (1.1-1.8) | under 19 |
| hello world (start-up) | Nunn | 1.3 (1.2-1.7) | under 19 |
| five bodies, 200,000 steps, numbers in lists | Python | 915 (610-1111) | under 19 |
| five bodies, 200,000 steps, numbers in lists | Rust | 15 (11-17) | under 19 |
| five bodies, 200,000 steps, numbers in lists | Rust for this processor | 17 (13-18) | under 19 |
| five bodies, 200,000 steps, numbers in lists | Nunn | 2926 (2161-3465) | under 19 |
| one falling body, 20 million steps, plain numbers | Python | 1577 (1213-2082) | under 19 |
| one falling body, 20 million steps, plain numbers | Rust | 302 (293-354) | under 19 |
| one falling body, 20 million steps, plain numbers | Rust for this processor | 308 (291-354) | under 19 |
| one falling body, 20 million steps, plain numbers | Nunn | 694 (600-778) | under 19 |
| ten commonest of a million words | Python | 189 (172-275) | 33 |
| ten commonest of a million words | Python, collections.Counter | 167 (148-229) | 80 |
| ten commonest of a million words | Rust | 45 (44-70) | under 19 |
| ten commonest of a million words | Rust for this processor | 46 (44-69) | under 19 |
| ten commonest of a million words | Nunn | 487 (412-616) | 41 |

- **Start-up: Nunn wins against Python** (8.5 times faster) and equals Rust.
- **Plain numbers: Nunn beats Python** (2.3 times faster), and is 2.3 times slower than
  Rust. All the time is in the compiled loop itself: nunnc writes most values to memory and
  reads them back at once, checks every root and division, and does little to tidy
  the result; Rust's compiler keeps them in registers.
- **Words: Nunn loses to both.** 2.6 times slower than Python, 11 times slower than Rust.
  About a quarter of the time is copying and memory requests (in the C library), a
  quarter finding words in the map, the rest general-purpose steps on boxed values. It
  uses 41 MB; Python 33 (80 with Counter).
- **Numbers in lists: Nunn's worst result. 3.2 times slower than Python and about 200 times
  slower than Rust.** The compiler does not know that a list holds only f64, so every
  number in it is a boxed value. Each `x[i] * y` becomes calls into the runtime
  (`gn_v_index`, `gn_v_binop`, `gn_v_drop`) that look up what kind of value it is and
  even prepare the operator's name as text: under 3% of the time is in the program's own
  code. Writing the types on the names inside the loop (`let dx: f64 = ...`) does not
  help. Any simulation, grid or signal written with lists and loops meets this.
