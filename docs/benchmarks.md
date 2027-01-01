# Nunn, Rust and Python: where Nunn stands

Measured numbers only, made by `tests/bench/run.py`. Before any time is taken, every
program must give the same answer (the check it passed is named under each table). Each
program runs alone, the programs take turns, and each figure is the median with the
smallest and largest in brackets.

To run it again (nothing else running on the machine; about 10 minutes a test):

    cd compiler && cargo build --release && cd ..
    python3 tests/bench/run.py --rounds 9 [--only matmul] [--model SmolLM2-135M-Instruct]

## f16 and integer products: 1 Jan 2027

Decision 344. One ARM64 virtual machine (Cortex-A78, 2 cores seen, Linux), one thread, 1024 by 1024,
seconds per product. "Before" is the code of main (commit `930271c8`). Nunn: mean of 4 products after
one that warms up, 3 runs, middle one. numpy 2.5.3: one run only.

| Type | Nunn before | Nunn after | numpy |
| --- | --- | --- | --- |
| f16 | 5.31 | 0.149 | 2.75 |
| i64 | 8.32 | 0.577 | 4.23 |
| f32 (not changed) | 0.108 | 0.109 | 0.053 |
| f64 (not changed) | 0.218 | 0.220 | 0.134 |

On the same machine `tests/bench/run.py --rounds 5 --only matmul` gave, for f32 with one thread,
numpy 0.043 and Nunn 0.087 (the matrices and the run differ from the table above): numpy is 2.0
times faster. Not measured on x86-64 today, nor on a real laptop.

---

## Latest run: 31 Dec 2026

**Measured on 31 Dec 2026, 13:42 to 14:16 IST**, with `python3 tests/bench/run.py --rounds 9 --only m`
(the scripts of 25 Dec, unchanged), after decisions 340 to 343: products with the widest vectors the
processor has. "Before" is commit `186b52f5` (the code of main on 30 Dec), run with the same scripts on the
same machine right after, 9 rounds too. Before any time is taken, every program gave the same answer: the
products within 1.3e-6 of the one in f64, the 64 tokens the same as numpy's (those in 8 bits the same
as numpy's with the same 8-bit weights). Before and after give the same tokens.

| | |
| --- | --- |
| Machine | a virtual machine (Firecracker) in the cloud: Intel Xeon 2.10 GHz with AVX-512, 2 cores seen, 7.8 GB; Linux 6.18.44 |
| Others | numpy 2.5.3 with OpenBLAS 0.3.34 (SkylakeX kernels), Python 3.13.18; rustc 1.100.1, as below |

The language model is again the stand-in (the shape of SmolLM2-135M-Instruct, random weights), not the real one.
Medians, smallest and largest in brackets.

### Matrix product, f32, seconds

| Program | 1024 by 1024 | 1000 by 1000 |
| --- | --- | --- |
| numpy, 1 thread | 0.0135 (0.0132-0.0165) | 0.0123 (0.0121-0.0131) |
| Rust, 1 thread | 0.1647 (0.1580-0.1708) | 0.1499 (0.1470-0.1584) |
| Rust for this processor, 1 thread | 0.1449 (0.1317-0.1538) | 0.1364 (0.1300-0.1393) |
| Nunn before, 1 thread | 0.0923 (0.0885-0.1244) | 0.0827 (0.0808-0.0848) |
| **Nunn, 1 thread** | **0.0277 (0.0269-0.0291)** | **0.0267 (0.0251-0.0275)** |
| numpy, 2 threads | 0.0071 (0.0066-0.0099) | 0.0067 (0.0063-0.0069) |
| Rust, 2 threads | 0.0851 (0.0796-0.0894) | 0.0796 (0.0740-0.0844) |
| Rust for this processor, 2 threads | 0.0753 (0.0714-0.0816) | 0.0709 (0.0668-0.0791) |
| Nunn before, 2 threads | 0.0553 (0.0494-0.0796) | 0.0503 (0.0445-0.0609) |
| **Nunn, 2 threads** | **0.0174 (0.0170-0.0193)** | **0.0160 (0.0157-0.0164)** |

3.3 times as fast as before, 5.9 times as fast as plain Rust. **Nunn still loses to numpy**, by 2.1 times with one
thread and 2.4 with two; the goal was 1.5. What is left is nearly all one thing: numpy's fused
multiply-add does a product and its sum in one instruction, which rounds differently (decision 340). Two
instructions where numpy has one: at best twice as slow with AVX-512.
That holds for this processor, which adds and multiplies in the same two units. One of the project's CI
machines did 121 thousand million products a second in Nunn's kernel (46 here); numpy was not timed there.

On processors with less, played on the same machine (OpenBLAS told which processor to work for, Nunn held to a
width; one thread, 1024 by 1024, medians of 5, so only a guide to what such a computer does):

| Vectors | numpy | Nunn |
| --- | --- | --- |
| SSE2 only (before 2011) | 0.098 | 0.090 |
| AVX (2011 on) | 0.039 | 0.046 |
| AVX2 and fused multiply-add (2013 on) | 0.027 | 0.046 (uses AVX) |
| AVX-512 | 0.014 | 0.028 |

### The language model: 128 tokens read, 64 answered

| Program | Reading, tokens/s | Answering, tokens/s | First token, s | Start-up, s | Peak memory, MB |
| --- | --- | --- | --- | --- | --- |
| numpy with a KV cache, 1 thread | 412 (387-430) | 21.5 (17.6-22.4) | 0.31 | 0.53 | 819 |
| Rust, 1 thread | 85 (60-87) | 13.6 (11.8-14.3) | 1.51 | 0.36 | 773 |
| Rust for this processor, 1 thread | 103 (83-108) | 20.0 (14.9-21.3) | 1.25 | 0.33 | 773 |
| Nunn before, f32, 1 thread | 49 (28-60) | 9.7 (7.4-10.4) | 2.61 | 0.45 | 542 |
| **Nunn, f32, 1 thread** | **135 (125-142)** | **17.3 (15.0-18.5)** | 0.95 | 0.39 | 543 |
| Nunn before, 8-bit weights, 1 thread | 56 (44-59) | 13.9 (12.8-15.4) | 2.28 | 1.95 | 159 |
| **Nunn, 8-bit weights, 1 thread** | **133 (82-139)** | **41.4 (28.4-45.4)** | 0.97 | 1.88 | 159 |
| numpy with a KV cache, 2 threads | 640 (524-652) | 32.5 (28.2-33.9) | 0.20 | 0.53 | 819 |
| Rust, 2 threads | 126 (110-146) | 18.3 (16.9-19.5) | 1.02 | 0.35 | 773 |
| Rust for this processor, 2 threads | 162 (140-173) | 25.7 (23.9-26.2) | 0.79 | 0.31 | 773 |
| Nunn before, f32, 2 threads | 59 (51-61) | 11.5 (9.4-12.5) | 2.18 | 0.44 | 544 |
| **Nunn, f32, 2 threads** | **161 (137-169)** | **26.3 (22.2-27.0)** | 0.79 | 0.39 | 543 |
| Nunn before, 8-bit weights, 2 threads | 57 (49-63) | 14.3 (13.4-15.1) | 2.24 | 1.86 | 161 |
| **Nunn, 8-bit weights, 2 threads** | **156 (130-169)** | **52.8 (41.1-60.7)** | 0.82 | 1.85 | 159 |

- **Answering**, which people wait for: 1.8 times as fast as before in f32 (2.3 with two threads), 3.0 times in 8
  bits (3.7 with two). In f32 numpy is still 1.2 times faster; memory is the limit there, 538 MB read for
  every token. In 8 bits (other arithmetic, a quarter of the memory) Nunn answers faster than numpy does in f32.
- **Reading the question: Nunn still loses**, 3.1 times slower than numpy with one thread and 4.0 with two (before:
  8.5 with one). It is now faster than plain Rust and Rust for this processor. The products take
  about half of the time; the rest is the attention, worked out a head and a token at a time in llama.nn.
- With only SSE2 (medians of 3): 14.6 tokens a second in f32 and 24.3 in 8 bits with one thread, 20.3 and
  30.9 with two. With AVX: 18.2, 35.3, 24.8 and 48.3.

After this run one thing changed: for one column AVX-512 takes 16 rows side by side, not 32, since rows a
power of two apart (2,048 numbers, as in Llama 3.2 1B) then pushed each other out of the first cache. That is
1.4 times as fast there, and 19 tokens a second instead of 17.3 for the f32 model above (3 runs, not 9).

ARM64 was measured in the project's CI only (`cargo test --release speeds -- --ignored --nocapture`): 10 to 12
thousand million products a second on one thread, f32.

---

## Earlier run: 28 Dec 2026

**Measured on 28 Dec 2026, 08:04 IST**, with `python3 tests/bench/run.py --rounds 9 --out results.json`
(the same scripts as on 25 Dec, unchanged). Nunn: commit `8f3cdde`, a clean tree, `nunnc build`
with no options. Before any time is taken, every program gave the same answer as the others: the
matrix products each within 1.3e-6 of the product in f64; the language model's 64 tokens the same
as numpy's for every f32 program; the everyday programs the same text, or within 1e-9.

| | |
| --- | --- |
| Machine | a virtual machine (Firecracker) in the cloud: Intel Xeon 2.60 GHz, 2 cores seen, 7.8 GB RAM; Linux 6.18.44, x86-64, glibc 2.39; load about 1.0 before the run |
| Python | 3.13.18 (Clang build), numpy 2.5.3 with its own OpenBLAS 0.3.34 (SkylakeX kernels) |
| Rust | rustc 1.100.1; plain safe Rust with `-C opt-level=3`, no crates; "for this processor" adds `-C target-cpu=native` |
| Nunn | `nunnc build`, default options |

**The real SmolLM2-135M-Instruct was not used.** The sandbox cannot reach huggingface.co (the proxy
refuses it, 403), and no copy of the model is on the machine. The language-model test therefore uses
a stand-in with exactly the shape and file format of that model (30 layers, 576 wide, 49,152 tokens,
bf16 file) and random weights. The arithmetic is the same, so the speeds should carry over; the text
means nothing. The prompt is 128 random token ids and the answer is 64 tokens, always the likeliest.
Run `--model FOLDER` with the real files to repeat it with the real prompt text.

Each figure is the median of 9 runs, with the smallest and largest in brackets. The machine is shared
and noisy, and it is not the 25 Dec machine (a 2.30 GHz Xeon then), so compare the two dates with
care: on this run plain Rust and numpy matched 25 Dec, and Nunn's product was about 1.4 times faster.
Differences below about 1.3 times are not meaningful here.

### 1. Matrix product, 1024 by 1024 f32

Two square matrices of random f32 numbers. Each run is the mean of ten products after one that warms
up. Seconds per product.

| Program | Seconds | Billion operations a second |
| --- | --- | --- |
| numpy, 1 thread | 0.0189 (0.0187-0.0201) | 113.4 |
| Rust, 1 thread | 0.1761 (0.1711-0.1877) | 12.2 |
| Rust for this processor, 1 thread | 0.1534 (0.1511-0.1717) | 14.0 |
| Nunn, 1 thread | 0.5559 (0.5349-0.5906) | 3.9 |
| numpy, 2 threads | 0.0182 (0.0179-0.0184) | 118.0 |
| Rust, 2 threads | 0.1072 (0.0970-0.1236) | 20.0 |
| Rust for this processor, 2 threads | 0.0914 (0.0832-0.0994) | 23.5 |
| Nunn, 2 threads | 0.2925 (0.2403-0.3815) | 7.3 |

**Nunn loses, clearly.** With one thread it is 29 times slower than numpy and 3.2 times slower than
plain Rust (3.6 times the Rust built for this processor). With two threads it is 16 times slower than
numpy and 2.7 times slower than plain Rust (3.2 times the Rust built for this processor). Nunn gains
1.9 times from its second thread; plain Rust gains 1.6 times. numpy did not gain at all from a second
thread at this size: the two vCPUs may share one physical core (the same was suspected on 25 Dec).

The causes found on 25 Dec (the product walks down the columns of B, and uses 4 numbers at a time
where numpy uses 16, with a fixed order of rounding) were not measured again today; see the 25 Dec
section below.

### 2. A small language model: SmolLM2-135M-Instruct shape, random weights

128 prompt token ids, 64 new tokens, the likeliest token each time (greedy). Every f32 program gave the
same 64 tokens as numpy. Peak memory is the largest the process reached (RSS). Start-up is loading the
model. Tokens per second: reading is the 128 prompt tokens, answering is the 63 that follow the first.

| Program | Reading, tokens/s | Answering, tokens/s | First token, s | Start-up, s | Peak memory, MB |
| --- | --- | --- | --- | --- | --- |
| numpy with a KV cache, 1 thread | 306 (271-318) | 19.4 (18.3-21.0) | 0.42 (0.40-0.47) | 0.51 (0.46-0.53) | 819 |
| Rust, 1 thread | 60 (58-62) | 15.7 (14.5-17.5) | 2.13 (2.06-2.20) | 0.41 (0.39-0.44) | 773 |
| Rust for this processor, 1 thread | 79 (76-80) | 19.2 (17.3-19.6) | 1.63 (1.60-1.68) | 0.41 (0.39-0.45) | 773 |
| Nunn, f32, 1 thread | 34 (31-35) | 9.6 (7.3-11.1) | 3.80 (3.63-4.19) | 0.45 (0.42-0.78) | 547 |
| numpy with a KV cache, 2 threads | 331 (284-500) | 24.0 (18.3-32.3) | 0.39 (0.26-0.45) | 0.54 (0.48-0.58) | 819 |
| Rust, 2 threads | 78 (67-93) | 18.4 (16.7-20.1) | 1.63 (1.37-1.90) | 0.42 (0.38-0.47) | 773 |
| Rust for this processor, 2 threads | 109 (95-124) | 20.2 (19.3-21.6) | 1.18 (1.04-1.35) | 0.41 (0.38-0.43) | 773 |
| Nunn, f32, 2 threads | 42 (36-47) | 11.3 (10.3-13.2) | 3.05 (2.74-3.53) | 0.45 (0.42-0.48) | 548 |

Also run, not the same arithmetic: Nunn with 8-bit weights, 1 thread 34 (29-36) reading and 10.7
(9.9-11.3) answering tokens a second, 163 MB; 2 threads 41 (34-47) and 12.2 (11.5-14.0), 164 MB. Its
tokens equal numpy's with the same 8-bit weights, and part from the f32 model's after 4 tokens. The
project's own numpy checker (it works out the whole text again for every token) ran at 0.96 tokens a
second answering; it is not a speed test.

- **Reading the question: Nunn loses.** With one thread 9 times slower than numpy and 1.8 times slower
  than plain Rust; with two, 7.9 and 1.9 times. For 128 tokens: about 3.8 seconds of waiting instead of
  0.4 with numpy.
- **Answering: Nunn loses by less.** 2.0 times slower than numpy with one thread (2.1 with two), and 1.6
  times slower than plain Rust with one thread (2.0 times slower than Rust built for this processor
  with one thread, and 1.8 times with two).
- **Memory: Nunn uses the least.** 547 MB against 773 for Rust and 819 for numpy, which hold the file and
  an f32 copy at once. 163 MB in 8 bits (other arithmetic).

### 3. Tokens per second and peak memory

These are the tokens-per-second and peak-memory (RSS) figures of section 2, one thread and two threads.
Peak memory was the same in every run of each program (within 1 MB), so the median is the figure.
Reading is the 128 prompt tokens divided by the time to the first answer token; answering is the 63
tokens after it divided by the time they took; both are timed inside each program, and start-up (loading
the model) is outside both. The figures are medians of the 9 runs.

### Everyday programs (also in the same run, one thread)

| Test | Python | Rust | Rust, this processor | Nunn |
| --- | --- | --- | --- | --- |
| hello world, milliseconds | 16.1 (15.4-27.9) | 1.9 (1.6-2.4) | | 1.9 (1.6-3.1) |
| five bodies, 200,000 steps, seconds | 0.95 (0.93-0.97) | 0.017 (0.016-0.020) | 0.019 (0.018-0.021) | 0.31 (0.30-0.34) |
| 20 million steps of one falling body, seconds | 1.75 (1.69-1.98) | 0.40 (0.39-0.40) | 0.38 (0.38-0.40) | 0.78 (0.77-0.81) |
| ten commonest of a million words, seconds | 0.30 (0.28-0.33), 33 MB; with collections.Counter 0.24 (0.23-0.39), 79 MB | 0.070 (0.066-0.072) | 0.071 (0.067-0.074) | 0.56 (0.54-0.59), 41 MB |

The answers agreed (the same text; within 1e-9 for the numeric ones). Nunn beats Python on start-up and
on the numeric loops, and loses on the word count and the matrix product. These are not the subject of
this run; see the 25 Dec section for why.

---

## Earlier run: 25 Dec 2026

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

## 3. A small language model

**Not the real SmolLM2-135M-Instruct.** The machine's network settings do not allow
huggingface.co (refused with 403), so a stand-in was used: exactly the shape and file
format of that model (30 layers, 576 wide, 49,152 tokens, bf16 file) with random weights.
The arithmetic is the same amount, so speed and memory should carry over; the text it
writes means nothing. The real one is `--model FOLDER` away.

The same 128 token ids as the question and 64 tokens answered, always the likeliest; 5
runs. The f32 programs all gave the same 64 tokens. Start-up is loading the model.

| Program | Reading, tokens/s | Answering, tokens/s | First token, s | Start-up, s | Peak memory, MB |
| --- | --- | --- | --- | --- | --- |
| numpy with a KV cache, 1 thread | 378 (375-421) | 17.0 (12.9-22.2) | 0.34 (0.30-0.34) | 0.39 (0.36-0.41) | 819 |
| Rust, 1 thread | 75 (63-103) | 17.3 (15.4-17.7) | 1.71 (1.24-2.03) | 0.37 (0.31-0.41) | 773 |
| Rust for this processor, 1 thread | 108 (102-124) | 16.3 (14.8-19.0) | 1.18 (1.03-1.25) | 0.32 (0.30-0.41) | 773 |
| Nunn, f32, 1 thread | 39 (28-45) | 10.0 (8.9-14.1) | 3.29 (2.82-4.52) | 0.43 (0.36-0.47) | 547 |
| Nunn, 8-bit weights (not the same arithmetic), 1 thread | 47 (33-50) | 10.6 (9.6-12.7) | 2.72 (2.54-3.88) | 1.58 (1.40-1.63) | 163 |
| numpy with a KV cache, 2 threads | 515 (457-523) | 25.5 (23.1-31.8) | 0.25 (0.24-0.28) | 0.50 (0.42-0.55) | 819 |
| Rust, 2 threads | 113 (110-115) | 20.5 (19.7-21.2) | 1.14 (1.12-1.17) | 0.34 (0.31-0.38) | 773 |
| Rust for this processor, 2 threads | 142 (133-145) | 18.9 (17.4-19.2) | 0.90 (0.88-0.96) | 0.36 (0.33-0.37) | 773 |
| Nunn, f32, 2 threads | 46 (41-50) | 11.5 (10.9-12.3) | 2.76 (2.56-3.13) | 0.36 (0.32-0.41) | 549 |
| Nunn, 8-bit weights (not the same arithmetic), 2 threads | 51 (44-51) | 13.8 (12.9-15.6) | 2.52 (2.51-2.91) | 1.54 (1.47-1.61) | 164 |
| the project's numpy model, 2 threads | 145 (125-152) | 0.9 (0.9-1.0) | 0.88 (0.84-1.03) | 0.46 (0.42-0.49) | 819 |

The 8-bit lines are **other arithmetic**, not a comparison: their tokens equal numpy's with
the same 8-bit weights, and part from the f32 model's after 4 tokens (with random weights
that says nothing about quality). "The project's numpy model" is the checker the tests
use; it works out the whole text again for every token and was never meant to be fast.

- **Reading the question: Nunn loses badly.** 9.7 times slower than numpy with one thread,
  11 times with two; 1.9 and 2.4 times slower than plain Rust. For a question of 128 tokens
  that is 2.8 to 3.3 seconds of waiting instead of 0.3.
- **Answering: Nunn loses by less.** 1.7 times slower than numpy with one thread, 2.2 with two;
  1.7 and 1.8 times slower than plain Rust.
- **Memory: Nunn wins.** 547 MB against 773 for Rust and 819 for numpy, both of which hold the
  file and its f32 copy at once. In 8 bits 163 MB.
- **Start-up: about equal** in f32. In 8 bits Nunn takes 1.5 seconds, because it rounds
  the weights each time it starts.
- **8 bits are hardly faster than f32** (6 to 20%): on this machine they save memory, not time.
- **A second thread helps Nunn little** (15 to 20%; numpy gains 36 to 50%).

Why (samples, one thread, f32): when reading, 59% of the time is `rows_times`, the function
of test 1 with the same column walk; the rest is spread over copying, turning matrices
and converting numbers one at a time. When answering, about 80% is `simd::dot4`, which takes
4 numbers at a time and turns every four rows in registers as it goes. Nunn also starts new
threads for each product; what that costs was not measured.

`ideas.rs` on the largest product of the model (49,152 rows by a vector, one thread, the
same bits as the plain loop):

| | Nunn today | rows laid out in panels | the same, built for this processor |
| --- | --- | --- | --- |
| f32 | 23.3 ms at best | 9.5 ms (9.1-9.8) | 8.3 ms (7.8-8.6) |
| 8 bits | 17.9 ms at best | 18.0 ms (17.3-18.5) | 6.9 ms (6.2-7.9) |

## The three changes that would help Nunn most

The first figures are measured above; what they would do for a whole program is worked out
from the share of time, not measured.

1. **Lay the matrices out in panels before multiplying** (`rows_times` and `dot4` in
   compiler/src/tensor.rs). Same bits, no new promise to break. Measured in Rust: 12 times
   faster at 1024 by 1024, 2.5 times on the model's largest f32 product. For the
   language model that would make reading at best about 2 times and answering about 1.9
   times faster: answering level with numpy on one thread, reading still 4 to 5 times behind.
2. **Keep a list of numbers as plain numbers**, not boxed values, when the compiler can
   see that all are f64 (or int). This is Nunn's worst result (3.2 times slower than
   Python, 200 times slower than Rust). The loop of test 2 without lists, already compiled
   to plain numbers, is 2.3 times slower than Rust; that is about what to hope for.
3. **Ask the processor at start what it can do** and use 8 or 16 numbers at a time (AVX2,
   AVX-512) instead of 4. On top of the panels: another 1.9 times for the matrix product,
   and 2.6 times for 8-bit weights, which gain nothing from panels alone. Without joined
   multiply-and-add the bits stay the same.

## What this does not show

- The real SmolLM2-135M-Instruct (see test 3), and any larger model.
- A laptop, a phone or an ARM processor; more than 2 cores; a graphics card.
- PyTorch, llama.cpp or Rust crates, which people doing AI work would really use. They
  were left out on purpose (no dependencies beyond numpy); expect them to be at least as fast
  as the numpy here.
