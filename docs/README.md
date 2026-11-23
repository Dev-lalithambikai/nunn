# Design notes

- Language specification v0.1: https://claude.ai/artifact/KeXVe9BtsTTAHRaqPYwui5
- Progress tracker: https://claude.ai/artifact/QJFBJtodH4ouq9fmDB3SXX

Key decisions so far:
1. Build a new language rather than adopt an existing one, for full independence.
2. Bootstrap path: Python interpreter (design) -> Rust compiler -> self-hosting Ganit compiler.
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
11. Text, images and audio: PNG and WAV are read and written by Ganit's own code
    (zlib only), checked pixel for pixel against Pillow; Pillow is optional, for JPEG and
    other formats. Images and audio are immutable values; durations and rates carry units.
