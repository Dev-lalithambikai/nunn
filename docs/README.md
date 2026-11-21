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
