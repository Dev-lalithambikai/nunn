#!/bin/sh
# tools/bootstrap.sh - the self-hosting check: the Nunn compiler written in Nunn
# (selfhost/nunnc.nn) compiles itself, and the compiler it makes compiles itself again
# to the same program, byte for byte.
#
#   stage 1: nunnc (Rust) builds selfhost/nunnc.nn                -> stage1
#   stage 2: stage1 compiles selfhost/nunnc.nn to assembly         -> stage2.s -> stage2
#   stage 3: stage2 compiles selfhost/nunnc.nn to assembly again   -> stage3.s -> stage3
#   checks:  stage2.s = stage3.s = `nunnc asm` (the Rust compiler's output, optimised),
#            and the stage2 and stage3 programs are identical files.
#
# Usage: sh tools/bootstrap.sh [work folder]     (x86-64 Linux; needs cc and cargo)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:-$(mktemp -d)}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
NUNNC="$ROOT/compiler/target/release/nunnc"
RT="$ROOT/compiler/target/release/libnunn_rt.a"
SRC="$ROOT/selfhost/nunnc.nn"
(cd "$ROOT/compiler" && cargo build --release -q)

# assemble and link in a fixed place under fixed names, so the same assembly always gives
# the same program (the C compiler records its input file names)
link() {   # link <assembly> <program>
    dir="$WORK/link"
    rm -rf "$dir"
    mkdir -p "$dir"
    cp "$1" "$dir/program.s"
    cp "$ROOT/compiler/runtime/nunn_rt.c" "$dir/nunn_rt.c"
    (cd "$dir" && cc -c program.s -o program.o && cc -O2 -c nunn_rt.c -o nunn_rt.o &&
        cc -O2 -o program program.o nunn_rt.o "$RT" -lm -lpthread -ldl)
    mv "$dir/program" "$2"
}

seconds() { date +%s; }

echo "stage 1: nunnc (Rust) builds the Nunn compiler"
"$NUNNC" build "$SRC" -o "$WORK/stage1"
"$NUNNC" asm "$SRC" > "$WORK/rust.s"
NUNN_NO_OPT=1 "$NUNNC" asm "$SRC" > "$WORK/rust-noopt.s"

t=$(seconds)
echo "stage 2: the Nunn compiler (built by Rust) compiles itself"
"$WORK/stage1" asm "$SRC" "$WORK/stage2.s"
link "$WORK/stage2.s" "$WORK/stage2"
echo "         $(( $(seconds) - t )) s, $(wc -l < "$WORK/stage2.s") lines of assembly"

t=$(seconds)
echo "stage 3: the Nunn compiler (built by itself) compiles itself"
"$WORK/stage2" asm "$SRC" "$WORK/stage3.s"
link "$WORK/stage3.s" "$WORK/stage3"
echo "         $(( $(seconds) - t )) s"

cmp "$WORK/stage2.s" "$WORK/rust.s" || { echo "FAIL: stage 2 assembly differs from the Rust compiler's"; exit 1; }
cmp "$WORK/stage2.s" "$WORK/stage3.s" || { echo "FAIL: stage 3 assembly differs from stage 2"; exit 1; }
cmp "$WORK/stage2" "$WORK/stage3" || { echo "FAIL: the stage 2 and stage 3 programs differ"; exit 1; }
echo "ok: stage2.s = stage3.s = nunnc's assembly, and stage2 = stage3 ($(sha256sum < "$WORK/stage2" | cut -c1-16)...)"
"$WORK/stage3" asm "$SRC" "$WORK/noopt.s" --no-opt
cmp "$WORK/noopt.s" "$WORK/rust-noopt.s" || { echo "FAIL: with --no-opt, the assembly differs from NUNN_NO_OPT=1 nunnc"; exit 1; }
echo "ok: with the optimiser off too, the assembly is nunnc's"
# and for ARM64: the self-built compiler writes the Rust compiler's ARM64 assembly of itself
"$WORK/stage3" asm "$SRC" "$WORK/arm64.s" --target arm64
"$NUNNC" asm "$SRC" --target arm64 > "$WORK/rust-arm64.s"
cmp "$WORK/arm64.s" "$WORK/rust-arm64.s" || { echo "FAIL: the ARM64 assembly differs from nunnc --target arm64"; exit 1; }
echo "ok: the self-built compiler's ARM64 assembly of itself is nunnc's ($(wc -l < "$WORK/arm64.s") lines)"
# and for every other target the Rust compiler has: the self-built compiler writes the
# same assembly of itself
for t in riscv64 i686 armv7; do
    "$WORK/stage3" asm "$SRC" "$WORK/$t.s" --target $t
    "$NUNNC" asm "$SRC" --target $t > "$WORK/rust-$t.s"
    cmp "$WORK/$t.s" "$WORK/rust-$t.s" || { echo "FAIL: the $t assembly differs from nunnc --target $t"; exit 1; }
    echo "ok: the self-built compiler's $t assembly of itself is nunnc's ($(wc -l < "$WORK/$t.s") lines)"
done

# the self-built compiler still compiles other programs correctly
for p in examples/hello.nn examples/physics.nn; do
    "$WORK/stage3" asm "$ROOT/$p" "$WORK/p.s"
    link "$WORK/p.s" "$WORK/p"
    want=$(python3 "$ROOT/interpreter/nunn.py" "$ROOT/$p" 2>&1 || true)
    got=$("$WORK/p" 2>&1 || true)
    [ "$want" = "$got" ] || { echo "FAIL: $p built by stage 3 prints something else than the interpreter"; exit 1; }
done
echo "ok: programs built by stage 3 print what the interpreter prints"
