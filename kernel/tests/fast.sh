#!/bin/sh
# Runs tests/NAME.nn with the kernel's memory code as a Linux program: the same machine
# code as in the kernel, on real memory, hundreds of times faster than tests/core.sh.
#   sh kernel/tests/fast.sh cost
set -eu
cd "$(dirname "$0")/.."
name=$1
m=x86-64
mkdir -p out
cat $m/cpu.nn $m/tables.nn core/pages.nn core/spaces.nn core/program.nn "tests/$name.nn" > "out/$name.nn"
nunnc=${NUNNC:-../compiler/target/release/nunnc}
"$nunnc" check "out/$name.nn" > /dev/null
"$nunnc" asm "out/$name.nn" > "out/$name.linux.s"
python3 bare.py < "out/$name.linux.s" > "out/$name.s"
cc -c "out/$name.s" -o "out/$name.o"
for f in tests/linux $m/cpu $m/runtime; do cc -c $f.s -o "out/fast_$(basename $f).o"; done
ld -nostdlib -static -z max-page-size=4096 -z noexecstack -T $m/program.ld -o "out/$name" \
    "out/$name.o" out/fast_linux.o out/fast_cpu.o out/fast_runtime.o
"out/$name"
