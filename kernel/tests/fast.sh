#!/bin/sh
# Runs tests/NAME.nn with the kernel's memory code as a Linux program: the same machine
# code as in the kernel, on real memory, hundreds of times faster than tests/core.sh.
#   sh kernel/tests/fast.sh          # every test
#   sh kernel/tests/fast.sh cost     # what things cost, measured; nothing in it can fail
set -eu
cd "$(dirname "$0")/.."
nunnc=${NUNNC:-../compiler/target/release/nunnc}
m=x86-64
mkdir -p out
for f in tests/linux tests/count $m/cpu $m/runtime; do cc -c $f.s -o "out/fast_$(basename $f).o"; done
for name in ${*:-bytes promises damage limit cleaning states steps petals secrets}; do
    help="tests/model.nn tests/calls.nn tests/rules.nn"
    count="out/fast_count.o --wrap=hw_peek8 --wrap=hw_peek64 --wrap=hw_fill --wrap=hw_use_tables"
    case $name in petals | secrets) help="core/tasks.nn $help" ;; esac
    [ "$name" != cost ] || help= count=
    cat $m/cpu.nn $m/tables.nn core/pages.nn core/spaces.nn core/program.nn $help "tests/$name.nn" > "out/$name.nn"
    "$nunnc" check "out/$name.nn" > /dev/null
    "$nunnc" asm "out/$name.nn" > "out/$name.linux.s"
    python3 bare.py < "out/$name.linux.s" > "out/$name.s"
    cc -c "out/$name.s" -o "out/$name.o"
    ld -nostdlib -static -z max-page-size=4096 -z noexecstack -T $m/program.ld -o "out/$name" \
        "out/$name.o" $count out/fast_linux.o out/fast_cpu.o out/fast_runtime.o
    "out/$name"
done
