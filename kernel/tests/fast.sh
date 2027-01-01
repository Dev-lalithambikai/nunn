#!/bin/sh
# Runs tests/NAME.nn with the kernel's memory code as a Linux program: the same machine
# code as in the kernel, on real memory, hundreds of times faster than tests/core.sh.
#   sh kernel/tests/fast.sh          # every test
#   sh kernel/tests/fast.sh cost cost_calls    # what things cost, measured; nothing in it can fail
set -eu
cd "$(dirname "$0")/.."
nunnc=${NUNNC:-../compiler/target/release/nunnc}
m=x86-64
mkdir -p out
for f in tests/linux tests/count $m/cpu $m/runtime; do cc -c $f.s -o "out/fast_$(basename $f).o"; done
for name in ${*:-trap above bytes finding promises damage limit cleaning search heap ticks states asking steps petals secrets lives_on}; do
    help="tests/model.nn tests/calls.nn tests/heaps.nn tests/slices.nn tests/rules.nn"
    count="out/fast_count.o --wrap=hw_peek8 --wrap=hw_peek64 --wrap=hw_zeros --wrap=hw_poke8 --wrap=hw_poke64 --wrap=hw_fill --wrap=hw_use_tables"
    way_in=
    case $name in
    states | asking) help="$help tests/seen.nn tests/explore.nn" ;;
    petals) help="core/tasks.nn core/devices.nn core/ends.nn core/messages.nn core/disk.nn $m/ata.nn core/gate.nn $help tests/lives.nn" ;;
    secrets | ticks | lives_on) help="core/tasks.nn core/devices.nn core/ends.nn $help tests/gib.nn" ;;
    cost | cost_calls) help="core/tasks.nn core/devices.nn core/ends.nn" count=--wrap=hw_use_tables ;;
    trap)                                       # with the kernel's own trap.s and all it calls
        help="$m/places.nn core/tasks.nn core/devices.nn core/ends.nn core/messages.nn $m/keyboard.nn $m/screen.nn core/disk.nn $m/ata.nn $m/machine.nn core/gate.nn tests/model.nn"
        mkdir -p out/none
        for p in hello attack talk primes; do : > "out/none/$p.elf"; done
        cc -c -Wa,-Iout/none $m/trap.s -o out/fast_way_in.o
        cc -c tests/trap.s -o out/fast_trap.o
        way_in="--wrap=hw_out8 -z muldefs out/fast_trap.o out/fast_way_in.o" ;;     # linux.s and count.s come first
    esac
    cat $m/cpu.nn $m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn core/heap.nn core/program.nn tests/whole.nn $help "tests/$name.nn" > "out/$name.nn"
    "$nunnc" check "out/$name.nn" > /dev/null
    "$nunnc" asm "out/$name.nn" > "out/$name.linux.s"
    python3 bare.py < "out/$name.linux.s" > "out/$name.s"
    cc -c "out/$name.s" -o "out/$name.o"
    ld -nostdlib -static -z max-page-size=4096 -z noexecstack -T $m/program.ld -o "out/$name" \
        "out/$name.o" --wrap=hw_let_in $count out/fast_linux.o out/fast_cpu.o out/fast_runtime.o $way_in
    "out/$name"
done
