#!/bin/sh
# Builds the kernel for the QEMU emulator: kernel/out/kernel.elf.
# Needs nunnc (cd compiler && cargo build --release) and an x86-64 cc and binutils.
set -eu
cd "$(dirname "$0")"
nunnc=${NUNNC:-../compiler/target/release/nunnc}
m=x86-64
mkdir -p out
bare() { # out/NAME.o from the Nunn files given, read as one program
    name=$1; shift
    cat "$@" > "out/$name.nn"
    "$nunnc" check "out/$name.nn" > /dev/null
    "$nunnc" asm "out/$name.nn" > "out/$name.linux.s"
    python3 bare.py < "out/$name.linux.s" > "out/$name.s"
    cc -c "out/$name.s" -o "out/$name.o"
}
for f in boot trap cpu runtime program; do
    # trap.s takes the programs in as they are (.incbin), so it waits for them
    [ $f = trap ] || cc -c $m/$f.s -o out/$f.o
done
link() { ld -nostdlib -static -z max-page-size=4096 -z noexecstack "$@"; }
for p in hello attack talk primes; do
    bare $p $m/cpu.nn programs/$p.nn
    link -T $m/program.ld -s -o out/$p.elf out/$p.o out/program.o out/cpu.o out/runtime.o
done
cc -c -Wa,-Iout $m/trap.s -o out/trap.o
bare kernel $m/cpu.nn $m/places.nn $m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn core/heap.nn core/program.nn $m/multiboot.nn \
    core/tasks.nn core/ends.nn core/messages.nn core/devices.nn $m/keyboard.nn $m/screen.nn core/disk.nn $m/ata.nn $m/machine.nn core/gate.nn core/main.nn core/trials.nn
link -T $m/kernel.ld -o out/kernel64.elf out/boot.o out/kernel.o out/trap.o out/cpu.o out/runtime.o
# the loader takes 32-bit files only; the code in it is the same
objcopy -O elf32-i386 out/kernel64.elf out/kernel.elf
