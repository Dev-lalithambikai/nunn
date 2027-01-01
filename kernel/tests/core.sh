#!/bin/sh
# The parts of the kernel that give the processor no orders, tested as ordinary compiled
# programs with memory that is a map (sim.nn).
#   sh kernel/tests/core.sh               # every test
#   sh kernel/tests/core.sh tasks_test    # one of them
set -eu
cd "$(dirname "$0")/.."
mkdir -p out
m=x86-64
for name in ${*:-core_test loader_test tasks_test ends_test messages_test gate_test multiboot_test devices_test screen_test disk_test}; do
    case $name in                               # the Nunn files read before tests/NAME.nn
    core_test) files="$m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn tests/whole.nn" ;;
    loader_test) files="$m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn core/program.nn tests/whole.nn" ;;
    tasks_test | ends_test) files="core/tasks.nn core/devices.nn core/ends.nn tests/clock.nn" ;;
    messages_test) files="core/tasks.nn core/devices.nn core/ends.nn core/messages.nn tests/clock.nn" ;;
    gate_test) files="core/tasks.nn core/devices.nn core/ends.nn core/messages.nn $m/tables.nn core/disk.nn core/gate.nn tests/clock.nn" ;;
    devices_test) files="core/tasks.nn core/devices.nn core/ends.nn core/messages.nn $m/tables.nn core/disk.nn core/gate.nn $m/keyboard.nn tests/clock.nn" ;;
    screen_test) files="$m/screen.nn" ;;
    disk_test) files="$m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn tests/whole.nn core/devices.nn core/disk.nn $m/ata.nn" ;;
    multiboot_test) files="$m/tables.nn core/pages.nn core/blocks.nn $m/multiboot.nn" ;;
    esac
    cat tests/sim.nn $files "tests/$name.nn" > "out/$name.nn"
    "${NUNNC:-../compiler/target/release/nunnc}" build "out/$name.nn" -o "out/$name"
    said="out/$name.txt" status=0
    "out/$name" > "$said" || status=$?
    cat "$said"
    [ $status = 0 ] || exit $status
    # in these two the memory of petal 1 is damaged, twice: the kernel must say whose it is
    case $name in ends_test | gate_test)
        [ "$(grep -c '^kernel: the memory of task 1 was damaged$' "$said")" = 2 ] || { echo "FAILED: whose memory was damaged"; exit 1; } ;;
    esac
done
