#!/bin/sh
# The parts of the kernel that give the processor no orders, tested as ordinary compiled
# programs with memory that is a map (sim.nn).
#   sh kernel/tests/core.sh               # every test
#   sh kernel/tests/core.sh tasks_test    # one of them
set -eu
cd "$(dirname "$0")/.."
mkdir -p out
m=x86-64
for name in ${*:-core_test loader_test tasks_test ends_test messages_test gate_test multiboot_test}; do
    case $name in                               # the Nunn files read before tests/NAME.nn
    core_test) files="$m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn tests/whole.nn" ;;
    loader_test) files="$m/tables.nn core/pages.nn core/blocks.nn core/spaces.nn core/program.nn tests/whole.nn" ;;
    tasks_test | ends_test) files="core/tasks.nn core/ends.nn tests/clock.nn" ;;
    messages_test) files="core/tasks.nn core/ends.nn core/messages.nn tests/clock.nn" ;;
    gate_test) files="core/tasks.nn core/ends.nn core/messages.nn core/gate.nn tests/clock.nn" ;;
    multiboot_test) files="$m/tables.nn core/pages.nn core/blocks.nn $m/multiboot.nn" ;;
    esac
    cat tests/sim.nn $files "tests/$name.nn" > "out/$name.nn"
    "${NUNNC:-../compiler/target/release/nunnc}" build "out/$name.nn" -o "out/$name"
    "out/$name"
done
