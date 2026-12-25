#!/bin/sh
# The parts of the kernel that give the processor no orders, tested as ordinary compiled
# programs with memory that is a map (sim.nn).
set -eu
cd "$(dirname "$0")/.."
mkdir -p out
try() { # NAME, the Nunn files read before tests/NAME.nn
    name=$1; shift
    cat tests/sim.nn "$@" "tests/$name.nn" > "out/$name.nn"
    "${NUNNC:-../compiler/target/release/nunnc}" build "out/$name.nn" -o "out/$name"
    "out/$name"
}
try core_test x86-64/tables.nn core/pages.nn core/spaces.nn
try loader_test x86-64/tables.nn core/pages.nn core/spaces.nn core/program.nn
try tasks_test core/tasks.nn tests/clock.nn
try messages_test core/tasks.nn core/messages.nn tests/clock.nn
try multiboot_test x86-64/tables.nn core/pages.nn x86-64/multiboot.nn
