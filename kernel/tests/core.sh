#!/bin/sh
# The parts of the kernel that are not tied to the processor, tested as an ordinary
# compiled program with memory that is a map (sim.nn).
set -eu
cd "$(dirname "$0")/.."
mkdir -p out
cat tests/sim.nn x86-64/tables.nn core/pages.nn core/spaces.nn core/program.nn tests/core_test.nn > out/core_test.nn
"${NUNNC:-../compiler/target/release/nunnc}" build out/core_test.nn -o out/core_test
out/core_test
