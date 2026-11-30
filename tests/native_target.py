"""Which machine native test programs are built for, shared by the compare_*.py scripts.

NUNN_TARGET is passed to `nunnc build --target`, and NUNN_EXEC says how to run that
machine's programs here (for example `qemu-riscv64`). Both empty: this machine.
"""
import os

TARGET = os.environ.get("NUNN_TARGET")
BUILD = ["--target", TARGET] if TARGET else []
EXEC = os.environ.get("NUNN_EXEC", "").split()
