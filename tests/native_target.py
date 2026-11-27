"""Which machine native test programs are built for, shared by the compare_*.py scripts.

GANIT_TARGET is passed to `ganitc build --target`, and GANIT_EXEC says how to run that
machine's programs here (for example `qemu-riscv64`). Both empty: this machine.
"""
import os

TARGET = os.environ.get("GANIT_TARGET")
BUILD = ["--target", TARGET] if TARGET else []
EXEC = os.environ.get("GANIT_EXEC", "").split()
