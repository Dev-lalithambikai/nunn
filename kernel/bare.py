"""Makes `nunnc asm` output fit for a machine with no operating system.

    nunnc asm program.nn | python3 kernel/bare.py > program.s

nunnc's code for whole numbers and true/false is plain machine code; only the names it
calls assume the Linux runtime. Three changes, nothing else:
- a function whose name starts with hw_ is a processor instruction from x86-64/cpu.s: its
  Nunn body (there for the checker) becomes a jump to it;
- every Nunn function also gets its own name (nunn_trap), so assembly can call it;
- results are no longer copied to xmm0 too: the kernel must not touch those registers,
  which belong to programs.
"""
import re
import sys


def bare(asm):
    text, data = asm.split("\n    .data\n", 1)
    out, head = [], ""
    for part in re.split(r"(?m)(?=^    \.globl gn_f\d+$)", text):
        m = re.match(r"    \.globl (gn_f\d+)\n\1:  # (\S+)\n", part)
        if not m:
            head += part
            continue
        label, name = m.groups()
        if name.startswith("hw_"):
            part = "%s    jmp %s\n" % (m[0], name)
        out.append("    .globl %s\n" % label)
        if re.fullmatch(r"[A-Za-z_]\w*", name, re.A):
            out.append("    .globl nunn_%s\nnunn_%s:\n" % (name, name))
        part = part.replace(m[0], label + ":\n").replace("    movq %rax, %xmm0\n", "")
        out.append(part)
    result = head + "".join(out) + "\n    .data\n" + data
    if "%xmm" in result:
        sys.exit("bare.py: decimals cannot be used here (the code touches an xmm register)")
    return result


if __name__ == "__main__":
    sys.stdout.write(bare(sys.stdin.read()))
