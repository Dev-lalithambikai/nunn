# A hostile program file: 960 bytes that ask for 16 parts of 16 MiB of memory, each across a
# border of a GiB, so that each needs as many page tables as it can. With its stack it would
# take 65,732 pages, 257 MiB. There is no code in it: the loader must refuse it at the limit
# the petal is started with. Read by x86-64/trap.s and tests/linux.s.
    .set FIRST, 0x8000000000 + 0x80000000 - 0x800000 + 4096     # 2 GiB - 8 MiB + 4 KiB into its part
    .section .rodata
    .p2align 4
greedy_program:
    .long 0x464C457F, 0x00010102, 0, 0          # an ELF file of 64 bits, little-endian
    .word 2, 62                                 # a program with fixed addresses, for x86-64
    .long 1
    .quad FIRST, 64, 0                          # its start, its headers, no sections
    .long 0
    .word 64, 56, 16, 0, 0, 0                   # 16 headers of 56 bytes
    .set n, 0
    .rept 16
    .long 1                                     # to be loaded; the first may run, the
    .if n == 0                                  # others be changed
    .long 5
    .else
    .long 6
    .endif
    .quad 0, FIRST + n * 0x80000000, 0, 0       # nothing of it is in the file,
    .quad 0x1000000, 4096                       # 16 MiB of it in memory
    .set n, n + 1
    .endr
greedy_program_end:
    .text
