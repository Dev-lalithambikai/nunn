# What the memory code costs, counted: the linker sends its looks at a page's byte
# (hw_peek8), its looks at a word (hw_peek64; hw_zeros has many), its writes (hw_poke8,
# hw_poke64) and its clearings of whole pages (hw_fill) through here (--wrap in
# tests/fast.sh). The kernel's code itself stays the same.
    .text
    .macro counted name, place
    .globl __wrap_hw_\name
__wrap_hw_\name:
    incq \place(%rip)
    jmp __real_hw_\name
    .endm
    counted peek8, looks
    counted peek64, words
    counted poke8, writes
    counted poke64, writes
    .globl __wrap_hw_zeros                      # (address, words)
__wrap_hw_zeros:
    addq %rsi, words(%rip)
    jmp __real_hw_zeros
    .globl __wrap_hw_fill
__wrap_hw_fill:
    movq %rdx, %rax
    shrq $12, %rax
    addq %rax, cleared(%rip)
    jmp __real_hw_fill
# and which page tables are used is remembered: a program may not say it to the processor. A test
# that has a function forgets() is asked just then what is in them.
    .globl __wrap_hw_use_tables
    .weak nunn_forgets
__wrap_hw_use_tables:
    movq %rdi, tables(%rip)
    movabsq $nunn_forgets, %rax
    testq %rax, %rax
    jz 1f
    jmp *%rax
1:  ret
    .macro read name
    .globl hw_\name
hw_\name:
    movq \name(%rip), %rax
    ret
    .endm
    read looks
    read words
    read writes
    read cleared
    read tables
    .bss
    .p2align 3
looks: .skip 8
words: .skip 8
writes: .skip 8
cleared: .skip 8
tables: .skip 8
    .section .note.GNU-stack,"",@progbits
