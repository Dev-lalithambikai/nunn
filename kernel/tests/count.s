# What the memory code costs, counted: the linker sends its looks at a page's byte
# (hw_peek8), its looks at a word (hw_peek64) and its clearings of a whole page (hw_fill)
# through here (--wrap in tests/fast.sh). The kernel's code itself stays the same.
    .text
    .macro counted name, place
    .globl __wrap_hw_\name
__wrap_hw_\name:
    incq \place(%rip)
    jmp __real_hw_\name
    .endm
    counted peek8, looks
    counted peek64, words
    .globl __wrap_hw_fill
__wrap_hw_fill:
    cmpq $4096, %rdx
    jne 1f
    incq cleared(%rip)
1:  jmp __real_hw_fill
    .macro read name
    .globl hw_\name
hw_\name:
    movq \name(%rip), %rax
    ret
    .endm
    read looks
    read words
    read cleared
    .bss
    .p2align 3
looks: .skip 8
words: .skip 8
cleared: .skip 8
    .section .note.GNU-stack,"",@progbits
