# The start and end of a program that runs in a petal, and its way to print: a line is
# collected and leaves through the gate (core/gate.nn: 3 = write a line, 2 = end).
    .text
    .globl _start, putc, stop
_start:
    call gn_f0
    xorl %edi, %edi
    jmp end
stop:
    movl $1, %edi
end:
    movl $2, %eax
    int $0x80
    ud2
putc:
    movq line_length(%rip), %rcx
    leaq line(%rip), %rdx
    cmpl $'\n', %edi
    je 1f
    movb %dil, (%rdx, %rcx)
    incq %rcx
    movq %rcx, line_length(%rip)
    cmpq $256, %rcx
    jb 2f
1:  movq %rdx, %rdi
    movq %rcx, %rsi
    movq $0, line_length(%rip)
    movl $3, %eax
    int $0x80
2:  ret
    .bss
    .p2align 3
line_length: .skip 8
line: .skip 256
    .section .note.GNU-stack,"",@progbits
