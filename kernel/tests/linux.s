# Runs the kernel's own memory code, the same machine code, as a Linux program at full
# speed (tests/fast.sh): memory from 1 MiB to 4 GiB is asked of Linux at exactly those
# addresses, so an address means the same as in the kernel.
    .text
    .globl _start, putc, stop
_start:
    movl $9, %eax                               # mmap(1 MiB, 4 GiB - 1 MiB,
    movl $0x100000, %edi
    movl $0xFFF00000, %esi
    movl $3, %edx                               #   read and write,
    movl $0x104022, %r10d                       #   private, anonymous, no reserve, exactly there)
    movq $-1, %r8
    xorl %r9d, %r9d
    syscall
    cmpq $0x100000, %rax
    jne stop
    call gn_f0
    xorl %edi, %edi
    jmp end
stop:
    movl $1, %edi
end:
    movl $231, %eax                             # exit_group
    syscall
    ud2
putc:
    pushq %rdi
    movl $1, %eax                               # write(1, the byte, 1)
    movl $1, %edi
    movq %rsp, %rsi
    movl $1, %edx
    syscall
    popq %rdi
    ret
    .section .note.GNU-stack,"",@progbits
