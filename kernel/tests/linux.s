# Runs the kernel's own memory code, the same machine code, as a Linux program at full
# speed (tests/fast.sh): memory from 64 KiB to 4 GiB is asked of Linux at exactly those
# addresses, so an address means the same as in the kernel.
    .text
    .globl _start, putc, stop, hw_stop, hw_next, hw_same, hw_mix, hw_count, hw_stacks, hw_boot_stack
_start:
    movl $9, %eax                               # mmap(64 KiB, 4 GiB - 64 KiB,
    movl $0x10000, %edi
    movl $0xFFFF0000, %esi
    movl $3, %edx                               #   read and write,
    movl $0x104022, %r10d                       #   private, anonymous, no reserve, exactly there)
    movq $-1, %r8
    xorl %r9d, %r9d
    syscall
    cmpq $0x10000, %rax
    jne stop
    call gn_f0
    xorl %edi, %edi
    jmp end
    .globl __wrap_hw_let_in                     # the loader lets the clock tick: a program may not,
    .weak nunn_tick_comes                       # so here the test's tick_comes() is called, if it
__wrap_hw_let_in:                               # has one
    movabsq $nunn_tick_comes, %rax
    testq %rax, %rax
    jz 1f
    jmp *%rax
1:  ret
    .weak __wrap_hw_use_tables                  # nor may it change the tables: count.s remembers which it
__wrap_hw_use_tables:                           # should be, and where nothing is counted this does nothing
    ret
hw_stacks:                                      # room for the tasks' stacks (tasks.nn); the kernel's
hw_boot_stack:                                  # own has the first place here
    movl $0x8400000, %eax
    ret
hw_stop:                                        # a test failed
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

# Whole pages at once, for the tests' own checks. Each says that the test is still there (count.s).
    .comm alone, 8
hw_next:                                        # (page, i) -> its first word that is not 0,
    movq %rsi, %rax                             # from word i on; 512: there is none
    movq $0, alone(%rip)
1:  cmpq $512, %rax
    jae 3f
    testb $7, %al                               # eight zeros at once where they are
    jnz 2f
    movdqu (%rdi, %rax, 8), %xmm0
    movdqu 16(%rdi, %rax, 8), %xmm1
    movdqu 32(%rdi, %rax, 8), %xmm2
    movdqu 48(%rdi, %rax, 8), %xmm3
    por %xmm2, %xmm0
    por %xmm3, %xmm1
    por %xmm1, %xmm0
    pxor %xmm1, %xmm1
    pcmpeqb %xmm1, %xmm0
    pmovmskb %xmm0, %ecx
    cmpl $0xFFFF, %ecx
    jne 2f
    addq $8, %rax
    jmp 1b
2:  cmpq $0, (%rdi, %rax, 8)
    jne 3f
    incq %rax
    jmp 1b
3:  ret
hw_count:                                       # (at, words, value) -> how many of them are it
    movq $0, alone(%rip)
    xorl %eax, %eax
1:  xorl %ecx, %ecx
    cmpq %rdx, (%rdi)
    sete %cl
    addq %rcx, %rax
    addq $8, %rdi
    decq %rsi
    jnz 1b
    ret
hw_same:                                        # (a, b, bytes, a multiple of 8) -> the same?
    movq $0, alone(%rip)
    movq %rdx, %rcx
    shrq $3, %rcx
    xorl %eax, %eax                             # and equal, should there be nothing to compare
    repe cmpsq
    sete %al
    ret
hw_mix:                                         # (at, words, seed) -> one number made of them
    movabsq $0x9E3779B97F4A7C15, %rcx
    movq %rdx, %rax
1:  xorq (%rdi), %rax                           # each word can be told from the result and the
    imulq %rcx, %rax                            # others, so two that differ in one never meet
    movq %rax, %rdx
    shrq $29, %rdx
    xorq %rdx, %rax
    addq $8, %rdi
    decq %rsi
    jnz 1b
    ret

# The hostile file of 960 bytes that wants 257 MiB, the same bytes as in the kernel.
    .globl hw_greedy
hw_greedy:
    leaq greedy_program(%rip), %rax
    ret
    .include "programs/greedy.s"
    .section .note.GNU-stack,"",@progbits
