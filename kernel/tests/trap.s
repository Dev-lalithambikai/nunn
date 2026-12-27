# What the processor does around a trap, for tests/trap.nn: the kernel's own x86-64/trap.s runs
# as a Linux program (tests/fast.sh). Source: Intel SDM volume 3, 6.14 (interrupts in 64-bit mode).
    .text
    .globl hw_interrupt, hw_ask, hw_plain_flags, hw_flags_inside, hw_let_in_code, hw_use_tables_code, __wrap_hw_out8
    .macro each_register does                   # with a number of its own for each
    .set n, 1000
    .irp r, rax, rbx, rcx, rdx, rsi, rdi, rbp, r8, r9, r10, r11, r12, r13, r14, r15
    .set n, n + 1
    \does \r
    .endr
    .endm
    .macro give r
    movq $n, %\r
    .endm
    .macro compare r
    cmpq $n, %\r
    je 2f
    incq changed(%rip)
2:
    .endm
hw_interrupt:                                   # (stub) -> how many of 15 registers a program finds
    .irp r, rbx, rbp, r12, r13, r14, r15        # changed after it was interrupted there
    pushq %\r
    .endr
    movq %rdi, stub(%rip)
    movq $0, changed(%rip)
    movq %rsp, %rax                             # the stack is the one in the task state segment,
    pushfq                                      # and SS, RSP, RFLAGS, CS and RIP are on it
    popq %rcx
    movq tss+4(%rip), %rsp
    movl %ss, %edx
    pushq %rdx
    pushq %rax
    pushq %rcx
    movl %cs, %edx
    pushq %rdx
    leaq 1f(%rip), %rdx
    pushq %rdx
    each_register give
    jmp *stub(%rip)
1:  each_register compare                       # iretq of trap.s comes back here
    movq changed(%rip), %rax
    .irp r, r15, r14, r13, r12, rbp, rbx
    popq %\r
    .endr
    ret
hw_ask:                                         # (number, a, b) -> what the gate answers: what int $0x80
    movq %rdi, %rax                             # does in a program, by the same way in and out
    movq %rsi, %rdi
    movq %rdx, %rsi
    movq %rsp, %rcx
    pushfq
    popq %rdx
    movq tss+4(%rip), %rsp
    pushq $0x2B                                 # Linux's own selector for a program's stack
    pushq %rcx
    pushq %rdx
    pushq $0x33                                 # and code
    leaq 1f(%rip), %rcx
    pushq %rcx
    jmp trap_stubs + 16 * 48
1:  ret
hw_plain_flags:                                 # for the test's own code after that
    pushq $2
    popfq
    ret
hw_let_in_code:                                 # where the kernel's own hw_let_in is (cpu.s): a program
    leaq __real_hw_let_in(%rip), %rax           # may look at it, not run it
    ret
hw_use_tables_code:                             # and hw_use_tables, the same
    leaq __real_hw_use_tables(%rip), %rax
    ret
__wrap_hw_out8:                                 # trap() tells the interrupt controller: no program
    pushfq                                      # may, so here the kernel's own flags are kept
    popq inside(%rip)
    ret
hw_flags_inside:
    movq inside(%rip), %rax
    ret
# what only the kernel itself has and no test uses (the stacks are those of linux.s)
    .globl idt, text_end, kernel_end, nunn_turns_a, nunn_turns_b, boot_stack, task_stacks
idt: text_end: kernel_end: nunn_turns_a: nunn_turns_b: boot_stack: task_stacks:
    .bss
    .p2align 4
    .globl tss, boot_magic, boot_info
    .skip 4                                     # Linux checks alignment when a program asks for it
tss: .skip 104
    .p2align 4
boot_magic: .skip 8
boot_info: .skip 8
inside: .skip 8
stub: .skip 8
changed: .skip 8
    .section .note.GNU-stack,"",@progbits
