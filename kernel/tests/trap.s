# What the processor does around a trap, for tests/trap.nn: the kernel's own x86-64/trap.s runs
# as a Linux program (tests/fast.sh). Source: Intel SDM volume 3, 6.14 (interrupts in 64-bit mode).
    .text
    .globl hw_interrupt, hw_set_flags, hw_flags, hw_flags_inside, __wrap_hw_out8
hw_interrupt:                                   # (stub): a program is interrupted: the stack is
    movq %rsp, %rax                             # the one in the task state segment, and SS, RSP,
    pushfq                                      # RFLAGS, CS and RIP are on it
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
    jmp *%rdi
1:  ret                                         # iretq of trap.s comes back here
hw_set_flags:
    pushq %rdi
    popfq
    ret
hw_flags:                                       # the flags there are, and plain ones from now on
    pushfq
    popq %rax
    pushq $2
    popfq
    ret
__wrap_hw_out8:                                 # trap() tells the interrupt controller: no program
    pushfq                                      # may, so here the kernel's own flags are kept
    popq inside(%rip)
    ret
hw_flags_inside:
    movq inside(%rip), %rax
    ret
# what only the kernel itself has and no test uses (the stacks are those of count.s)
    .globl idt, text_end, kernel_end, nunn_turns_a, nunn_turns_b, task_stacks
idt: text_end: kernel_end: nunn_turns_a: nunn_turns_b: task_stacks:
    .bss
    .p2align 4
    .globl tss, boot_magic, boot_info
    .skip 4                                     # Linux checks alignment when a program asks for it
tss: .skip 104
    .p2align 4
boot_magic: .skip 8
boot_info: .skip 8
inside: .skip 8
    .section .note.GNU-stack,"",@progbits
