# Every way into the kernel after the start: faults (0-31), the interrupt controller
# (32-47) and the gate (128). Each stub leaves the same picture of the interrupted
# program on the kernel stack (the frame; machine.nn has the offsets) and calls trap() in
# machine.nn, which gives back the frame to go on with: another task's frame is a switch.
# Source: Intel SDM volume 3, chapter 6 (interrupt and exception handling).
    .text
    .p2align 4
    .globl trap_stubs
trap_stubs:                                     # one every 16 bytes
    .irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,128
    .p2align 4
    .if (\n == 8) || (\n >= 10 && \n <= 14) || (\n == 17) || (\n == 21) || (\n == 29) || (\n == 30)
    .else
    pushq $0                                    # the processor gives no error code here
    .endif
    pushq $\n
    jmp trap
    .endr

trap:
    pushq %rax
    pushq %rbx
    pushq %rcx
    pushq %rdx
    pushq %rsi
    pushq %rdi
    pushq %rbp
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq gn_depth(%rip)                        # Nunn's call depth and line belong to the
    pushq gn_call_line(%rip)                    # interrupted code
    pushq $2                                    # plain flags, whatever a program had set
    popfq
    xorl %eax, %eax                             # a program may write these four: they are not
    movl %eax, %ds                              # kept, so nothing passes from one petal to
    movl %eax, %es                              # another in them (none is used in 64-bit mode)
    movl %eax, %fs
    movl %eax, %gs
    movq $0, gn_depth(%rip)
    movq %rsp, %rdi
    call nunn_trap
    movq %rax, %rsp
    popq gn_call_line(%rip)
    popq gn_depth(%rip)
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rbp
    popq %rdi
    popq %rsi
    popq %rdx
    popq %rcx
    popq %rbx
    popq %rax
    addq $16, %rsp
    iretq

# Places the Nunn code has to know (places.nn).
    .macro place name, symbol
    .globl hw_\name
hw_\name:
    leaq \symbol(%rip), %rax
    ret
    .endm
    place stubs, trap_stubs
    place idt, idt
    place tss, tss
    place boot_stack, boot_stack
    place stacks, task_stacks
    place text_end, text_end
    place kernel_end, kernel_end
    place hello, hello_program
    place hello_end, hello_program_end
    place attack, attack_program
    place attack_end, attack_program_end
    place talk, talk_program
    place talk_end, talk_program_end
    place primes, primes_program
    place primes_end, primes_program_end
    place greedy, greedy_program
    place greedy_end, greedy_program_end
    place turns_a, nunn_turns_a
    place turns_b, nunn_turns_b
    place kernel_task_end, kernel_task_end
    .globl hw_boot_magic, hw_boot_info
hw_boot_magic:
    movq boot_magic(%rip), %rax
    ret
hw_boot_info:
    movq boot_info(%rip), %rax
    ret

# A kernel task's function returns here: it ends itself through the gate, like a program.
kernel_task_end:
    xorl %edi, %edi
    movl $2, %eax
    int $0x80
    ud2

# What the kernel prints goes to the first serial port (16550: wait until it takes a byte)
# and to the screen.
    .globl putc
putc:
    movl $100000, %ecx
    movw $0x3FD, %dx
1:  inb %dx, %al
    testb $0x20, %al
    loopz 1b
    movl %edi, %eax
    movw $0x3F8, %dx
    outb %al, %dx
    jmp nunn_screen_put                         # and to the screen (screen.nn), %edi still the byte

# A mistake Nunn's own checks found in the kernel (overflow, division by zero): stop.
    .globl stop
stop:
    jmp hw_halt

    .section .rodata
    .p2align 4
hello_program:  .incbin "hello.elf"
hello_program_end:
    .p2align 4
attack_program: .incbin "attack.elf"
attack_program_end:
    .p2align 4
talk_program:   .incbin "talk.elf"
talk_program_end:
    .p2align 4
primes_program: .incbin "primes.elf"
primes_program_end:
    .include "programs/greedy.s"
    .section .note.GNU-stack,"",@progbits
