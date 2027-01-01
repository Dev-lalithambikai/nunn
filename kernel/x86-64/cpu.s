# The processor instructions Nunn has no words for, as functions (cpu.nn). The programs
# are linked with the same file: in a program the privileged ones must be refused.
    .text
    .macro fn name
    .globl hw_\name
    .p2align 4
hw_\name:
    .endm

fn and
    movq %rdi, %rax
    andq %rsi, %rax
    ret
fn or
    movq %rdi, %rax
    orq %rsi, %rax
    ret
fn shl
    movq %rdi, %rax
    movl %esi, %ecx
    shlq %cl, %rax
    ret
fn shr
    movq %rdi, %rax
    movl %esi, %ecx
    shrq %cl, %rax
    ret
fn peek8
    movzbl (%rdi), %eax
    ret
fn peek16
    movzwl (%rdi), %eax
    ret
fn peek32
    movl (%rdi), %eax
    ret
fn peek64
    movq (%rdi), %rax
    ret
fn poke8
    movb %sil, (%rdi)
    ret
fn poke64
    movq %rsi, (%rdi)
    ret
fn fill                                         # (address, byte, count): 8 bytes at a time
    movzbl %sil, %eax
    movabsq $0x0101010101010101, %rcx
    imulq %rcx, %rax
    movq %rdx, %rcx
    shrq $3, %rcx
    rep stosq
    movl %edx, %ecx
    andl $7, %ecx
    rep stosb
    ret
fn copy                                         # (to, from, count)
    movq %rdx, %rcx
    rep movsb
    ret
fn zeros                                        # (address, words) -> are they all 0?
    movq %rsi, %rcx
    xorl %eax, %eax                             # and equal, should there be none
    repe scasq
    sete %al
    ret
fn in8
    movl %edi, %edx
    xorl %eax, %eax
    inb %dx, %al
    ret
fn in16
    movl %edi, %edx
    xorl %eax, %eax
    inw %dx, %ax
    ret
fn out8                                         # (port, value)
    movl %edi, %edx
    movl %esi, %eax
    outb %al, %dx
    ret
fn wait                                         # until an interrupt has been handled
    sti
    hlt
    cli
    ret
fn let_in                                       # an interrupt that waits already, without
    sti                                         # waiting for one: it is let in after the
    nop                                         # instruction that follows sti, not before
    cli
    ret
fn time                                         # beats of the processor since it started
    rdtsc
    shlq $32, %rdx
    orq %rdx, %rax
    ret
fn halt
    cli
1:  hlt
    jmp 1b
fn use_tables                                   # (address of the top page table)
    movq %rdi, %cr3
    ret
fn fault_address
    movq %cr2, %rax
    ret
fn load_idt                                     # (address, size)
    subq $16, %rsp
    decl %esi
    movw %si, 6(%rsp)
    movq %rdi, 8(%rsp)
    lidt 6(%rsp)
    addq $16, %rsp
    ret
# The kernel may neither run nor touch a program's pages, where the processor has these
# guards (SMEP, SMAP; UMIP hides the kernel's tables). Gives the CR4 bits switched on.
fn guard
    pushq %rbx
    xorl %esi, %esi
    xorl %eax, %eax
    cpuid
    cmpl $7, %eax
    jb 1f
    movl $7, %eax
    xorl %ecx, %ecx
    cpuid
    btl $7, %ebx
    jnc 2f
    orl $(1 << 20), %esi
2:  btl $20, %ebx
    jnc 3f
    orl $(1 << 21), %esi
3:  btl $2, %ecx
    jnc 1f
    orl $(1 << 11), %esi
1:  movq %cr4, %rax
    orq %rsi, %rax
    movq %rax, %cr4
    movq %rsi, %rax
    popq %rbx
    ret
fn call                                         # the gate: (number, a, b) -> answer
    movq %rdi, %rax
    movq %rsi, %rdi
    movq %rdx, %rsi
    int $0x80
    ret

# only for tests of what must go wrong
fn jump
    jmp *%rdi
fn bad_stack                                    # an address no stack can have, then a trap
    movabsq $0x8000000000000000, %rsp
    movl $1, %eax
    int $0x80
    pushq %rax
fn sse
    xorps %xmm0, %xmm0
    ret
fn fake_timer
    int $32
    ret
fn fast_call                                    # the other way into a kernel, not set up here
    syscall
    ret
fn single_step                                  # a trap after each instruction, also the gate's
    pushfq
    orl $0x100, (%rsp)
    movl $1, %eax
    popfq
    int $0x80
    ret
fn flags                                        # (bits): sets these flags, then gives those there are
    pushfq
    orq %rdi, (%rsp)
    popfq
    pushfq
    popq %rax
    ret
fn descriptor                                   # (selector) -> does the processor say it is there?
    xorl %eax, %eax
    larl %edi, %ecx
    setz %al
    ret
fn marks                                        # what is in the segment registers a program may
    movl %ds, %eax                              # write; then a mark in each
    movl %es, %ecx
    orl %ecx, %eax
    movl %fs, %ecx
    orl %ecx, %eax
    movl %gs, %ecx
    orl %ecx, %eax
    movl $0x23, %ecx
    movl %ecx, %ds
    movl %ecx, %es
    movl %ecx, %fs
    movl %ecx, %gs
    ret
    .section .note.GNU-stack,"",@progbits
