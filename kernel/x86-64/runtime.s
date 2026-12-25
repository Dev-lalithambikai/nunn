# The part of Nunn's runtime (compiler/runtime/nunn_rt.c, compiler/src/capi.rs) that a
# program of whole numbers and true/false needs, with nothing under it. Text can only be
# printed; lists, maps, records, decimals and the bit built-ins are not here, so a program
# that uses them does not link. A `val` is a pointer in ordinary programs; here it can only hold a whole
# number, so it is that number, and dropping or checking it is nothing.
    .text
    .macro fn name
    .globl \name
    .p2align 4
\name:
    .endm

fn gn_v_int
fn gn_v_bool
fn gn_v_to_i64
fn gn_v_clone
fn gn_v_own
    movq %rdi, %rax
    ret
fn gn_v_none
    xorl %eax, %eax
fn gn_v_drop
fn gn_v_check
fn gn_v_set_root
fn gn_set_fn_names
    ret

# print(...), through putc (the kernel's: serial port; a program's: the gate)
fn gn_print_text
    pushq %rbx
    movq %rdi, %rbx
1:  movzbl (%rbx), %edi
    testl %edi, %edi
    jz 2f
    call putc
    incq %rbx
    jmp 1b
2:  popq %rbx
    ret
fn gn_print_i64
    pushq %rbx
    subq $32, %rsp
    leaq 31(%rsp), %rbx
    movb $0, (%rbx)
    movq %rdi, %rax
    testq %rax, %rax
    jns 1f
    negq %rax                                   # right for the smallest number too: the
1:  xorl %edx, %edx                             # division below is unsigned
    movl $10, %ecx
    divq %rcx
    addb $'0', %dl
    decq %rbx
    movb %dl, (%rbx)
    testq %rax, %rax
    jnz 1b
    testq %rdi, %rdi
    jns 2f
    decq %rbx
    movb $'-', (%rbx)
2:  movq %rbx, %rdi
    call gn_print_text
    addq $32, %rsp
    popq %rbx
    ret
fn gn_print_bool
    testq %rdi, %rdi
    leaq true_text(%rip), %rdi
    jnz gn_print_text
    leaq false_text(%rip), %rdi
    jmp gn_print_text
fn gn_print_space
    movl $' ', %edi
    jmp putc
fn gn_print_end
    movl $'\n', %edi
    jmp putc
fn hw_putc
    jmp putc

# A mistake found by the checks nunnc puts in: (line, message, hint). Does not return.
fn gn_fail
    pushq %rsi
    pushq %rdi
    leaq fail_text(%rip), %rdi
    call gn_print_text
    popq %rdi
    call gn_print_i64
    leaq colon_text(%rip), %rdi
    call gn_print_text
    popq %rdi
    call gn_print_text
    call gn_print_end
    jmp stop

    .section .rodata
true_text:  .asciz "true"
false_text: .asciz "false"
fail_text:  .asciz "stopped at line "
colon_text: .asciz ": "
    .bss
    .p2align 3
    .globl gn_depth, gn_call_line
gn_depth: .skip 8
gn_call_line: .skip 8
    .section .note.GNU-stack,"",@progbits
