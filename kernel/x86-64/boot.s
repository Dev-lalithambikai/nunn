# From the loader's 32-bit mode to 64-bit mode, then into Nunn (gn_f0, the top level of
# core/main.nn). Sources: the Multiboot specification 0.6.96 (header, registers at the
# start) and the Intel SDM volume 3 (chapters 4, 5 and 10: paging, segments, IA-32e mode).
    .section .boot, "ax"
    .p2align 2
    .long 0x1BADB002, 2, -(0x1BADB002 + 2)      # Multiboot header; 2: give us the memory map

    .code32
    .globl start
start:
    cli
    cld
    movl %eax, %esi
    movl $bss_start, %edi                       # nothing we read may be left over
    movl $bss_end, %ecx
    subl %edi, %ecx
    xorl %eax, %eax
    rep stosb
    movl %esi, boot_magic
    movl %ebx, boot_info
    movl $boot_stack_top, %esp

    movl $0x80000000, %eax                      # a 64-bit processor with no-execute pages?
    cpuid
    cmpl $0x80000001, %eax
    jb too_old
    movl $0x80000001, %eax
    cpuid
    andl $(1 << 29 | 1 << 20), %edx
    cmpl $(1 << 29 | 1 << 20), %edx
    jne too_old

    # first page tables: the first 4 GiB at their own addresses, in 2 MiB pages.
    # machine.nn replaces them with strict ones
    movl $boot_pdpt + 3, boot_pml4
    movl $boot_pd + 3, %eax
    movl $boot_pdpt, %edi
    movl $4, %ecx
1:  movl %eax, (%edi)
    addl $4096, %eax
    addl $8, %edi
    loop 1b
    movl $0x83, %eax                            # present, writable, 2 MiB
    movl $boot_pd, %edi
    movl $2048, %ecx
2:  movl %eax, (%edi)
    addl $0x200000, %eax
    addl $8, %edi
    loop 2b

    movl $boot_pml4, %eax
    movl %eax, %cr3
    movl $(1 << 5 | 1 << 2), %eax               # CR4: PAE; TSD: programs may not read the
                                                # time stamp counter; SSE stays off
    movl %eax, %cr4
    # EFER, CR0, CR4: every bit is set here, whatever a loader left in them
    movl $0xC0000080, %ecx                      # EFER: long mode, no-execute; no syscall,
    movl $(1 << 8 | 1 << 11), %eax
    xorl %edx, %edx
    wrmsr
    movl $0x174, %ecx                           # and no sysenter (IA32_SYSENTER_CS): the gate is
    xorl %eax, %eax                             # the only way into the kernel
    wrmsr
    movl $0x400, %eax                           # no breakpoint of a debugger that ran before
    movl %eax, %dr7
    movl $0x80010035, %eax                      # CR0: paging, write protect, and EM: any
    movl %eax, %cr0                             # floating-point instruction is a fault
    lgdt gdt_pointer
    ljmp $0x08, $start64

too_old:                                        # say so on the serial port and stop
    movl $too_old_text, %esi
3:  lodsb
    testb %al, %al
    jz 4f
    movw $0x3F8, %dx
    outb %al, %dx
    jmp 3b
4:  hlt
    jmp 4b
too_old_text: .asciz "This processor has no 64-bit mode with no-execute pages.\n"

    .code64
start64:
    movl $0x10, %eax
    movl %eax, %ss
    movl %eax, %ds
    movl %eax, %es
    xorl %eax, %eax
    movl %eax, %fs
    movl %eax, %gs
    lldt %ax                                    # no local table: after a reset it is all memory from
                                                # 0 to 64 KiB, and a program may ask what is in it
    # the task state segment: which stack to take when a trap comes (base in four pieces)
    leaq tss(%rip), %rax
    movw %ax, gdt + 0x2A
    shrq $16, %rax
    movb %al, gdt + 0x2C
    movb %ah, gdt + 0x2F
    movw $104, tss + 102                        # no I/O permission map: no ports for programs
    leaq fault_stack_top(%rip), %rax
    movq %rax, tss + 36                         # IST 1: double faults
    leaq nmi_stack_top(%rip), %rax
    movq %rax, tss + 44                         # IST 2: non-maskable interrupts
    movl $0x28, %eax
    ltr %ax
    call gn_f0
    jmp hw_halt

    .data
    .p2align 4
gdt:
    .quad 0
    .quad 0x00AF9A000000FFFF                    # 0x08 kernel code
    .quad 0x00CF92000000FFFF                    # 0x10 kernel data
    .quad 0x00AFFA000000FFFF                    # 0x18 program code
    .quad 0x00CFF2000000FFFF                    # 0x20 program data
    .quad 0x0000890000000067, 0                 # 0x28 task state segment (104 bytes)
gdt_pointer:
    .word gdt_pointer - gdt - 1
    .quad gdt

    .bss
    .p2align 12
boot_pml4: .skip 4096
boot_pdpt: .skip 4096
boot_pd:   .skip 4 * 4096
    .globl tss, idt, boot_stack, task_stacks, boot_magic, boot_info
idt:  .skip 4096
tss:  .skip 104
    .p2align 4
boot_magic: .skip 8
boot_info:  .skip 8
boot_stack: .skip 32768                         # task 0's stack: main.nn's own variables take 8 KiB,
boot_stack_top:                                 # a start with a tick in the middle of it 8 KiB more
    .skip 8192
fault_stack_top:
    .skip 8192
nmi_stack_top:
task_stacks: .skip 16 * 16384                   # 16 KiB for each of tasks.nn's 16 tasks
