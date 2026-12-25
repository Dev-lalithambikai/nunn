/* The kernel's code fills one 2 MiB page (it may run, not change), its data the next ones
   (they may change, not run): machine.nn sets the pages up so. */
ENTRY(start)
PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
SECTIONS {
    . = 0x200000;
    .text : { *(.boot) *(.text .text.*) } :code
    text_end = .;
    ASSERT(text_end <= 0x400000, "the kernel's code no longer fits one 2 MiB page")
    . = 0x400000;
    .data : { *(.rodata .rodata.*) *(.data .data.*) } :data
    .bss : { bss_start = .; *(.bss .bss.* COMMON) bss_end = .; } :data
    kernel_end = .;
    /DISCARD/ : { *(.note.*) *(.eh_frame) *(.comment) }
}
