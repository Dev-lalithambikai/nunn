/* A program in a petal: code at 512 GiB + 4 MiB, data on pages of its own after it. */
ENTRY(_start)
PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
SECTIONS {
    . = 0x8000400000;
    .text : { *(.text .text.*) } :code
    . = ALIGN(4096);
    .data : { *(.rodata .rodata.*) *(.data .data.*) } :data
    .bss : { *(.bss .bss.*) } :data
    /DISCARD/ : { *(.note.*) *(.eh_frame) *(.comment) }
}
