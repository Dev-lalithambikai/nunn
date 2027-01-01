# A kernel of our own

AIOS runs on Ubuntu's Linux kernel. This is the design of the small kernel in `kernel/`
that could one day take its place, and a plain account of how far away that is. It runs
in the QEMU emulator only. It is in no AIOS image, and it must not be started on a real
computer.

    cd compiler && cargo build --release && cd ..
    sh kernel/tests/core.sh          # its core as an ordinary program
    sh kernel/tests/fast.sh          # its memory: every state of tiny machines; its way in
    python3 kernel/tests/mistakes.py # mistakes planted in it: the tests must catch each
    sh kernel/build.sh               # kernel/out/kernel.elf
    python3 kernel/tests/run.py      # started in QEMU, its serial output checked

## What a kernel must do

1. **Start**: take the processor over from the firmware in a known state.
2. **Memory**: know which memory exists, hand it out and take it back.
3. **Traps**: be the one place the processor goes to when a program faults, a device
   calls or a program asks for something.
4. **Turns**: share the processor between tasks, also with one that will not give way.
5. **Walls**: let a program see its own memory and nothing else.
6. **A way to ask**: calls by which programs get what they may have.
7. **Devices**: disk, screen, keyboard, network, power. By far the largest part.
8. **Files and the network**, on top of the devices.

## What ours does, and leaves out

It does 1 to 6 for one processor core, in the smallest form that can be tested:

| Part | Where | How |
| --- | --- | --- |
| Start | `x86-64/boot.s` | from a Multiboot loader (QEMU's own) to 64-bit mode; control registers and tables of our own, whatever the loader left |
| Memory | `core/pages.nn`, `core/blocks.nn` | 4 KiB pages; one byte each says what the page is and names who has it; a page that comes back is cleaned before anyone else gets it, at the clock's ticks or when the kernel has nothing else to do; counts for every 2 MiB say where to look, so no search is long |
| Walls | `core/spaces.nn` | page tables; the kernel's part is closed to programs; a page may be shared, one way |
| Memory on request | `core/heap.nn` | a petal that runs asks for more pages, eight a call at most, and gives the last ones back; they are one piece, so it says how many and never where |
| Programs | `core/program.nn` | loads ELF files, trusting no number in them, up to the petal's limit on memory; no page can be both changed and run |
| Turns | `core/tasks.nn`, `core/ends.nn` | round robin, 100 turns a second, at most 16 tasks, a time budget for each; what an ended one had is given back and cleaned in slices |
| Asking | `core/gate.nn` | one gate, twelve calls; giving way and ending need no right, the keyboard and the disk are given to a petal |
| Messages | `core/messages.nn` | one whole number from a petal to another it was given the right to send to |
| Keyboard | `core/devices.nn`, `x86-64/keyboard.nn` | PS/2, US layout; one petal at most has it and asks for the next key (call 11); 64 keys wait, more are dropped; wiped when its petal ends |
| Screen | `x86-64/screen.nn` | the firmware's text mode: all that goes to the serial port; a line over 80 characters goes on behind `> `, so a petal cannot begin a line with its own words |
| Disk | `core/disk.nn`, `x86-64/ata.nn` | read only, IDE by PIO; a petal gets a run of sectors and names them from 0 (call 12), one a call into a page it may change; every wait ends |
| Traps, clock | `x86-64/trap.s`, `x86-64/machine.nn`, `x86-64/multiboot.nn` | faults are reported, then the program (or the kernel, if it was its own) is stopped; so is a kernel that finds the mark at the end of one of its stacks gone |

Left out: every device but the serial port, the timer and the three above (no writing to the
disk, no USB, NVMe or graphics), waiting for a key, files, the network, more than one
core, a memory manager for programs (they can ask for pages, eight at a time, and must share them
out themselves), starting programs from outside (the four test programs are inside the kernel file),
memory above 4 GiB, and decimals or vector registers in programs (using them is a fault, so nothing
can leak from one program to another through them).

Everything about x86-64 is in `kernel/x86-64/`. ARM64 and RISC-V get a folder each with
the same functions: start, trap entry, page table bits (`tables.nn`), frame, clock, and
the processor's instructions (`cpu.s`). `core/` does not change: both have the same
four-level page tables of 512 entries, with other bits.

## Nunn with no operating system under it

`nunnc` turns whole numbers and true/false into plain machine code. Everything else calls
a runtime written for Linux (`compiler/src/runtime.rs`, `compiler/runtime/nunn_rt.c`),
which needs the C library for memory, files, threads and printing. What was found:

- A program that uses only `int` and `bool`, functions, loops, globals and `print` needs
  about 15 small runtime functions. `x86-64/runtime.s` has them in some 100 lines.
- Text can be printed, not kept. Lists, maps, records, decimals and tensors need a memory
  manager under them and are not there: a kernel file that uses one **does not link**, so
  this cannot be got wrong unnoticed.
- `bit_and` and the other bit built-ins answer with a value of the big runtime, even for
  whole numbers. The kernel has its own (`hw_and`...). Making nunnc emit one instruction
  for them would help all of Nunn, the cryptography most.
- Nunn cannot read an address or give a processor instruction. Those are functions whose
  names start with `hw_`: one instruction or a few each, in `x86-64/cpu.s`.
- The compiled code copies results into a decimal register too. The kernel must not touch
  those; `kernel/bare.py`, 40 lines between nunnc and the assembler, takes the copy out.
- Nunn has no hexadecimal numbers, so addresses are written in decimal with a comment.
- Nunn's own checks stay on in the kernel: a sum that overflows stops it with the line.

So the compiler is unchanged, there is no Rust or C in the kernel, and everything that
decides something is in Nunn; the assembly is the start, the trap entry and exit, and
single instructions.

## How programs are kept apart

This is the Lotus's plan (each app in its petal, one gate out) with the processor itself
as the wall:

- **A petal is an address space.** A program's page tables show its own code, data and
  stack. The kernel's memory is in the same tables, marked as closed to programs. Other
  petals are not there at all, so there is nothing to attack them with.
- **Every page carries a name.** The kernel keeps one byte for each page: free, the kernel's
  own, a table of petal 3, petal 3's own page, or shared by petals 3 and 5, where 3 may write
  and 5 only read. A page is given back only by who is named in it, and nothing in the kernel
  can show a page "by its address": a page is shown when it is taken, to the petal it was
  taken for. So a mistake elsewhere cannot hand a petal a page table or another petal's
  page when memory is given back; the kernel notices and stops.
- **One gate.** The only way out is one trap instruction with a number and two values.
  Programs have no access to device ports, other processor tables or the
  processor's time counter (a fine clock helps attacks through the caches). The processor's
  other ways into a kernel (`syscall`, `sysenter`, call gates in a local table) are switched
  off, and the kernel works with flags of its own, whatever a program has set.
- **Rights are given at the start.** Each task has a bit for each thing it may ask for: to
  print, the clock, its number, messages, memory, and one for each petal it may send to. A petal
  without the right to print is refused, whatever it runs.
- **Petals talk only where the kernel allowed it.** A right to send names one petal and
  goes one way. The receiver learns from the kernel, not from the sender, who sent a
  message. A petal has room for one message; to a full one the sender is told to try
  again, so nobody waits for a petal that will not take its messages. A petal that waits
  gets no turns; when nobody is left who could send, the kernel stops it. One allowed
  sender can keep the room full and so shut out the others: not solved yet.
- **Shared memory goes one way.** The kernel can show one page to two petals when it starts
  them: the first writes, the second only reads, neither can run it. It stays until both
  have ended. The writer may change it while it is read, so a reader must copy what it
  checks before it uses it.
- **The kernel never follows a program's address.** It looks each one up in the program's
  own tables and reads the page at the kernel's address for it. On processors with SMEP
  and SMAP, following one by mistake is a fault too.
- **Limits.** A petal has a time budget; when it is used up, the petal is stopped and its
  memory taken back. It pays for the time it really had, by the processor's own time
  counter, so giving way just before the clock ticks saves nothing. And it has a limit on
  memory, its page tables and shared pages counted. The limit is a promise too: the kernel
  never promises more than there is, so a petal gets all of its own, whatever the others do,
  and a start that cannot be promised is refused. The kernel itself takes no page after its
  start.
- **Memory on request, without addresses.** With the right to, a petal asks for one to eight
  pages and gets them behind the last ones, cleaned, never to be run; or it gives the last ones
  back. It gets all it asked for or nothing. It cannot say where, so it cannot name what is not
  its own. When pages go back while it runs, the processor is made to forget the way to them
  (and through the page tables that went with them) before the call is over, so nobody can get a
  page that a program can still reach. Then they are cleaned, in the same call and in the
  petal's own time: so what was in them is gone at once, and nobody waits longer because another
  asks and gives back all the time. One call takes the work of 26,415 looks at most in 4 GiB:
  measured 0.2 ms, the longest 0.26 (once 0.64, while other tests ran on the same processor).
- **Nothing is left behind.** When a petal ends, its pages and page tables are given to nobody
  until the kernel has cleaned them. First it gives them back, then it cleans them, both in
  slices whenever it has nothing else to do and at every tick of the clock, so there is a time
  after which nothing of the petal is in memory any more. For a petal with t page tables and h
  other pages, D pages in k blocks of 2 MiB to clean (those too that other petals leave when
  they end meanwhile) and B blocks in all, it is (520 t + 8 h) / 8,192 + (B + 512 k + 65 D) /
  32,768 ticks of 10 ms, both rounded up, and one more: 0.03 s for 256 KiB, 2.1 s for 256 MiB in
  4 GiB. While others end too it is 23,036 and not 32,768, and whatever they do 3 s at most for
  128 MiB of memory and 43 s for 4 GiB. Until its last page is back nobody gets the petal's
  place, its promise of memory or what others may send to it. The petal's registers are gone
  from the kernel's stack at the next tick, the last message sent to it at once. No petal pays
  for this time with its own. A page it shared stays as long as the other petal lives.
- **The clock does not wait.** Everything the kernel does with memory has a bound, written
  beside the function and counted by the tests: a page is found after 2,570 looks at most in 4
  GiB (before, 1,048,576, as often as a hostile petal liked), a tick gives back and cleans for
  about half a millisecond at worst, and while a program is loaded the clock may tick after each
  page. Its neighbours have no turn until it is loaded, though: enough while only the kernel
  starts programs.
- What a program prints carries its petal's number, and control characters are replaced.

`programs/attack.nn` tries 22 ways out, to send and receive without the right, to write to a
page it may only read, to find pages that are not its own, to leave marks for the next petal in
registers the kernel might forget, to make the kernel work with its flags, to read low memory
through a table of the processor, to ask for memory and give it back in 25 wrong ways, to use
pages it gave back, to give the kernel more to clean than it has time for, and ends with a
secret in its memory, its registers and a message, which the kernel then looks for in all of its
memory; `programs/greedy.s` is a file of 960 bytes that asks for 257 MiB, again and again, also
while what it had before goes back; `tests/search.nn` makes every search for a page the longest
there is. Not covered: a line that is printed holds the clock, on a real serial port for 22 ms
with 256 characters; a petal can tell from how long a tick takes that another has ended, and
from how long its calls for memory take whether clean pages are left and how full memory is;
attacks through the processor's caches and guessing (Meltdown, Spectre and their kind; the
kernel's memory is in every petal's tables, which an old Intel processor would leak), devices
that write to memory by themselves (needs the IOMMU), and random placement of the kernel.

The devices are tried with ports that lie (`tests/devices_test.nn`, `screen_test.nn`,
`disk_test.nn`) and, in the emulator, with keys sent by its monitor and a disk of eight sectors
(test 9). With interrupts off while the disk is read, a slow real disk would hold the clock.

## From Linux to this, step by step

Linux stays until each step is better than what it replaces, for the founder to decide.

1. **Now**: an experiment in the emulator, beside AIOS.
2. **Useful alone**: messages between petals (done, one number each), memory shared on
   purpose (done, one page, one way), memory on request (done, the kernel's part), several cores, a
   memory manager in the program so that ordinary Nunn (text, lists, maps) runs in a petal.
3. **One petal with one job**: under AIOS on Linux, a virtual machine that runs our kernel
   with a single sensitive part inside, such as the Owner Gates or the key store. Linux
   does the devices, and a hole in Linux programs does not reach the keys as easily. This
   is the first step with a real use, and needs only simple virtual devices (virtio).
4. **The other way round**: our kernel starts first, and Linux runs in a petal of its own
   to drive the devices. Needs the processor's virtualisation and the IOMMU.
5. **Drivers one by one** in petals of their own, for one chosen machine.

## Why this is a work of years

- **Drivers.** Most of Linux's tens of millions of lines are drivers. One laptop needs its
  storage, USB, keyboard, screen, Wi-Fi, sound, battery and sleep, many without public
  manuals; a graphics driver alone is years of work for a team. The next laptop
  differs. Step 4 exists because of this.
- **Several cores.** Every part here assumes one. Correct code for many is hard to write
  and harder to test.
- **Files that survive a power cut**, and a network stack that survives the internet.
- **Speed.** AI on AIOS needs every core, large pages and vector registers; Linux has had
  thirty years of tuning.
- **Trust.** A kernel is safe because many people attacked it for a long time. Ours has
  its own tests and nothing else.

## Sources

Intel 64 and IA-32 Architectures Software Developer's Manual, volume 3; the Multiboot
specification 0.6.96; the ELF-64 object file format; the 8259A, 8254 and 16550 data
sheets. No code was taken from another kernel or a tutorial.
