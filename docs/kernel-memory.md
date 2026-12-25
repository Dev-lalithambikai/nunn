# Memory in our own kernel: the plan

A plan of 25 Dec 2026 for `kernel/` (see `docs/kernel.md`). The founder's wish: a kernel
that is very secure, easy to install and easy to read, that manages memory as widely as
Apple's and Linux's do, with AI where it helps, learning from research around the world.
Only ideas were taken from the papers, no code. What is built is marked **done**.

## Where we stand

Our kernel gives out 4 KiB pages, cleared first, one byte of bookkeeping each. A page
cannot be both changed and run, a petal sees only its own pages, and the kernel looks up
every address a petal names. Only the kernel itself starts programs, three of its own, in
an emulator, so nobody can use what follows today. Measured with the kernel's own machine
code (`sh kernel/tests/fast.sh cost`, a 2.3 GHz Xeon shared with others, 4 GiB of pages):

| What | Today | Why it matters |
| --- | --- | --- |
| The worst search for one free page | 1,048,576 looks, 6 to 10 ms | A clock tick is 10 ms, and the clock stands still meanwhile |
| A program file of 960 bytes | takes 65,732 pages (257 MiB), 55 to 72 ms with the clock stopped | There is a limit on time, **none on memory** |
| Fifteen of them | 985,980 of 1,047,551 pages | Nothing is left for anyone else |
| Clearing 256 MiB | 32 to 42 ms (0.5 to 0.6 microseconds a page) | Cannot be done in one go |
| Giving 256 MiB back | 1.2 to 2.5 ms | Grows with the petal |
| After a petal has ended | **its data is still in memory** until the page is used again | Any mistake elsewhere could show it |
| A page table shown to a program, by a mistake of the kernel | accepted | The bookkeeping does not know what a page is **for** |

Also missing: a petal cannot ask for memory while it runs (so no lists, maps or text);
large pages; memory above 4 GiB; anything but a refusal when memory runs short. And the
kernel is in every petal's page tables, which old Intel processors leak (Meltdown).

## What the research says, and what we take

| From | Work | What it shows | What we take |
| --- | --- | --- | --- |
| Australia | seL4 | 8,700 lines of C proved to do what the specification says; the kernel has no heap and never allocates for itself | No heap in the kernel, ever. Stay small enough to be proved one day |
| China | Asterinas (SUSTech, Ant Group, Peking University) | 14% of the code has to be trusted for memory safety; every page has a type, and kernel pages can never be shown to a program | A kind for every page (step 1) |
| China | HongMeng (Huawei, Shanghai Jiao Tong) | A small kernel can run phones; asking a separate memory service at every page fault was too slow, so the kernel fills pages from a stock prepared for it | Policy outside the kernel, the quick path inside (step 5) |
| China, Australia | CapBuddy (Chinese Academy of Sciences, UNSW) | Preparing pages in batches beside the program made taking one 9 to 20 times faster than before on seL4, still behind Linux | The same: batches, not one call a page (step 5) |
| India | HawkEye (IISc Bangalore, IIT Delhi) | Clear pages while the machine is idle; give large pages to the regions that are really used most | Steps 3 and 6 |
| Germany | LLFree (Hannover, Hamburg) | Counters instead of lists: up to 88% less time for a small page with many cores, 64% fewer pages moved to make room for large ones | The shape of our allocator (steps 4 and 6) |
| Britain | CHERI (Cambridge, with SRI) | The processor itself checks the bounds and rights of every pointer | Needs special processors. Keep `hw_` functions the only way to an address, so that it can be used where it exists |
| Russia | AstraVer (ISP RAS), Astra Linux (RusBITech) | Write the access rules as mathematics first, prove them, then check the running system against them | Our rules as numbered sentences, each checked after every step of the tests |
| USA | Apple's kalloc_type | Memory of different types is kept apart, so that using freed memory rarely helps an attacker; almost no cost in time | We go further: with no heap there is nothing to keep apart |
| USA | Google's multi-generation LRU, in Linux | Pages sorted by age: 18% fewer apps stopped for lack of memory in an Android simulation | Step 7 |
| (arXiv) | LearnedCache | A very small model inside Linux chose better than Linux on some work (up to 44% more throughput) and worse on other work; it is trained for each kind of work | AI only as an adviser, and only where it wins (step 8) |

The numbers are the authors' own, on their machines. HongMeng is closed, and starting a new
process on it was about four times slower than on Linux.

## The rules

What must be true after every single step, whoever does what in whatever order. Each has
a number, and the tests name it.

1. A page is exactly one of these: not ours, free, waiting to be cleaned, the kernel's, a
   table of one petal, one petal's own, or shared with a known number of holders.
2. Only a petal's own pages (to their owner) and shared pages are ever shown to a petal.
3. A shared page has at most one petal that may write it.
4. No page can be changed by anyone and run by anyone, at any address.
5. For each petal: its own pages + its tables + the shared pages it holds = what is counted
   for it, and never more than its limit.
6. A free page holds only zeros. A page that waits to be cleaned is given to nobody.
7. After the start the kernel takes no page for itself.
8. Nothing is lost: free + waiting + the kernel's + every petal's own and tables + shared
   pages, each once = all pages there are.
9. A page goes to someone else only when no processor can still reach it the old way (the
   processor keeps translations of addresses; taking a page away must make it forget).
10. No call and no trap keeps the clock waiting beyond a bound that is written beside the
    function as a number of looks and cleared pages. The tests count them. Goal: half a
    millisecond in all.

## The mathematics

**Tables.** With 4 levels of 512 entries, a program whose pages lie in g different GiB and m
different 2 MiB needs 2 + g + m tables. A file with 16 parts can reach g = 33 and m = 145
(each part crosses a border at both levels, and the stack): 180 tables, and with 16 x 4,096 +
16 pages that is the 65,732 measured. Sixteen parts of one page each need 36 tables for 32
pages: **more tables than pages**, so tables must count in the limit (rule 5).

**Looking for a page.** One after another: on average 1/f looks when a share f of the pages
is free, but N when a hostile petal arranges it, again and again. With a count of free pages
for every 2 MiB (512 pages): at most N/512 + 512 looks. For 4 GiB 2,560 instead of
1,048,576, about 400 times fewer; for 64 GiB 33,280. A third level (a count for every GiB)
makes that at most 64 + 512 + 512. So this must come **before** programs may ask for memory.

**Large pages.** If a share u of all pages is in use at random places, a block of 512 is
wholly free with probability (1 - u)^512:

| In use | One block is free | Of 2,048 blocks (4 GiB) |
| --- | --- | --- |
| 0.1% | 60% | 1,227 |
| 1% | 0.58% | 12 |
| 2% | 0.003% | 0.07 |
| 5% | 0.0000000004% | none |

Two pages in a hundred, scattered, and there is not one large page left. So the pages of a
petal are taken from blocks of its own: when it ends, whole blocks come back. The price is at
most one half-used block a petal, still open to others when memory is short.

**Cleaning.** At most 512 pages at a tick (about a quarter of a millisecond, 3% of the time)
cleans 200 MiB a second: what a petal of 256 MiB leaves is gone in 1.3 seconds on a machine
that is never idle, and in about 40 ms on an idle one. Until then nobody is given those pages.

**What tests can say.** If n random runs find nothing, the chance that the next one fails is
below 3/n, with 95% certainty: a million runs, three in a million. That is not a proof. On a
tiny machine we can do better: visit **every** state that can be reached, whatever the order
and number of steps, and check all rules in each. Many mistakes already show with two petals and a
few pages. Both are done, and mistakes are planted to see that the tests catch them.

## The steps

Each is small, useful alone, and done only when: the attack that worked before it fails; all
rules hold in every state of the tiny machine and over a million random steps; the counted
cost stays under its formula; planted mistakes are caught; QEMU is green.

**1. A kind for every page** (rules 1, 2, 4, 8). While there are at most 16 tasks one byte has
room for the kind, the owner and the number of holders. `space_map` refuses what a petal may
not see; a page comes back only from the one who has it. Attack: show a program a table, a
page of the kernel, a free page, another petal's page.

*Chosen (25 Dec 2026):* the byte is two halves of 4 bits, two names. `w r`: petal w may
write the page and petal r may only read it; `p p`: petal p's own; `0 p`: a table of petal
p; `0 0` not ours, `1 0` free, `2 0` waiting (step 3), `3 0` the kernel's. That is 244 of
the 256 values.

| Way | Bytes a page | Who holds a shared page | Holders |
| --- | --- | --- | --- |
| Two names (chosen) | 1 | known exactly | 2 |
| Kind, owner and a number of holders (the plan above) | 1 | the writer is known; of the 14 others, the 13 wrong ones pass for the reader | 15 |
| Kind and one bit for each petal | 3 | known exactly | 15 |
| No kinds: look through every petal's tables before each step | 1 | known exactly | any, for 512 looks a table |

Work in progress; the numbers measured follow with the code.

**2. A limit on memory for each petal** (rule 5), beside its limit on time, tables and shared
pages counted, given when it is started. Attack: the 960-byte file; its neighbour must get
all it was promised.

**3. Nothing left behind** (rule 6). A page that comes back waits until it is cleaned; the
kernel cleans when it has nothing else to do, and at most 512 pages at a tick when it is
never idle. When only waiting pages are left, taking one cleans that one. Attack: a petal
with a secret ends; the test looks for it in all of memory after the promised time.

**4. A search with an end** (rule 10): the counts for every 2 MiB, blocks of its own for each
petal. No lists inside free pages: they would hold more than zeros, and are what attackers
change first. Loading a program and giving its memory back also get a bound, in slices if
need be. Attack: a petal that takes and gives so that every search is the longest one.

**5. Memory on request** (rules 5, 9, 10). Two calls: more pages, and give them back. The kernel
chooses the address, the limit decides, a page never comes with the right to run. In
batches, so a program's own memory manager seldom asks. This is what lets ordinary Nunn
(text, lists, maps) run in a petal. Attack: give back what is not yours, twice, in the middle
of a page, and go on using it.

**6. Large pages**, for AI models above all, given where they are used most, and memory above
4 GiB. When there are several cores, each works in blocks of its own.

**7. When memory runs short**, in this order: (a) sort pages by age, using the mark the
processor sets when a page is used; (b) compress the oldest, as Apple does, in memory, never
to a disk that is not encrypted; (c) pause petals in the background; (d) say so and let the
owner choose what to close. Never stop the app in front silently.

**8. An AI adviser.** It answers one question: which petal will be needed soon?
   - It is a petal like any other, outside the kernel. It sees numbers (ages, counts), never
     contents.
   - It can only change the order in step 7. The kernel checks the answer and has its own
     order when there is none, or a bad or a late one.
   - So a wrong answer costs speed, never safety. Attack: replace it with a hostile one; every
     rule above must still hold.
   - What it learns stays on the machine: which apps someone uses, and when, is private.
   - It goes in only if it beats step 7 alone on recorded work it was not trained on, its
     own cost included. If not, it stays out and we say so.

**9. The kernel out of the petals' tables**, on processors that leak (Meltdown): a second set
of tables that holds only the way in. Needed before any real computer.

## Easy to read

- The whole kernel for one processor family under 5,000 lines (today about 1,500), no file
  above 200. seL4 is about 9,000 and has been proved; Linux is tens of millions.
- One idea a file, a first line that says what the file is for, names in plain words.
- Every rule above has a test with its number in its name.
- Tests are not proofs. A real proof is years of expert work: one of seL4's security proofs
  took about 51 person-months. What we can do now is check **every** order of a few calls on a tiny
  memory (8 pages, 2 petals), beside the random tests.

## Easy to install

The owner never meets the kernel. It is one signed file in the AIOS image. An update puts
the new one beside the old one, and when the new one does not start, the old one starts.

## For AIOS on Linux, now

Linux has most of this already; AIOS does not switch all of it on. A petal already has a
memory limit. To try and measure on a 4 GB machine:

- Compressed memory (zram). `aios/planner.nn` advises it, but the image does not set it up.
  It helps with apps, hardly with AI models, whose weights do not compress well.
- `init_on_free=1`: Linux clears memory when it is freed. Costs some speed.
- `lru_gen` with `min_ttl_ms`: keeps what was used in the last second in memory, against
  freezing. The kernel then stops an app earlier.

## What this will not do

Make our kernel equal to Apple's or Linux's soon. Both have had thirty years and thousands of
people, and ours has no drivers yet for a disk, a screen or a network. It can be smaller
and easier to check, for a few sensitive jobs first (`docs/kernel.md`, step 3 there).

## Sources

- seL4: Klein and others, SOSP 2009, https://www.cs.jhu.edu/~huang/cs624/spring22/readings/seL4.pdf;
  no heap: https://arxiv.org/pdf/1810.05345; effort: https://arxiv.org/pdf/1508.07066
- Asterinas: Peng and others, USENIX ATC 2025, https://arxiv.org/abs/2506.03876
- HongMeng: Chen and others, OSDI 2024, https://www.usenix.org/conference/osdi24/presentation/chen-haibo
- CapBuddy: Lu and others, 2026, https://arxiv.org/pdf/2611.13036
- HawkEye: Panwar, Bansal, Gopinath, ASPLOS 2019, https://apanwariisc.github.io/publications/asplos-2019-hawkeye/hawkeye-asplos19.pdf
- LLFree: Wrenger and others, USENIX ATC 2023, https://usenix.org/conference/atc23/presentation/wrenger
- CHERI: https://www.cl.cam.ac.uk/research/security/ctsrd/cheri/cheribsd.html
- AstraVer: https://www.ispras.ru/en/projects/astraver_toolset/; the running system checked
  against the rules: https://arxiv.org/pdf/2001.01442
- kalloc_type: https://security.apple.com/blog/towards-the-next-generation-of-xnu-memory-safety/
- Multi-generation LRU: https://docs.kernel.org/6.18/admin-guide/mm/multigen_lru.html; figures:
  https://lore.kernel.org/all/YBmqSegMq8GWPGCf@google.com/3-man.pdf
- LearnedCache: https://arxiv.org/html/2605.26168

Most papers were read through their abstracts or summaries. Read the relevant part of the
paper itself before building a step on it.
