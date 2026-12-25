# Memory in our own kernel: the plan

A proposal of 25 Dec 2026 for `kernel/` (see `docs/kernel.md`), not yet built. The founder's
wish: a kernel that is very secure, easy to install and easy to read, that manages memory
as widely as Apple's and Linux's do, with AI where it helps, learning from research
around the world. Ideas only were taken from the papers; no code.

## Where we stand

Our kernel gives out 4 KiB pages, cleared first, one byte of bookkeeping each. A page
cannot be both changed and run, a petal sees only its own pages, and the kernel looks up
every address a petal names. What is missing:

- A petal has a limit on time but **none on memory**.
- A petal's pages are cleared when they are given out again, not when it ends: **its data
  stays in memory** until then.
- The bookkeeping does not know what a page is **for**. A mistake in the kernel could show a
  page table to a petal and nothing would refuse it.
- A petal **cannot ask for memory** while it runs, so no lists, maps or text.
- Finding a free page looks at them one by one; there are no large pages; at most 4 GiB.
- Nothing happens when memory runs short except a refusal.
- The kernel is in every petal's page tables, which old Intel processors leak (Meltdown).

## What the research says, and what we take

| From | Work | What it shows | What we take |
| --- | --- | --- | --- |
| Australia | seL4 | 8,700 lines of C proved to do what the specification says; the kernel has no heap and never allocates for itself | No heap in the kernel, ever. Stay small enough to be proved one day |
| China | Asterinas (SUSTech, Ant Group, Peking University) | 14% of the code has to be trusted for memory safety; every page has a type, and kernel pages can never be shown to a program | A kind for every page (step 1) |
| China | HongMeng (Huawei, Shanghai Jiao Tong) | A small kernel can run phones; asking a separate memory service at every page fault was too slow, so the kernel fills pages from a stock prepared for it | Policy outside the kernel, the quick path inside (step 4) |
| China, Australia | CapBuddy (Chinese Academy of Sciences, UNSW) | Preparing pages in batches beside the program made taking one 9 to 20 times faster than before on seL4, still behind Linux | The same: batches, not one call a page (step 4) |
| India | HawkEye (IISc Bangalore, IIT Delhi) | Clear pages while the machine is idle; give large pages to the regions that are really used most | Steps 3 and 5 |
| Germany | LLFree (Hannover, Hamburg) | Counters instead of lists: up to 88% less time for a small page with many cores, 64% fewer pages moved to make room for large ones | The shape of our allocator (step 5) |
| Britain | CHERI (Cambridge, with SRI) | The processor itself checks the bounds and rights of every pointer | Needs special processors. Keep `hw_` functions the only way to an address, so that it can be used where it exists |
| Russia | AstraVer (ISP RAS), Astra Linux (RusBITech) | Write the access rules as mathematics first, prove them, then check the running system against them | Our rules as numbered sentences, each checked after every step of the tests |
| USA | Apple's kalloc_type | Memory of different types is kept apart, so that using freed memory rarely helps an attacker; almost no cost in time | We go further: with no heap there is nothing to keep apart |
| USA | Google's multi-generation LRU, in Linux | Pages sorted by age: 18% fewer apps stopped for lack of memory in an Android simulation | Step 6 |
| (arXiv) | LearnedCache | A very small model inside Linux chose better than Linux on some work (up to 44% more throughput) and worse on other work; it is trained for each kind of work | AI only as an adviser, and only where it wins (step 7) |

The numbers are the authors' own, on their machines. HongMeng is closed, and starting a new
process on it was about four times slower than on Linux.

## The rules

Each is a sentence that a test can check after every single step.

1. A page has one kind: free, kernel, table, petal's own, or shared.
2. Only "petal's own" and "shared" pages are ever shown to a petal.
3. A petal's own page is shown in one petal. A shared page has one writer at most.
4. No page can be changed and run, whoever looks at it, at any time.
5. The pages counted for a petal are the pages it has, its tables included, and never more
   than its limit.
6. A free page holds only zeros.
7. The kernel never takes memory for itself after the start, except tables, and those are
   counted for the petal that needs them.
8. When a petal ends, the free pages are as many as before it started, shared pages apart.

## The steps

Each is small, useful alone, and done only when its attack fails and the rules hold.

**1. A kind for every page.** One more byte a page (0.02% of memory). `space_map` refuses
anything a petal may not see. Attack: ask the kernel, in a test, to show a table, a
kernel page, a free page.

**2. A memory limit for each petal**, beside its time limit, tables counted. Attack: a petal
that takes all it can; its neighbour must not notice.

**3. Clear at the end, not at the start.** Move the clearing from `page_take` to `page_give`;
the work is the same, but an ended petal leaves nothing behind. Later, clear while idle.
Attack: a petal with a secret ends; the test searches all memory for it.

**4. Memory on request.** Two calls: more pages, and give them back. The kernel chooses the
address, the petal's limit decides. In batches, so a program's own memory manager
seldom asks. This is what lets ordinary Nunn (text, lists, maps) run in a petal.

**5. Fast and large.** For every 2 MiB, a count of its free pages: look at the counts first,
fill nearly full groups first, keep whole groups free. A whole group can be given as
one large page, for AI models above all. Memory above 4 GiB. When there are several cores,
each works in a group of its own.

**6. When memory runs short**, in this order: (a) sort pages by age, using the mark the
processor sets when a page is used; (b) compress the oldest, as Apple does, in memory, never to a
disk that is not encrypted; (c) pause petals in the background; (d) say so and let the
owner choose what to close. Never stop the app in front silently.

**7. An AI adviser.** It answers one question: which petal will be needed soon?
   - It is a petal like any other, outside the kernel. It sees numbers (ages, counts), never
     contents.
   - It can only change the order in step 6. The kernel checks the answer and has its own
     order when there is none, or a bad or a late one.
   - So a wrong answer costs speed, never safety. Attack: replace it with a hostile one; every
     rule above must still hold.
   - What it learns stays on the machine: which apps someone uses, and when, is private.
   - It goes in only if it beats step 6 alone on recorded work it was not trained on, its
     own cost included. If not, it stays out and we say so.

**8. The kernel out of the petals' tables**, on processors that leak (Meltdown): a second set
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
