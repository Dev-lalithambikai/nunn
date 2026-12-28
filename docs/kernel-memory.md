# Memory in our own kernel: the plan

A plan of 25 Dec 2026 for `kernel/` (see `docs/kernel.md`). The founder's wish: a kernel
that is very secure, easy to install and easy to read, that manages memory as widely as
Apple's and Linux's do, with AI where it helps, learning from research around the world.
Only ideas were taken from the papers, no code. What is built is marked **done**: steps 1 to 5.

## Where we stand

Our kernel gives out 4 KiB pages, cleared first, one byte of bookkeeping each. A page
cannot be both changed and run, a petal sees only its own pages, and the kernel looks up
every address a petal names. Only the kernel itself starts programs, four of its own, in
an emulator, so nobody can use what follows today. Measured with the kernel's own machine
code (`sh kernel/tests/fast.sh cost`, a 2.3 GHz Xeon shared with others, 4 GiB of pages):

| What | Before the plan | Why it matters | Since steps 1 to 5 |
| --- | --- | --- | --- |
| The worst search for one free page | 1,048,576 looks, 6 to 10 ms | A clock tick is 10 ms, and the clock stands still meanwhile | 2,570 looks, 0.02 to 0.04 ms |
| A program file of 960 bytes | takes 65,732 pages (257 MiB), 55 to 72 ms with the clock stopped | There is a limit on time, **none on memory** | stopped at its limit: with 64 pages after 0.06 to 0.09 ms, 1.2 ms when memory is short; the clock ticks after each page |
| Fifteen of them | 985,980 of 1,047,551 pages | Nothing is left for anyone else | the others have all they were promised |
| Clearing 256 MiB | 32 to 42 ms (0.5 to 0.6 microseconds a page) | Cannot be done in one go | in slices of at most 497 pages, 0.25 to 0.43 ms, at each tick and when the kernel has nothing else to do |
| Giving 256 MiB back | 1.2 to 2.5 ms | Grows with the petal | 6 to 9 ms in all (every page is checked and counted), in slices of 0.09 to 0.17 ms |
| After a petal has ended | **its data is still in memory** until the page is used again | Any mistake elsewhere could show it | 256 MiB of 4 GiB are gone after 2.1 s at most on a machine that is never idle (1.5 s in the test), if no other petal ends meanwhile (what one gives back and lives on it cleans itself, at once); after 43 s at most, whatever others do; after about 60 ms on an idle one |
| A page table shown to a program, by a mistake of the kernel | accepted | The bookkeeping does not know what a page is **for** | cannot be asked for |
| More memory while a program runs | cannot be asked for | No lists, maps or text | eight pages a call, 2 to 7 microseconds; the worst call 0.2 ms, the longest 0.26 (once 0.64 beside other tests); eight given back and cleaned, 5 to 6 microseconds |

Also missing: a memory manager inside programs (so still no lists, maps or text, though a petal
can ask for memory now); large pages; memory above 4 GiB; anything but a refusal when memory
runs short. And the kernel is in every petal's page tables, which old Intel processors leak
(Meltdown).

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

1. A page is exactly one of these: not ours, free, dirty (it waits to be cleaned), the
   kernel's, a table of one petal, one petal's own, or shared by two petals (step 1 says why
   two).
2. Only a petal's own pages (to their owner) and shared pages are ever shown to a petal.
3. A shared page has at most one petal that may write it.
4. No page can be changed by anyone and run by anyone, at any address.
5. For each petal: its own pages + its tables + the shared pages it holds = what is counted
   for it, and never more than its limit.
6. A free page holds only zeros. A dirty page is given to nobody as it is.
7. After the start the kernel takes no page for itself.
8. Nothing is lost: free + dirty + the kernel's + every petal's own and tables + shared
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
16 pages that is the 65,732 measured. A shared page can need two more, 182. Sixteen parts of one
page each need 36 tables for 32 pages: **more tables than pages**, so tables must count in the
limit (rule 5). What a petal asks for while it runs lies in one piece, so h pages of that need
h / 512 + h / 262,144 more, each rounded up (step 5).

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

**Cleaning.** At most 497 pages at a tick (0.25 to 0.43 ms, 3 to 4% of the time) cleans 194 MiB
a second. Finding them costs looks as well: with N pages of memory, D of them to
clean in k blocks of 512, and 32,768 looks or their worth at a tick (a page cleaned counts for 64
more), all are clean after (N / 512 + 512 k + 65 D) / 32,768 ticks. What a petal of 256 MiB
leaves in 4 GiB is clean after 134 ticks on a machine that is never idle, once it was given
back, which takes 73 ticks before (step 4). D counts what others leave meanwhile too, and at
worst that is all memory: 66 N / 32,768 ticks.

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

**Done, 25 Dec 2026** (`core/pages.nn`, `core/spaces.nn`). *What must always be true:* a page's
byte names exactly those who have the page, and each petal it names reaches the page in
exactly one place of its tables. *The byte* is two halves of 4 bits, two names: `w r` petal w
may write the page and petal r only read it; `p p` petal p's own; `0 p` a table of petal p;
`0 0` not ours, `1 0` free, `2 0` dirty (step 3), `3 0` the kernel's. 244 of the 256
values mean something; the tests try all of them.

| Way | Bytes a page | Who gives a shared page back? | Holders |
| --- | --- | --- | --- |
| Two names (chosen) | 1 | exactly those named | 2 |
| Kind, owner, number of holders (the idea above) | 1 | the owner is known, but the 13 wrong ones of the other 14 pass for the reader, and a reader can give back twice | 15 |
| One bit for each petal | 2 | exactly those named; not who may write | 15 |
| No kinds: look into every petal's tables each time | 1 | known, for 512 looks a table: 38,400 for 15 small petals | any |

Two names cost one look and are exact. The price is two holders at most (decision 205
allowed 254; the kernel uses two). More holders, or more than 16 tasks, need two bytes a page:
0.05% of memory.

*The plan corrected:* `space_map` was to refuse what a petal may not see. It is gone:
`space_add` takes a new page itself and shows it, so no caller can name a page to show, and
what cannot be said needs no check. The byte is checked where a mistake can still arrive:
when a page or a table is given back, or shared.

*Cost at worst*, N pages of memory in all, for a petal with t tables and h other pages. A look
is one byte of the map, a word one entry of a table or one number of step 2; the tests count
them at every step:

| Call | Looks | Words | Pages cleared |
| --- | --- | --- | --- |
| `page_take` | N (until step 4, see there; usually 1/f, when a share f is free) | 3 | 1, since step 3 only when no clean page is left |
| `page_share` | 1 | 3 | 0 |
| `page_give` | 1 | 1 | 0 |
| `space_new` | N | 8 | 1 |
| `space_add` | 4 N + 5 (three tables may be missing) | 16 | 4 |
| `space_share` | 7 N + 12 | 32 | 7 |
| `space_give` | 1 + 2 t + h | 513 t + h + 3 | 0 |
| `program_load`, limit L (step 2) | (L - 1) N + 5 L + 10 | 7 L + 80 | L - 1 |

*The attack* (`tests/damage.nn`): by some mistake an entry in a petal's tables leads to a page it
may not have (11 kinds of page, 4 levels of tables), and the petal ends. Before: of 44 such
entries 14 were not noticed, 16 gave pages of others or of the kernel to whoever came next,
and 8 made the kernel follow addresses that were none. Now all 44 are noticed, and four more
that lead to a dirty page, and nothing of others is given away.

*Tested* with the kernel's own machine code (`sh kernel/tests/fast.sh`): every byte with every
call (1.4 million; 451 ways to give back, 210 to share and 62 to take a page are allowed, a free
one or since step 3 a dirty one, all others refused); every state tiny machines can reach, random
steps and planted mistakes (numbers under step 2, whose limits are part of the state); a hostile
program in QEMU that asks the gate to read 1,520 places that are not its own.

**2. A limit on memory for each petal** (rule 5), beside its limit on time, tables and shared
pages counted, given when it is started. Attack: the 960-byte file; its neighbour must get
all it was promised.

**Done, 25 Dec 2026** (`pages_promise` and `pages_ready` in `core/pages.nn`, `petal_start` in
`core/tasks.nn`). *What must always be true:* the pages whose byte names a petal are what is
counted for it, never more than its limit; and

    pages nobody has = promised to nobody + for each petal (limit - counted) + shared pages

Each step keeps this: a new limit moves pages from the first term to the second; a page taken
is one less on the left and in its petal's term, a page back one more in both; sharing one
takes from the reader's term and adds to the last, and when one of the two gives it back it is
the other way round. So whoever has less than its limit finds a free page: **the limit is
also a promise**, and memory runs out at a start, where someone can decide, never in the
middle of a petal's work.

| Way | Does the neighbour get all it was promised? | Cost |
| --- | --- | --- |
| A limit that is promised: two numbers a petal, one for the rest (chosen) | always | 3 words when a page is taken, 1 when it is given back |
| A limit alone | no: four petals with a limit of a quarter each leave nothing | the same |
| The pages set aside at the start | always | 256 MiB are 65,536 pages to find and clear, 32 ms or more, before the first line runs |
| Adding up what the file asks for, before loading | for files only, not for memory asked for later (step 5) | 16 headers |

The price: what is promised and not used lies idle. `pages_promise` can lower a limit to what
the petal has, which step 7 will need; letting a petal use idle memory above its promise would
take a second number for each, not before that step. The kernel has a limit as well: what it
had when the start was over (rule 7).

*The attack* (`tests/limit.nn`, `programs/greedy.s`): 1 GiB, the 960-byte file in 14 petals,
and a neighbour that needs 100,000 pages. Before: three files were loaded, the neighbour got
nothing. Now each stops at its limit (tried: 1, 5, 64, 5,000 and 65,731 pages), or is loaded
with exactly the 65,732 it needs while so many are left to promise; the neighbour gets its
100,000 each time. The work ends at the limit as well: the loader stops at the first page it
is refused (table above).

*Tested, both steps together:* every state tiny machines can reach (2 and 3 petals, 12 to 18
pages, three limits: 48,423 states, 2,051,739 steps, and in each state every call that must
be refused). States that differ only in which page is which count as one there; on a machine
of 6 pages they do not (18,883 states; once by hand also of 7 pages, 218,352 states; step 3
added more, below). Then
1.2 million random steps of 15 petals on up to 900 pages (seeds 20261225, 310, 1618033) and
300,000 steps of whole lives, from file to end (seed 20261225); every promise with small
numbers (30,800); 48 planted mistakes, all caught (`tests/mistakes.py`); the 960-byte file in
QEMU. Rules 1 to 5, 7 and 8 are checked after each step, rule 9 in `tests/petals.nn` and
`tests/tasks_test.nn`. Rule 10 so far says only that the costs are those in the table: step 4.

**3. Nothing left behind** (rule 6). A page that comes back waits until it is cleaned; the
kernel cleans when it has nothing else to do, and at most 512 pages at a tick when it is
never idle. When only waiting pages are left, taking one cleans that one. Attack: a petal
with a secret ends; the test looks for it in all of memory after the promised time.

**Done, 25 Dec 2026** (`page_give`, `page_take` and `pages_clean` in `core/pages.nn`; `clean_up`,
`stack_clean` and `idle`, since step 4 in `core/ends.nn`). *What must always be true:* a free page
holds only zeros, a page that came back is dirty until the kernel has cleaned it, and the equation of step
2 holds with both on its left side:

    free + dirty = promised to nobody + for each petal (limit - counted) + shared pages

A page that comes back is one more dirty one, where step 2 had one more free one; cleaning it
moves it from one to the other and leaves the sum; and when no clean page is left, taking one
cleans one first. So a petal below its limit still always gets a page. It waits for one
clearing at most, as every petal did for every page before.

*When it is gone.* The cleaner goes round the byte map, on from where it stopped. A look is 1, a
page cleaned 64 more, and a slice ends at 32,768. The kernel does a slice at each tick, and one
after another when it has nothing else to do, letting the clock tick after each. N pages in the
map, D of them to clean, **those counted that others make dirty in front of the cleaner
meanwhile**: whatever is dirty now is clean after at most

    (N + 64 D) / 32,768 ticks, rounded up

for each page is looked at once a round, and nobody can make the cleaner come by one page twice
before it has come by all others. When a petal ends nobody knows D yet: a large one may end just
after it. What holds whatever the others do, also when a petal comes, dirties more than a slice
cleans, and ends, at every single tick, is the time to clean all memory, D = N:

    65 N / 32,768 ticks, rounded up

(A tick is 10 ms, unless the kernel itself holds it up: loading or ending a petal of 256 MiB
did, until step 4. Since then what a petal had is given back in slices as well, and the cleaner
passes over blocks with nothing to clean: **step 4 has the formula and the times that hold
now**. Those here are the ones of step 3.)

| Memory | What has ended | Ticks at most | On an idle machine |
| --- | --- | --- | --- |
| 128 MiB | a petal of 256 KiB, and nothing else meanwhile | 2 (20 ms) | 0.3 ms |
| 4 GiB | a petal of 256 MiB, and nothing else meanwhile | 160 (1.6 s) | about 45 ms |
| 4 GiB | a petal of 256 KiB, and one of 256 MiB just after it | 161 (1.6 s) | about 45 ms |
| 128 MiB | whatever others do | 65 (0.65 s) | |
| 4 GiB | whatever others do | 2,080 (21 s) | |

| Way | Gone after | The clock waits | Price |
| --- | --- | --- | --- |
| Clear a page when it is given out (before) | never, if nobody comes for it | 0.6 microseconds | none |
| Clear all when the petal ends | at once | 40 ms for 256 MiB, 0.6 s for 4 GiB | four ticks and more are lost, and whoever ends petals can do that again and again |
| Slices, found by going round the byte map (chosen) | (N + 64 D) / 32,768 ticks | 0.3 ms | N looks a round, 6 to 11 ms for 4 GiB, until step 4 counts by 2 MiB |
| Slices, from a list written into the dirty pages | D / 512 ticks | 0.3 ms | a second truth beside the byte, 0.32 s sooner for 4 GiB, in the very place attackers change first |
| A key for the memory of each petal, thrown away at its end | at once | nothing | a processor that can do it; the emulator cannot |

*A clean page is trusted* and not cleared again when it is given out. Clearing again would cost
0.6 microseconds a page once more (taking a clean page costs 0.05 to 0.08, one that must be
cleaned first 0.6 to 0.7). It would help only against a mistake that writes into a free page, and
the same mistake can write into a page in use, where no clearing helps. So the tests look into
every free page after every step instead, and in QEMU the kernel looks into all of its own
memory. What was in memory before the kernel counts as dirty. A page table is cleaned only after
the processor was given other tables, which empties what it remembers of them too (Intel's
manual, volume 3, 4.10.4.1), so it cannot write its marks into a page that is clean already.

*What else a petal left behind,* not in its pages: (a) its registers, on the stack the kernel has
for each petal: they stayed until another petal came to the same place, most of them longer. Now
that stack is cleaned at the next tick, and before anyone else has the place. (b) The last
message it was sent: now gone when it ends, or when it takes it. (c) Found by reading `trap.s`:
four registers that 64-bit programs do not use (the segment registers DS, ES, FS and GS) were
neither kept nor cleared, so one petal could leave a mark there for the next. Now every trap
clears them.

*Nobody pays for it:* the time of a slice is taken out of the turn it falls into, or a neighbour
that leaves much behind would use up the time of whoever runs. (Since step 5: for what petals that
ended have left. A living one cleans what it gives back itself, and pays.) *What stays:* what the
petal gave away. That is the code it ended with, for who started it; a message a living petal has
not taken yet; and a shared page while the other petal lives, whose page it is then.

*The plan corrected:* it said 512 pages at a tick and 1.3 seconds for 256 MiB, and forgot what it
costs to find them. It is 505 pages, and 1.6 seconds in 4 GiB, until step 4 finds them sooner.
Its shape stays: the counts will let the cleaner pass over blocks with nothing to clean.
And this text, until a review on the same day, promised (N + 64 D) / 32,768 ticks "whatever others
do" with D as what the petal itself had left. That is wrong when a larger one ends just after it.

| Call, in step 3 | Looks | Words | Pages cleared |
| --- | --- | --- | --- |
| `pages_clean(w)` | w | 0 | (w + 64) / 65 |
| `clean_up`, at a tick: w = 32,768 and 15 stacks of 4 pages | 32,768 | 30 | 505 + 60 |
| `petal_start`, limit L: for its stack, beside the table of step 1 | | | 4 more |

*The attack* (`tests/secrets.nn`): a petal of up to 256 MiB has a secret in all its pages, its
registers and a message, and ends, beside a neighbour that never gives way. Before, the test
found all of it, however long it waited: 33 million words, the registers, the message, and
the page tables that say where it was. Now it finds nothing after the ticks above, not even
with a hostile petal that comes, dirties 600 pages and ends at every tick (1 GiB, 392 ticks), or
with a petal of 256 MiB that ends a tick after one of 24 KiB with the secret: 9 ticks would do for
the small one alone, and then its secret is still in 1,024 words; after 137 it is gone. The
cleaner has just passed by its pages in each case, which is the worst place.

*Tested:* every state of the machines of step 2 again, how many of the pages nobody has are
clean now a part of it, and cleaning one page a step like any other: 234,538 states, 9,571,843
steps (before 48,423 and 2,051,739). Where it counts which page is which, and where the search
and the cleaner go on: 5 pages, one look a step, 191,810 states (once by hand also 6 pages:
2,059,573 states, 58,567,206 steps); the old machine of 6 pages with none of them ever dirty,
18,883. A dirty page is filled with ones first, so what is read from it
or not cleaned shows. 1.2 million random steps with 75,197 slices of cleaning among them, of 1
look to 65,536 (the seeds of step 2); 300,000 steps of whole lives with the kernel's stacks.
The cleaner by itself: each page is compared before and after a slice, with every pattern of
up to 5 pages, every start and 96 amounts of work (157,536 slices). 24 more planted mistakes,
all caught, and the 48 before them. In QEMU the kernel finds a petal's secret in 6,149 words
of its memory when the petal ends, and in none after a rest, or after the promised ticks beside
a busy petal: 2 with 128 MiB, 25 with 4 GiB, of which it reaches 3. All of those 3 GiB are clean
89 ticks of the emulator after the start, before the first program runs, and at the end it finds
only zeros in all its pages.

*For real machines later:* a slice also pushes data of others out of the processor's caches: who
has 2 MiB of its own there reads them 0.01 to 0.06 ms slower after it. Writing the zeros past
the caches (the instruction `movnti`) would end that and make a slice 2.7 times faster (0.08 ms
where the plain way takes 0.21; tried once by hand on this Xeon). But a page that is cleaned
to be used at once is then 3.5 times slower, so there would be two ways to clean; and the
emulator shows no difference. So not now.

*After a review* (25 Dec 2026) by a helper that had not seen the code before. It planted 17
mistakes of its own, of which 14 went unnoticed, and three things were wrong. The time above. A
message stayed in the kernel's table after it was taken, until the next one came or the petal
ended. And where the loader calls one address both memory and not memory, the page map could lie
there: now it goes behind whatever is in the way, or the start is refused (1,000 random maps
against a look at every place there could be). Each has a test now, and 21 more mistakes are
planted (93 in all, all caught). New tests run the kernel's own `trap.s`
as a Linux program (`tests/trap.nn`: without two lines in it, a petal that has set the direction
flag makes the kernel clean backwards, over a neighbour's page) and petals above 1 GiB
(`tests/above.nn`). `boot.s` no longer keeps what a loader may have left on: no `syscall`, no
`sysenter`, no breakpoints, and no local descriptor table. After a reset that table is, as far as
we know, all memory from 0 to 64 KiB, so a program could ask the processor (`lar`, `lsl`, `verr`)
what is there; the manual could not be opened from the build machine to read it again, and
loading none is right either way. Not looked at: what a loader leaves in the local interrupt
controller and in the registers for memory types.

*Not covered:* a line a petal prints holds the clock while it goes out (rule 10): 256 characters
take about 22 ms on a real serial port (115,200 bits a second, 10 for each), more than two ticks,
and whoever may print can do it again and again, though it pays with its own time. The emulator
takes them at once. This waits for a serial port that is written to at the ticks, or by a petal
of its own. How long a tick takes tells a careful neighbour that some petal has ended, and
roughly how large it was. The stack for hardware errors (non-maskable interrupts) is not cleaned;
none comes in the emulator. The HawkEye paper could not be opened from the build machine; only
its idea is used, and every number here is our own.

**4. A search with an end** (rule 10): the counts for every 2 MiB, blocks of its own for each
petal. The counts are of free and of dirty pages, so the cleaner of step 3 passes over blocks
with nothing to clean. No lists inside free pages: they would hold more than zeros, and are what
attackers change first. Loading a program and giving its memory back also get a bound, in slices
if need be. Attack: a petal that takes and gives so that every search is the longest one.

**Done, 25 Dec 2026** (`core/blocks.nn`; `pages_clean` in `core/pages.nn`; `space_give` in
`core/spaces.nn`; `space_end` and `give_back` in `core/ends.nn`; `hw_let_in` in `core/program.nn`).

*What must always be true:* (a) for every block of 512 pages, the count of its free pages is the
number of its bytes that say free, and the count of its dirty pages the number that say dirty.
One function, `page_set`, writes both, and nothing else writes a byte. (b) A petal that has
ended keeps its place, its promise and its rights to send until its last page is back: what is
not back yet is exactly what its tables still lead to, because each entry goes with its page.
(c) Who ended first gives back first.

*If a count were wrong* (a mistake, or a bit of memory that turned over): the byte decides what a
page is, the count only where to look. Too low, and pages are not found: a petal may be refused
a page it was promised, or a dirty page stays dirty, with what is in it. Too high, and the search
goes into a block that has none: the petal is refused, each time it asks, though there are pages
in other blocks. Never does anyone get a page that somebody has (3,888 wrong counts tried: 690
times a refusal though there was a page). The kernel could count such a block again and go on. It
does not, on purpose: no order of calls we tried makes a count wrong, a bit that turns over can hit
the bytes or a page table as well, and a repair in silence would hide a mistake of ours. What can
happen is a refusal, or old data that stays in a page nobody has. The tests compare the counts with
the bytes again and again (below).

*The search:* a petal goes on in the block of the last page it took. When that has none, it gets
the next block in which nobody has a page; when there is no such block, memory is short and it
gets the next that has one. Clean pages come first, as step 3 promised.

| Way, for 4 GiB | Looks at worst for a page | What has to agree with the bytes | Price |
| --- | --- | --- | --- |
| One after another (before) | 1,048,576 | nothing | 8 to 10 ms |
| Two counts for every 2 MiB (chosen) | 2,048 + 512 + 10 = 2,570 | a word for each block, 16 KiB | 0.02 to 0.04 ms; for 64 GiB 0.3 ms |
| Three levels: counts for every GiB as well | 4 + 512 + 512 + 12 = 1,040 | the same and a word for each GiB | a second sum that must agree. For 64 GiB 1,100 looks: comes with that much memory (step 6) |
| A bit for each page, one for each block, and the processor's search for a bit | 32 + 8, and 10 | two bits for each page and two for each block, 256 KiB | what each page is stands there twice |
| A list of free pages, written into them | 1 | the list, in the free pages | they no longer hold only zeros (rule 6); it cannot say which pages lie together |
| The same list beside the bytes | 1 | 4 bytes for each page, 4 MiB | a page that is given twice makes it a ring; nor can it say which lie together |

The goal is half a millisecond in all, and 0.04 ms is far below it, for one word a block that one
function keeps. The faster ways cost more truths for time nobody misses yet.

*Giving back:* `space_give` does a slice at each tick and when the kernel has nothing else to do.
A look at an entry of a table is 1, a page given back 8 more, and a slice ends at 9,732. It
begins at the top each time and finds its place by the entries that are gone, at most 1,540
looks, so it gets 8,192 further. A petal with t tables and h other pages takes 520 t + 8 h. What a
slice takes is taken from the 32,768 of the cleaner at the same tick, so a tick has one bound.

| Way | The clock waits | Price |
| --- | --- | --- |
| All at once (before) | 3.5 to 6 ms for 256 MiB, 60 ms and more for 4 GiB | |
| In slices; the tables say what is left (chosen) | 0.17 ms | at most a sixth of each slice repeats looks; the place and the promise of 256 MiB come back after 0.7 s on a busy machine |
| In slices, and a number for each petal that says where it stopped | 0.14 ms | nothing is repeated; but were the number wrong, pages would be lost or given back twice |
| By the byte map: every page that names the petal | 0.1 ms, in slices as well | N looks for the smallest petal, 1.3 s for 4 GiB; a page that is in no table would go back unnoticed |

*Loading:* after each page the loader lets the clock tick. So the clock waits for one page and its
tables only: at worst five searches (the first time; four after it), five pages cleared and one
copied, 0.1 to 0.2 ms. A petal of L pages takes at most (L - 1) (N / 512 + 522) looks to find them,
9 L + 93 more for its tables and the file, and L - 1 cleared pages, plus what the ticks do
meanwhile (counted for 64 pages in 4 GiB, each in a block of its own: 162,468, and 162,579 is the
bound).

| Way | The clock waits | Price |
| --- | --- | --- |
| All at once (before) | 55 to 72 ms for 256 MiB | |
| The clock may tick after each page (chosen) | for one page | nobody else has a turn until the petal is ready: 0.1 ms for 64 pages, 1.2 ms when these are the only ones left and far from each other, 70 ms for 256 MiB |
| The same, and the others have their turns | for one page | the new petal's neighbours could run before the kernel has said who may send to whom; needs a start in two steps |
| In slices at the ticks, like giving back | 0.1 ms | where it stopped is kept for each petal, and a file is refused when nobody asks any more |

This is enough while only the kernel starts petals, from files of its own. **Missing:** when a
petal may ask for a start, the kernel must take turns with the others while it loads.

*When a petal's data is gone,* the formula of step 3 with both parts. The petals that ended before
it and itself have t tables and h other pages; after that D pages are to be cleaned, in k blocks,
those counted that others leave when they end meanwhile; N pages are N / 512 blocks:

    (520 t + 8 h) / 8,192 ticks, rounded up, until all is given back; then
    (N / 512 + 512 k + 65 D) / 32,768 ticks, rounded up, and one more
    (23,036 and not 32,768 while others go on giving back)

A round of the cleaner is a look at the count of each block, at the pages of those with something
to clean, and for each page cleaned one more at the count and 64; a slice may begin with one look
at a count more, which is less than a tick in all. Whatever others do, D is N at most and k is
N / 512, and 15 petals have at most 182 tables each (above, the tables; with step 5 a few more, see
there). The cleaner does not wait
for the first part to end, so it is sooner than this: 152 ticks for 256 MiB in the test, not 207.

| Memory | What has ended | Ticks at most | In step 3 |
| --- | --- | --- | --- |
| 128 MiB | a petal of 256 KiB, and nothing else meanwhile | 3 (30 ms) | 2 |
| 4 GiB | a petal of 256 KiB, and nothing else meanwhile | 3 (30 ms) | 33 |
| 4 GiB | a petal of 256 MiB, and nothing else meanwhile | 73 + 134 = 207 (2.1 s) | 160 |
| 4 GiB | a petal of 256 KiB, and one of 256 MiB just after it | 1 + 190 = 191 (1.9 s) | 161 |
| 128 MiB | whatever others do | 203 + 95 = 298 (3 s) | 65 |
| 4 GiB | whatever others do | 1,195 + 3,006 = 4,201 (42 s; with step 5 4,331, 43 s) | 2,080 |

Small petals are gone sooner, large ones later: step 3 counted only the cleaning, and the clock
stood still while pages were given back. On an idle machine 256 MiB take about 60 ms.

| Call, at worst | Looks: at bytes, counts, entries | Pages cleared | Time |
| --- | --- | --- | --- |
| `page_take` | N / 512 + 522 | 1, when no clean one is left | 0.02 to 0.04 ms for 4 GiB |
| `page_give`, `page_share` | 4 and 6 | 0 | 0.0001 ms |
| `space_add` | 4 (N / 512 + 522) + 12 | 4 | 0.1 to 0.2 ms |
| `space_share` | 7 (N / 512 + 522) + 28 | 7 | 0.2 to 0.3 ms |
| `pages_clean(w)` | w, and 2 for each page | (w + 64) / 66 | 0.25 to 0.43 ms for w = 32,768 |
| `give_back(w)` | w, and what 8 for each page stands for | 0 | 0.09 to 0.17 ms for w = 9,732 |
| `clean_up`, at a tick | 32,768 with what is given back, and 15 stacks | 60 + 497 | 0.3 to 0.47 ms; with most to do 0.34 to 0.57, single ticks 0.8 |
| `petal_start`, from one moment the clock may tick to the next | 5 (N / 512 + 522) + 30 | 5, or 4 for the stack | 0.1 to 0.2 ms |

Times are from the 2.3 GHz Xeon above, which was slower that evening than when step 3 was
measured (its slice of cleaning, 0.24 to 0.31 ms then, took 0.33 to 0.41 just before this step).
The usual page costs more than before, because one more number is kept: a clean one 0.09 to 0.1
microseconds (0.07 to 0.08 before), and 65,732 of them loaded 57 to 67 ms (55 to 57 before).

*The longest tick* comes when 15 petals have ended since the last one and the pages lie far from
each other: 0.34 to 0.57 ms on average, by the hour (`fast.sh cost`). So it is about half a
millisecond, the goal of rule 10, and not surely below it. Three quarters of the work would do that
on average, and then what a petal leaves would stay in memory a third longer. We keep the work: a
tick has 10 ms, such a one is rare, and what is promised is the bound in looks.

*The attack* (`tests/search.nn`), on 4 GiB with every page in use. A petal that has a page in each
block gives one back and takes one, so that the page left always lies just behind the place where
the search goes on: before, 1,048,579 looks each time, 1,047,567 on average; now 2,570 at most,
in all four ways tried. And what a petal can do today, start and end again and again while the
64 pages it may have are the only ones, far from each other: before, the clock waited for
1,049,151 looks at every start; now for 12,871 at most, and for 2,311 when it ends.

*Tested:* the counts against the bytes in every state, after each step of the whole lives, after
every eighth random step and at the end of the attack on the search. Every state of the
machines of step 3 again, with blocks of 2, 4 and 512 pages, and of new ones in which a petal that
ended gives back one page a step while the other goes on: 549,463 states, 15,125,555 steps (once
by hand also 5 pages in every detail with such ends: 713,871 states, 7,843,753 steps). 1.2 million
random steps with 309,093 slices of giving back, of 1 to 8,192 looks, and 75,084 of cleaning
among them (the seeds of step 2); 300,000 steps of whole lives with 44,960 slices and 30,312
ticks in the middle of a start (seed 20261225). Every pattern of free, dirty and used pages on
small maps, with every place to start (58,000), where the page must come from the right block;
472,608 slices of cleaning. A secret is gone within the promised ticks in seven cases, also beside
a hostile petal that ends at every tick, and when 60,000 pages of another were left to clean before
it (121 ticks of 123). The worst tick, when 15 petals have ended since the last one, does the work
of 36,464 looks (`tests/ticks.nn`; its bound is 32,768 and 60 pages of the kernel's stacks at 64,
36,608), and none does less than promised while there is enough to do. 37 more planted mistakes, 130
in all, all caught. In QEMU, new: the clock must go on ticking while the hostile file gets 20,000
pages, and when it is loaded again at once, those ticks must give back what the first one had.

*The plan corrected:* a petal leaves "at most one half-used block" only when the blocks it got were
clean all over. Clean pages come first (step 3), so it leaves a block for another when only
dirty pages are left there. And "in slices if need be" was needed for the end of a petal; the
loader needed no slices, only a moment for the clock after each page.

*Not covered:* when memory is short, no block is nobody's, and each search that must change its
block finds that out again by looking at every count: 2,570 looks on average, not only at worst (a
count of such blocks would end that, one more truth). While a petal is put together its neighbours
have no turn. More than 4 GiB. A line that is printed still holds the clock (step 3). The times
are measured, not proved: the bounds are in looks.

*After a review* (28 Dec 2026) by a helper that had not seen the code before. It found no fault in
the kernel's code, though it ran the whole kernel as a Linux process, with a tick at every chance,
290 maps of memory and 88,070 petals started at random. But of the 38 mistakes it planted the tests
let 19 through, 15 of them the whole kernel too, and eight sentences here and in decision 313 were wrong
or too strong; they are corrected where they stand. The 19 are planted now (151 in all, all caught):
damage found in the middle of giving back, pages that are in no table any more, ticks in the middle
of a start, the least and the most that a tick must do (`tests/ticks.nn`), a real tick, its registers
and the stack it is on (`tests/trap.nn`), memory full of rubbish at the start. The stack the kernel
itself runs on has a mark at its end like the others: 12 KiB instead of its 32 would have run over
the task state segment, and every test would have passed. In the emulator the hostile file now comes
a second time at once, and one trial no longer fails when the clock ticks just as a petal ends. And a
test that was stopped from outside no longer counts as one that caught a mistake.

**5. Memory on request** (rules 5, 9, 10). Two calls: more pages, and give them back. The kernel
chooses the address, the limit decides, a page never comes with the right to run. In batches, so a
program's own memory manager seldom asks. This is what lets ordinary Nunn (text, lists, maps) run
in a petal. Attack: give back what is not yours, twice, in the middle of a page, and go on using
it.

**Done, 28 Dec 2026** (`core/heap.nn`; calls 9 and 10 in `core/gate.nn`; a right for both).

*What must always be true:* what a petal has asked for is one piece, its heap: h pages from 256
GiB into its part on. They are there, its own, to be changed and not to be run, nothing is behind
them, and there are h / 512 + h / 262,144 tables for them (each rounded up), no other. A page that
went back reaches nobody, and is not cleaned, before the processor has forgotten the way to it;
and it is clean when the call is over.

| Call | Answers | Refused (-1), and nothing has changed |
| --- | --- | --- |
| 9, more memory: 1 to 8 pages | the address of the first, right behind the last ones; all hold zeros | any other number; more than the petal may have, their tables counted; more than its part has room for (256 GiB in all); without the right |
| 10, the last 1 to 8 pages back | the address where the heap ends now; what was in the pages is gone | any other number; more than there are; without the right |

*The place.* The kernel always takes the next one. So a program says how many and never where, and
most of the attack cannot be said at all: there is no call by which it could name its stack, its
file, a shared page, the kernel, an address that is none, the middle of a page, or one page twice.
As in step 1: what cannot be said needs no check. One number for each petal is kept, h. Were it
wrong (a mistake, or a bit that turned over), no page of another petal would change: of 222 wrong
ones tried with both calls the kernel notices 122 at once and stops, 9 when the petal ends, and
with the other 91 all pages come back. Of 512 wrong in many bits, one for each entry of the
petal's top table, call 9 refuses all, and call 10 stops the kernel at once for all but the
petal's own entry.

| Way | A program says | Looks for a place, 4 GiB | Tables for h pages | Price |
| --- | --- | --- | --- | --- |
| One piece that grows and shrinks at its end (chosen; WebAssembly's memory grows so) | how many | none | h / 512 + h / 262,144 + 2 at most | a page in the middle goes back only with all behind it |
| The program says where, the kernel looks whether that is free (as seL4 does) | where and how many, in both calls | none | up to h: a page in every 2 MiB | the whole attack can be said, and each check must be right; for each page that goes back 512 looks whether its table is empty now, or a count for each table |
| The kernel finds a free place (as Linux does) | where, to give back | 1,048,576, or a tree that has to agree with the tables | up to h | the search that step 4 did away with |
| The kernel takes the next place and never one twice | where, to give back | none | up to h | after 67 million pages, about a minute of asking and giving back, there is no place left |

A table for each page is not only waste: an ended petal gives back 520 looks for each table, so
all memory in such heaps would take 33,792 ticks instead of 1,325 (below), 5.6 minutes. The price
of the chosen way is small while a limit is a promise: what a petal gives back stays promised to
it, so nobody else could use a page from the middle either. When promises are lowered (step 7)
that changes.

*How many at once* follows from the bound. A new page needs a search and at worst a clearing, and
n pages can need two new tables, for the next 2 MiB and the next GiB (the plan said three; the
third is there because every petal has a stack). Beside the searches each page takes 9 looks:
twice whose space it is, the three entries on the way, whose table each of them leads to, and its
own place. And 3 to begin with: whose space it is, what the petal has and what it may have. That
is

    (n + 2) (N / 512 + 522) + 9 n + 3 looks, and n + 2 pages cleared, each worth 64

A tick may do the work of 32,768 looks, about half a millisecond. For 4 GiB ten pages would stay
below that; it is eight, 32 KiB: 25,775 looks and ten pages cleared, the work of 26,415. (With 64
GiB one search alone has 33,290, so the third level of counts of step 4 must come with that
memory.) To give back and clean a page takes 14 looks (four entries, three times whose table, four
in `page_give`, three to clean it), a table that goes with it 7, and there is 1 to begin with:
with two tables 14 n + 15 looks and n + 2 pages cleared, for eight pages the work of 767.

| Measured (`sh kernel/tests/fast.sh cost_calls`, 2.3 GHz Xeon as above; without the way into the kernel and out of it) | Time |
| --- | --- |
| Eight pages more, clean ones | 2.1 to 2.3 microseconds |
| Eight pages more, all to be cleaned first | 6.2 to 7.4 microseconds |
| Eight pages back, and cleaned | 4.9 to 6.2 microseconds (1.3 of them without the cleaning) |
| The worst call we could make: 4 GiB in use but for ten pages, each in a block of its own where the search looks last, all to be cleaned first, and two tables to make | 0.17 to 0.2 ms, the longest of 64 0.21 to 0.26 ms (once 0.4 and once 0.64: others share this processor) |

Interrupts are off during a call and come in as soon as it is over, so a petal that calls again
and again delays a tick by one call at most. It pays for its calls, as for all its time. At the
tick giving back and cleaning do the same work as always, whatever it does.

*All or nothing.* The kernel works out first how many pages and tables it would be, and compares
that with the limit. What is below the limit is there (step 2), so after that nothing can run out
in the middle, and nothing has to be undone. If a page is not there all the same, a count or a
promise is wrong, by a mistake of the kernel: it stops. (Step 4 said a wrong count means a
refusal. For memory on request it means this.) It stops as well when a table on the way is not
this petal's; it looks before it reads or writes in it. A table goes back with the last page it
led to: the one whose entry was the table's first, for nothing is behind it.

*What the processor may still know.* It keeps what it found in page tables: the way to a page
(TLB), and in caches of their own the way through the upper tables, also for addresses it only
guessed. When a page goes back while its petal runs, both may lead there still. The strictest
reading is that everything the tables said at any moment since the processor last forgot may still
be used, for any length of time. Tried on a machine with three pages left: one call later the page
table that went back was a page the petal could write. A processor that still took it for a table
would have read there whatever the petal wrote: all of memory. So before a call that takes pages
away ends, the processor is given the top table anew (a write to CR3), after the last entry is
gone, with interrupts off all the while. The kernel uses neither global pages nor process context
identifiers, so this empties all that is kept: the TLB and those caches.

| Way | Forgets | Price |
| --- | --- | --- |
| The top table anew, once a call (chosen) | everything, whatever was taken away | all else must be looked up again too, as after every change of turns; no new instruction |
| `invlpg` for each page | that page, and all those caches | eight a call; one more instruction, and an address for each that must be right |
| Nothing until another petal's turn | in time for others, not for the petal itself | the attack above; and the cleaner may have called a page clean that the petal still writes to |

(Intel's manual, volume 3, 4.10.4.1 to 4.10.4.4: read on 28 Dec 2026 in a copy on the web,
xem.github.io/minix86, through a tool that gives extracts, so not whole and not the newest
edition. "MOV to CR3" with CR4.PCIDE = 0 invalidates all entries of the TLB but global ones and
all those of the paging-structure caches; an entry that becomes present needs nothing; frames
"should not be reallocated for another purpose until the appropriate invalidations have been
performed", and time alone does not make the processor forget.) New pages need nothing: the way to
a place that was empty is not kept, and what was there before was forgotten in the call that took
it.

*Who cleans what goes back.* The petal, in its own call and its own time, as soon as the processor
has forgotten the way. So what was in the pages is gone when the call is over, and nobody waits
longer because of it. Until a review on the same day the kernel's cleaner did this at the ticks.
Then a petal with 15 pages at most that lives on, asks and gives back 100 times between two ticks
kept every page of 1 GiB dirty, for as long as it liked: what a petal of 64 pages that had ended
had left was gone after 396 ticks, not after 1. (In 4 GiB it can be 66 N / 32,768 = 2,112, 21 s.)
Nobody paid for that work of the cleaner, a slice at each tick, and the others found no clean page
any more. The same petal could also use up one block after another and leave a page in each: 2,030
pages in 2,006 of the 2,013 blocks of 4 GiB, in less than a second, and step 6 would have found no
large page. Now such calls leave them in four blocks, for what it gives back is clean again and it
stays where it is.

| Way | The secret of 64 pages, as above (3 ticks are promised) | Eight pages back | Price |
| --- | --- | --- | --- |
| The call cleans what it takes back (chosen) | gone after 1 tick | 5 to 6 microseconds, whatever others do | an idle machine would have cleaned them for nothing |
| The cleaner does it, at the ticks (before) | 396 ticks | 1.3 microseconds | who makes the work does not pay for it, all others wait, and whole blocks go |
| The same, but dirty pages are taken before clean ones | 1 or 2 ticks | 1.3 microseconds | eight more take 6.4 microseconds and not 2.1 as long as anything is dirty anywhere, which tells every petal that another has ended; and petals leave their own blocks for dirty pages elsewhere, which steps 3 and 4 avoid |
| The same, but a petal stays in its block while that has a page, clean or dirty | 2 ticks; more than 3 beside one that gives back 1,600 pages | 1.3 microseconds | not enough |

So D in the formula of step 4 counts what petals leave when they end, and nothing else. A heap
also makes the end of its petal longer, by its tables: 15 petals have at most 182 + 2 tables each,
and one for each 512 and each 262,144 pages there are. So the longest time of step 4, whatever
others do, is 1,325 + 3,006 = 4,331 ticks for 4 GiB (43 s, not 42), and 209 + 95 = 304 for 128 MiB
(3 s, as before).

*The attack.* Before this step the gate refused both numbers: a petal could not ask, which is what
was missing. The attack succeeds against the simplest wrong version, the same without the write to
CR3. In a stand-in for the emulator (the whole kernel as a Linux process, not QEMU) that keeps old
ways until CR3 is written, `programs/attack.nn` (34) then found something 4,956 times in pages
that should have held only zeros, and the honest `programs/primes.nn` its own old numbers. (Since
the pages are cleaned in the call, the kernel stops there instead: the petal has written by the
old way into what is a page table by now.) In this version: 25 wrong ways to say it are refused
(31); a fault comes at the first look at a page that went back (31), and when it runs what it
wrote (32); without the right both calls are refused (33); there are only zeros in every new page
while it gives back and asks again, across the end of a page table, ten times and for five ticks
at least (then it goes on without a look until its time is over, 34); and beside one that asks and
gives back without end (36) the secret of a petal that ended is gone in the time promised without
that one. With the cleaner doing the petal's work 6,145 words of it were left then (in the
stand-in, 128 MiB).

*Tested,* like the steps before:
- Every state of tiny machines with the two calls beside all other steps, 1 to 8 pages and 247
  wrong numbers in each (`tests/asking.nn`): 512,721 states, 15,222,805 steps, with ends at once
  and page by page; also where a heap comes to the end of a table for 2 MiB, of one for a GiB and
  of the petal's part, and for one petal with which page is which. The states of step 4 as before,
  549,463.
- 1.1 million random steps more against the model (seeds 20261228, 314, 2718281), in which petals
  ask or give back 611,242 times: 401,818 pages came, 299,421 went, the largest heap had 1,168.
  300,000 steps of whole lives, in which 30,460 pages came through the gate.
- The bound on purpose (`tests/heap.nn`): 1,024 times the worst call, 23,727 to 25,556 looks and
  ten pages cleared, 127 looks and ten pages cleared to give them back. And a heap of 1 GiB and
  100 pages up and down, each address and each table looked at, with the marks in the tables that
  the processor sets when it uses them. What is written is counted too since the review: never
  more than was looked at. (Not counted is the copying of a file's pages when a program is
  loaded.)
- That the processor is told, once, only after the last page and the last empty table have gone
  from the tables, and before any of them is cleaned: the tests look at that very moment. And that
  CR3 is written then, whatever was in it.
- A secret in pages that a petal gives back and lives on (`tests/lives_on.nn`): 8, 5,000 and
  65,536 pages, nowhere when the last call is over. And one in 64, 5,000 and 65,536 pages of a
  petal that ends beside one that asks and gives back all the time, 8 pages or 1,600: gone after
  the ticks promised without that one, though it could have used every page of memory before. And
  one that keeps 256 pages, with 200 such calls for each, has them in one block (246 when the
  cleaner did the work).
- 170 wrong entries on the way through a heap of one page or two, with both calls: nothing of
  others changes, in the byte map or in a page. 160 are noticed at once. Ten lead to another page
  or table of the petal's own, which the kernel cannot tell from the right one: that is noticed
  when the petal ends, and until then it can reach a page that went back.
- The gate by itself (`tests/gate_test.nn`): each right a bit of its own, each number the kernel
  keeps for a petal a word of its own, who pays for a call; and the calls by the real way in and
  out (`tests/trap.nn`).
- 58 planted mistakes (`tests/planted_heap.py`), each caught by the test meant for it; with those
  of the steps before 209. And once by hand every number, comparison and statement of the new code
  changed, one at a time: 154 changes before the review and 188 after it, in what it had led to.
  That showed five gaps in the tests, closed now, and two lines that did nothing, gone now; the
  others that no test noticed change nothing.
- In the emulator, with 8 MiB, 128 MiB (with the processor's guards and without) and 4 GiB: the
  hostile programs above, 31 to 34 each beside a program that needs memory (it finds the 12,251
  primes below 131,072 in 32 pages, gives them back and asks again); beside the one that asks and
  gives back without end (36) nothing is left of an ended petal's secret after the 11 to 13 ticks
  promised; and the look for a secret in all memory while the petal that has it lives: 4,096 words
  before it gives its pages back, none after. And two starts in which the kernel damages a petal's
  page tables itself: it says so and stops.
- Once by hand, in the stand-in: 42 runs with other seeds, amounts of memory and clocks, some with
  a tick during every call: 45,067 petals of every kind, started at random. 3,872 of them asked,
  wrote, looked and gave back at random until they were done, 4,252,965 pages in all: each page
  was empty when it came and kept what was written there. The stand-in remembers every page it has
  shown since the last write to CR3, as a processor may, and in the last 24 runs every page table
  it came through: all of them must still be the petal's own, at every tick or at every trap, and
  they were. Without the write to CR3 it stops at the first. Then the same on the code as it is
  after the review, with petals that also send each other messages and print lines from the memory
  they asked for: 80 runs with 8 to 47 MiB, 24,168 petals, 1,357,826 pages by the 1,482 that asked
  until they were done, 10,558,729 traps, and nothing found.

*The steps before, corrected:* a slice of giving back can do more than 8 looks' worth too much: a
page and the tables above it can each be the last entry of theirs. That is 24 with the petals the
kernel makes now, and 32 were one to have a page in the last GiB of its part. The cleaner has that
much less at the same tick, so the bound of a tick holds. And a program file may no longer ask for
the upper half of its part.

*Not covered:* giving back from the middle, see above. A memory manager in the program: this is
only what it asks. When memory is short every search is the longest (step 4). *How long a call
takes tells a petal something about the others:* eight clean pages come in 2 microseconds, eight
that must be cleaned first in 6, and a search is longer when others' blocks lie in its way. A
petal has no finer clock than the tick, but it can count how many calls a tick has room for. It
can no longer use up more clean pages than it may have, so this shows most when memory is nearly
full or a large petal has just ended; giving back takes as long whatever others do. More than one processor:
the others would have to be told too. How long it takes to find all ways again after a write to
CR3 was not measured: a program may not do that. What AMD's manual says about it was not read.

*After a review* (28 Dec 2026) by a helper that had not seen the code before. It found no fault
that a program can reach. Two show only when the kernel's own memory is damaged already:
- A wrong entry in the tables of a heap could lead call 10 to the petal's own top table. There it
  took away the entry of the kernel's own part, and then gave that table to the processor: the
  machine would have started again in silence. Now an entry goes only when its page was the
  petal's, and the kernel stops before the tables are used again.
- Call 9 did not look whose tables it came through, as call 10 does. Of 60 wrong entries it
  noticed 6; with 30 it wrote into pages that were not the petal's tables, the kernel's own among
  them, and in three of these another petal saw the new page. Now it looks before it reads or
  writes. That takes 9 looks a page instead of 6 (and one for each new table); the bounds of
  `space_add`, `space_share` and of loading a program stay what they were.

And three things were missing. A living petal could hold up the cleaning for all others (above,
"who cleans what goes back"). A petal's part ends after 256 GiB of heap, and behind that call 9
would have stopped the kernel instead of refusing; no petal can have so much yet. And of 44
mistakes that the review planted the tests let 16 through, 13 of them the whole kernel too: nobody
compared the rights with each other, nor the places of what the kernel keeps for a petal, or
looked at the instruction that makes the processor forget, at who pays for a call, at lines
printed from memory that was asked for, at the tables of more than 1 GiB; and what is written was
not counted. All 16 are planted now, and ten more for what is new or was found on the way. Five
sentences here and in `docs/kernel.md` were wrong or too strong; they are corrected where they
stand.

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

- The whole kernel for one processor family under 5,000 lines (today about 2,300), no file
  above 200. seL4 is about 9,000 and has been proved; Linux is tens of millions.
- One idea a file, a first line that says what the file is for, names in plain words.
- Every rule above is a line in `tests/rules.nn` or beside it, and a test that fails says
  its number.
- Tests are not proofs. A real proof is years of expert work: one of seL4's security proofs
  took about 51 person-months. What we can do is check **every** order of all calls on tiny
  memories (`tests/states.nn`), beside the random tests.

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
