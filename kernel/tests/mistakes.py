#!/usr/bin/env python3
"""Plants mistakes in a copy of the kernel's memory code, one at a time, and sees that the
tests catch each of them: tests that never fail say nothing.

    python3 kernel/tests/mistakes.py          # all of them
    python3 kernel/tests/mistakes.py shared   # those with "shared" in their name

It fails when no test notices a mistake, and also when the text to change is no longer
there exactly once: whoever changes that code changes the mistake with it."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
NUNNC = os.environ.get("NUNNC", str(HERE.parent / "compiler" / "target" / "release" / "nunnc"))
PAGES, SPACES, PROGRAM, TASKS = "core/pages.nn", "core/spaces.nn", "core/program.nn", "core/tasks.nn"
LOADER = "x86-64/multiboot.nn"

# no mistake at all: every test must pass, or what follows means nothing
NONE = ("nothing is wrong", PAGES, "let FREE = 16", "let FREE = 16")
# (what is wrong now, file, the text there, the mistake)
MISTAKES = [
    ("a table is marked as the petal's own page", PAGES,
     "hw_poke8(page_map + p, kind)", "hw_poke8(page_map + p, own(hw_and(kind, 15)))"),
    ("a page can be taken as anything", PAGES,
     "if pages_left() == 0 or not page_use(kind) or", "if pages_left() == 0 or"),
    ("the search ends one page early", PAGES, "    for i in 1..page_count {", "    for i in 1..page_count - 1 {"),
    ("a page comes with its last word uncleared", PAGES, "hw_fill(p * 4096, 0, 4096)", "hw_fill(p * 4096, 0, 4088)"),
    ("any page can be shared", PAGES, "if page_kind(at) != own(writer) or", "if"),
    ("the reader is named as the writer", PAGES, "16 * writer + reader)", "16 * reader + writer)"),
    ("a page is shared with nobody", PAGES, "reader < 1 or reader > 15", "reader > 15"),
    ("anyone can give a shared page back", PAGES, " or a != who and b != who { return false }", " { return false }"),
    ("a shared page is nobody's when one of the two gives it back", PAGES, "left = own(a + b - who)", "left = DIRTY"),
    ("a shared page stays with who gave it back", PAGES, "left = own(a + b - who)", "left = own(who)"),
    ("a table counts as a shared page", PAGES, "kind != own(who) or a == 0 or b == 0 or", "kind != own(who) or"),
    ("the middle of a page is taken for the page", PAGES,
     "    if hw_and(at, 4095) != 0 or page_of(at) >= page_count { return 0 }", "    if page_of(at) >= page_count { return 0 }"),
    ("a page behind all memory is looked at", PAGES, "page_of(at) >= page_count { return 0 }", "page_of(at) > page_count { return 0 }"),
    ("a page that comes back is not counted", PAGES, "    if left == DIRTY { pages_dirty = pages_dirty + 1 }\n", ""),
    ("an own page is taken for a space", SPACES, "    if kind > 15 { return 0 }\n    return kind", "    return hw_and(kind, 15)"),
    ("a space for a petal there cannot be", SPACES, "    if who < 1 or who > 15 or page_most(who)", "    if page_most(who)"),
    ("what is there already is written over", SPACES, "    if slot != 0 and hw_peek64(slot) != 0 { return 0 }\n", ""),
    ("a page to change and to run", SPACES, "    if can_write and can_run { return 0 }\n", ""),
    ("the end of a program's part is one page late", SPACES,
     "at >= SPACE_END or hw_and(at, 4095) != 0 { return 0 }", "at > SPACE_END or hw_and(at, 4095) != 0 { return 0 }"),
    ("the reader of a shared page can change it", SPACES,
     "hw_poke64(to_read, hw_or(page, entry_flags(false, false)))", "hw_poke64(to_read, hw_or(page, entry_flags(true, false)))"),
    ("a shared page keeps one name only", SPACES,
     "    if not page_share(page, first, space_owner(reader)) {", "    if first == space_owner(reader) {"),
    ("a refused share keeps its page", SPACES, "        page_give(page, own(first))\n", ""),
    ("whatever an entry leads to is read as a table", SPACES, "    if page_kind(table) != who { return false }", "    if table < 0 { return false }"),
    ("a petal's last table is not given back", SPACES, "    if not page_give(table, who) { good = false }",
     "    if level < 4 and not page_give(table, who) { good = false }"),
    ("a wrong page is given back in silence", SPACES, "                if not page_give(below, own(who)) { good = false }",
     "                page_give(below, own(who))"),
    ("a place that is taken is given to another petal", TASKS, "    if id == 0 or task_get(id, T_STATE) != 0 { return 0 }", "    if id == 0 { return 0 }"),
    ("the place of a petal that waits is free", TASKS, "if task_get(id, T_STATE) == 0 and page_most", "if task_get(id, T_STATE) != 1 and page_most"),
    # step 2: limits and promises
    ("no limit when a page is taken", PAGES, " or page_held(who) >= page_most(who) { return 0 }", " { return 0 }"),
    ("one page more than the limit", PAGES, "page_held(who) >= page_most(who)", "page_held(who) > page_most(who)"),
    ("tables are not counted", PAGES, "            page_held_add(who, 1)\n", "            if kind != who { page_held_add(who, 1) }\n"),
    ("who reads a shared page does not pay for it", PAGES, "    page_held_add(reader, 1)\n", ""),
    ("a shared page goes past the reader's limit", PAGES, " or page_held(reader) >= page_most(reader) { return false }", " { return false }"),
    ("a page that comes back is still counted", PAGES, "    page_held_add(who, -1)\n", ""),
    ("a shared page that one gives back is still counted for it", PAGES,
     "    page_held_add(who, -1)\n", "    if left == DIRTY { page_held_add(who, -1) }\n"),
    ("more is promised than there is", PAGES, " or most - page_most(who) > pages_spare { return false }", " { return false }"),
    ("the old promise is forgotten when there is a new one", PAGES, "    pages_spare = pages_spare - most + page_most(who)\n", "    pages_spare = pages_spare - most\n"),
    ("a promise is cut below what the petal has", PAGES, "most < page_held(who) or", "most < 0 or"),
    ("the kernel takes pages for itself after the start", PAGES, "    hw_poke64(page_books + 8, page_held(0))\n", ""),
    ("the kernel's own pages are promised too", PAGES, "    pages_spare = pages_left()\n", "    pages_spare = pages_left() + page_held(0)\n"),
    ("a petal's place is taken while it lives", SPACES, "page_most(who) != 0 or not pages_promise", "not pages_promise"),
    ("the promise of a petal that ended is never given up", SPACES, " and pages_promise(who, 0)\n", "\n"),
    ("a file goes on asking after its limit", PROGRAM, "        if page == 0 { return false }\n", ""),
    ("a program starts with half a stack", PROGRAM, "        if space_add(space, PROGRAM_STACK + i * 4096, true, false) == 0 { return 0 }\n",
     "        space_add(space, PROGRAM_STACK + i * 4096, true, false)\n"),
    ("the allocator's own books are given out as a page", LOADER, "pages_remove(place, place + size)", "pages_remove(place, place + count)"),
    ("a place is taken before all pages are back", TASKS, " and page_most(id) == 0 { return id }", " { return id }"),
    ("a refused program keeps its memory", TASKS, "    if id == 0 { space_end(place, space) }\n", ""),
    ("a petal gets another limit than it was given", TASKS, "space_new(kernel_space, place, most_pages)", "space_new(kernel_space, place, most_pages + 1)"),
    ("the tables are still in use when they are given back", TASKS, "        hw_use_tables(kernel_space)\n", ""),
    # step 3: nothing left behind
    ("a page that comes back counts as clean", PAGES,
     "    hw_poke8(page_map + page_of(at), left)\n    if left == DIRTY { pages_dirty = pages_dirty + 1 }\n",
     "    if left == DIRTY {\n        left = FREE\n        pages_free = pages_free + 1\n    }\n    hw_poke8(page_map + page_of(at), left)\n"),
    ("what was in memory before the kernel counts as clean", PAGES,
     "            hw_poke8(page_map + p, DIRTY)\n            pages_dirty = pages_dirty + 1\n",
     "            hw_poke8(page_map + p, FREE)\n            pages_free = pages_free + 1\n"),
    ("a dirty page is given out as it is", PAGES, "            if want == DIRTY { page_clean(p) }\n",
     "            if want == DIRTY {\n                pages_dirty = pages_dirty - 1\n                pages_free = 1\n            }\n"),
    ("a page is called clean and nothing was done", PAGES, "    hw_fill(p * 4096, 0, 4096)\n", ""),
    ("a cleaned page is still counted as dirty", PAGES, "    pages_dirty = pages_dirty - 1\n    pages_free = pages_free + 1\n}", "    pages_free = pages_free + 1\n}"),
    ("a clean page is cleaned once more when it is taken", PAGES, "            page_held_add(who, 1)\n",
     "            page_held_add(who, 1)\n            hw_fill(p * 4096, 0, 4096)\n"),
    ("nobody gets a page when only dirty ones are left", PAGES, "    if pages_free == 0 { want = DIRTY }\n", ""),
    ("dirty pages are taken while there are clean ones", PAGES, "    if pages_free == 0 { want = DIRTY }\n", "    if pages_dirty > 0 { want = DIRTY }\n"),
    ("dirty pages are not promised to anyone", PAGES, "    pages_spare = pages_left()\n", "    pages_spare = pages_free\n"),
    ("the cleaner begins at the first page each time", PAGES, "    var left = work\n", "    var left = work\n    clean_next = 0\n"),
    ("the cleaner passes by the page it stops at", PAGES, "        if hw_peek8(page_map + p) == DIRTY {\n            page_clean(p)",
     "        if hw_peek8(page_map + p) == DIRTY and left > 0 {\n            page_clean(p)"),
    ("the cleaner cleans what the kernel has", PAGES, "        if hw_peek8(page_map + p) == DIRTY {\n            page_clean(p)",
     "        if hw_peek8(page_map + p) >= DIRTY and hw_and(hw_peek8(page_map + p), 15) == 0 {\n            page_clean(p)"),
    ("a slice of cleaning ends only when all is clean", PAGES, "    while left > 0 and pages_dirty > 0 {", "    while pages_dirty > 0 {"),
    ("a page cleaned counts as one look", PAGES, "            left = left - 64\n", ""),
    ("looks cost nothing", PAGES, "        left = left - 1\n", ""),
    ("whose turn it is pays for the cleaning", TASKS, "    turn_began = turn_began + hw_time() - began\n", ""),
    ("the clock ticks and no page is cleaned", TASKS, "    pages_clean(CLEAN_WORK)\n", ""),
    ("the registers of an ended petal stay on its stack", TASKS, "if state == 0 or state == 2 { stack_clean(id) }", "if state == 0 { stack_clean(id) }"),
    ("the stack of a petal that waits is cleaned", TASKS, "if state == 0 or state == 2 { stack_clean(id) }", "if state != 1 { stack_clean(id) }"),
    ("a new petal finds the old one's registers on its stack", TASKS, "    stack_clean(id)                         // the one before may have ended since the last tick\n", ""),
    ("the end of a stack is not cleaned", TASKS, "hw_fill(bottom, 0, STACK_SIZE)", "hw_fill(bottom, 0, STACK_SIZE - 8)"),
    ("a message stays when who it was sent to has ended", TASKS, "    task_set(id, T_BOX, 0)                  // what it was sent goes with it\n", ""),
    ("the kernel sleeps while pages are dirty", TASKS, "    if pages_dirty == 0 { hw_wait() } else {", "    if pages_dirty >= 0 { hw_wait() } else {"),
    ("the clock cannot tick while the kernel cleans", TASKS, "        hw_let_in()\n", ""),
]
FAST = [(name, ["sh", "tests/fast.sh", name])
        for name in ("bytes", "promises", "damage", "cleaning", "limit", "secrets", "petals", "states", "steps")]
CORE = [("core.sh", ["sh", "tests/core.sh"])]


def caught_by(mistake, tests):
    """What noticed it, or None; raises when the mistake cannot be planted."""
    name, file, old, new = mistake
    with tempfile.TemporaryDirectory() as there:
        copy = Path(there) / "kernel"
        shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("out"))
        text = (copy / file).read_text()
        if text.count(old) != 1:
            raise ValueError("its text is in %s %d times, not once" % (file, text.count(old)))
        (copy / file).write_text(text.replace(old, new))
        # the likeliest to notice first; all of them only when none does
        for test, command in tests or (FAST + CORE if file in (PAGES, SPACES, PROGRAM) else CORE + FAST):
            try:
                run = subprocess.run(command, cwd=copy, env={**os.environ, "NUNNC": NUNNC},
                                     capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                return test + ": it never ended"
            if run.returncode != 0:
                said = re.findall(r"^FAILED.*|^stopped at line.*", run.stdout, re.M)
                if not said and "Error on line" in run.stdout + run.stderr:
                    raise ValueError("it does not build: " + (run.stdout + run.stderr)[-300:])
                return "%s: %s" % (test, said[0] if said else "it crashed")
    return None


def main():
    chosen = [m for m in MISTAKES if " ".join(sys.argv[1:]) in m[0]]
    # without a mistake each test by itself, the longest first: nothing waits for it at the end
    jobs = [(NONE, [test]) for test in sorted(FAST + CORE, key=lambda test: test[0] != "states")]
    jobs += [(mistake, None) for mistake in chosen]
    began, caught, clean = time.time(), 0, True
    for (mistake, test), (ok, text) in zip(jobs, ThreadPoolExecutor(os.cpu_count()).map(attempt, jobs)):
        if mistake is NONE:
            good = text == "no test noticed it"
            clean = clean and good
            print("ok     without a mistake: " + test[0][0] if good else "FAILED without a mistake: " + text, flush=True)
        else:
            caught += ok
            print("%s %s\n         %s" % ("caught" if ok else "FAILED", mistake[0], text), flush=True)
    print("mistakes: %d planted, %d caught, %d seconds" % (len(chosen), caught, time.time() - began))
    return 0 if clean and chosen and caught == len(chosen) else 1


def attempt(job):
    try:
        who = caught_by(*job)
    except ValueError as problem:
        return False, str(problem)
    return who is not None, who or "no test noticed it"


if __name__ == "__main__":
    sys.exit(main())
