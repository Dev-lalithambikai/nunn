"""The mistakes tests/mistakes.py plants in memory on request (step 5 of docs/kernel-memory.md); those of
the steps before and what each line means: planted.py."""
from planted import PROGRAM, SPACES, TASKS
HEAP, GATE, MESSAGES, CPU = "core/heap.nn", "core/gate.nn", "core/messages.nn", "x86-64/cpu.s"
# the pages of one call: each taken out of the tables, then the processor told, then all cleaned
DROPS = """    for i in 1..many {
        heap_drop(space, 1, HEAP_AT + 4096 * (has - i), who)
        if not give_good { return -1 }
    }
"""
TELLS = "    hw_use_tables(space)\n"
CLEANS = """    while heap_gone != 0 {
        let page = heap_gone
        heap_gone = hw_peek64(page)
        page_clean(page_of(page))
    }
"""
MORE = [
    ("steps", "the processor is not told that pages went back", HEAP, TELLS, ""),
    ("steps", "the processor is told before the pages are gone from the tables", HEAP, DROPS + TELLS, TELLS + DROPS),
    ("steps", "the processor is told while empty tables still hang in the others", HEAP, DROPS + TELLS,
     "    for i in 1..many {\n        let slot = entry_at(space, HEAP_AT + 4096 * (has - i), 0)\n        let page = hw_and(hw_peek64(slot), ADDRESS)\n"
     "        hw_poke64(slot, 0)\n        if i == many { hw_use_tables(space) }\n        hw_poke64(slot, page)\n        heap_drop(space, 1, HEAP_AT + 4096 * (has - i), who)\n    }\n"),
    ("steps", "the processor is told for every page and not once", HEAP, "        if not give_good { return -1 }\n    }\n",
     "        if not give_good { return -1 }\n        hw_use_tables(space)\n    }\n"),
    ("steps", "the processor is told though nothing went back", HEAP, "or many > has { return 0 }\n", "or many > has {\n        hw_use_tables(space)\n        return 0\n    }\n"),
    ("heap", "one call may ask for twice as many pages", HEAP, "let HEAP_MOST = 8 ", "let HEAP_MOST = 16 "),
    ("heap", "a heap begins one page late", SPACES, "let HEAP_AT = 824633720832\n", "let HEAP_AT = 824633724928\n"),
    ("steps", "a petal gets less than none", HEAP, "if many < 1 or many > HEAP_MOST or HEAP_AT", "if many > HEAP_MOST or HEAP_AT"),
    ("steps", "a petal gives less than none back", HEAP, "    if many < 1 or many > HEAP_MOST or many > has {", "    if many > HEAP_MOST or many > has {"),
    ("steps", "a petal gives more back than it has", HEAP, " or many > HEAP_MOST or many > has { return 0 }", " or many > HEAP_MOST { return 0 }"),
    ("steps", "the tables a heap needs are forgotten before it grows", HEAP, " + many + heap_tables(has + many) - heap_tables(has) > page_most(who)", " + many > page_most(who)"),
    ("heap", "the table for the next GiB is forgotten before it grows", HEAP, "return hw_shr(pages + 511, 9) + hw_shr(pages + 262143, 18) }", "return hw_shr(pages + 511, 9) }"),
    ("heap", "a table too many is counted for every half GiB", HEAP, "hw_shr(pages + 262143, 18) }", "hw_shr(pages + 262143, 17) }"),
    ("steps", "a petal is refused the last page it may have", HEAP, "heap_tables(has) > page_most(who)", "heap_tables(has) >= page_most(who)"),
    ("steps", "a heap's pages may be run and not changed", HEAP, "HEAP_AT + 4096 * i, true, false)", "HEAP_AT + 4096 * i, false, true)"),
    ("steps", "the first pages of a heap go back and not the last", HEAP, "HEAP_AT + 4096 * (has - i), who)", "HEAP_AT + 4096 * (i - 1), who)"),
    ("steps", "a table stays when its last page went back", HEAP, "    return i == 0\n", "    return false\n"),
    ("steps", "a table goes back while others of its pages are there", HEAP, "    return i == 0\n", "    return i < 511 and level > 2\n"),
    ("steps", "a page that went back is still in the heap's table", HEAP, "    hw_poke64(table + 8 * i, 0)\n", ""),
    ("damage", "a wrong page in a heap goes back in silence", HEAP, "        if not give_good { return -1 }\n", ""),
    ("damage", "whatever an entry on the way to a heap's page leads to is read as a table", HEAP, "if page_kind(below) == who and not heap_drop(", "if not heap_drop("),
    # found by a review on 28 Dec 2026: what could be wrong, or gone, and no test noticed
    ("damage", "an entry goes from the tables in use though it leads to what is not the petal's", HEAP,
     "    if not page_give(below, kind) {\n        give_good = false\n        return false\n    }\n    hw_poke64(table + 8 * i, 0)\n",
     "    hw_poke64(table + 8 * i, 0)\n    if not page_give(below, kind) {\n        give_good = false\n        return false\n    }\n"),
    ("damage", "call 9 goes through tables that are not the petal's", SPACES, "        if who != 0 and page_kind(table) != who { return 0 }\n", ""),
    ("damage", "call 9 looks whose the last table is and not the ones before it", SPACES,
     "        if who != 0 and page_kind(table) != who { return 0 }\n", "        if level == 3 and who != 0 and page_kind(table) != who { return 0 }\n"),
    ("heap", "a heap goes on behind the end of its petal's part", HEAP, " or HEAP_AT + 4096 * (has + many) > SPACE_END { return 0 }", " { return 0 }"),
    ("heap", "a heap ends one page before its petal's part", HEAP, "HEAP_AT + 4096 * (has + many) > SPACE_END", "HEAP_AT + 4096 * (has + many) >= SPACE_END"),
    ("lives_on", "what a living petal gives back waits for the kernel's cleaner", HEAP, CLEANS, ""),
    ("steps", "pages are cleaned while the processor may still write to them", HEAP, TELLS + CLEANS, CLEANS + TELLS),
    ("steps", "the tables that went back are not cleaned", HEAP, "    hw_poke64(below, heap_gone) ", "    if level < 4 { return i == 0 }\n    hw_poke64(below, heap_gone) "),
    ("messages_test", "who may be written to may ask for memory too", MESSAGES, "hw_or(task_get(to, T_RIGHTS), RIGHT_RECEIVE)", "hw_or(task_get(to, T_RIGHTS), RIGHT_RECEIVE + 512)"),
    ("gate_test", "the right to send to petal 1 is the right to ask for memory", MESSAGES, "let RIGHT_SEND = 65536 ", "let RIGHT_SEND = 256 "),
    ("gate_test", "the size of the heap lies where the sender of the last message does", TASKS, "let T_HEAP = 96 ", "let T_HEAP = 80 "),
    ("gate_test", "the size of the heap lies where the sender of a waiting message does", TASKS, "let T_HEAP = 96 ", "let T_HEAP = 72 "),
    ("gate_test", "the size of the heap lies in the record of the next petal", TASKS, "let T_HEAP = 96 ", "let T_HEAP = 128 "),
    ("gate_test", "a petal that waits for a message loses its heap", MESSAGES, "        task_set(task_now, T_STATE, WAITS)\n",
     "        task_set(task_now, T_STATE, WAITS)\n        task_set(task_now, T_HEAP, 0)\n"),
    ("gate_test", "no line may lie in memory a petal asked for", GATE, "at >= SPACE_END { return -1 }", "at >= 824633720832 { return -1 }"),
    ("gate_test", "a line is printed from memory that went back", GATE, "        if space_byte(space, at + i) < 0 { return -1 }\n",
     "        if at + i < 824633720832 and space_byte(space, at + i) < 0 { return -1 }\n"),
    ("gate_test", "a petal does not pay for its calls of memory", GATE, "        answer = memory_call(number, a)\n",
     "        let began = hw_time()\n        answer = memory_call(number, a)\n        turn_began = turn_began + hw_time() - began\n"),
    ("gate_test", "a petal pays twice for its calls of memory", GATE, "        answer = memory_call(number, a)\n",
     "        let began = hw_time()\n        answer = memory_call(number, a)\n        turn_began = turn_began - hw_time() + began\n"),
    ("gate_test", "the kernel names the wrong petal when a heap is damaged", GATE, "memory_damaged(task_now)", "memory_damaged(0)"),
    ("trap", "the processor is given the top table only when it has another one", CPU,
     "    movq %rdi, %cr3\n    ret\n", "    movq %cr3, %rax\n    cmpq %rax, %rdi\n    je 1f\n    movq %rdi, %cr3\n1:  ret\n"),
    ("steps", "the processor is told when pages come, too", HEAP, "    return HEAP_AT + 4096 * has\n}", "    hw_use_tables(space)\n    return HEAP_AT + 4096 * has\n}"),
    ("heap", "a table too many is counted from 2 GiB on", HEAP, "hw_shr(pages + 262143, 18) }", "hw_shr(pages + 262143, 18) + hw_shr(pages, 19) }"),
    ("heap", "the processor's marks in an entry are taken for a part of the address", HEAP, "    let below = hw_and(hw_peek64(table + 8 * i), ADDRESS)\n",
     "    let entry = hw_peek64(table + 8 * i)\n    var below = hw_and(entry, ADDRESS)\n    if level < 4 { below = entry - TABLE_ENTRY }\n"),
    ("heap", "call 9 reads every new page once more, to be sure", HEAP, "        if space_add(space, HEAP_AT + 4096 * i, true, false) == 0 { return -1 }\n",
     "        let page = space_add(space, HEAP_AT + 4096 * i, true, false)\n        if page == 0 or not hw_zeros(page, 512) { return -1 }\n"),
    ("steps", "a table that goes back is emptied word by word", HEAP, "    return i == 0\n", "    if i == 0 and level > 1 { for k in 0..511 { hw_poke64(table + 8 * k, 0) } }\n    return i == 0\n"),
    ("core_test", "an odd address is taken for that of a page", SPACES, " or hw_and(at, 4095) != 0 { return 0 }", " or hw_and(at, 4094) != 0 { return 0 }"),
    ("gate_test", "whoever asks for memory gets it, without the right", GATE,
     "    if (number == 9 or number == 10) and hw_and(task_get(task_now, T_RIGHTS), RIGHT_MEMORY) != 0 {", "    if number == 9 or number == 10 {"),
    ("gate_test", "the gate takes the second value for the number of pages", GATE, "memory_call(number, a)", "memory_call(number, b)"),
    ("gate_test", "the kernel forgets the pages that came", GATE, "    if number == 9 { task_set(task_now, T_HEAP, has + many) } else {", "    if number == 10 {"),
    ("gate_test", "the kernel forgets that pages went back", GATE, " else { task_set(task_now, T_HEAP, has - many) }\n", "\n"),
    ("gate_test", "what was refused is remembered all the same", GATE, "    if at == 0 { return -1 }\n    if number == 9 {", "    if number == 9 {"),
    ("gate_test", "the kernel goes on after damage in a heap", GATE, "    if at < 0 { memory_damaged(task_now) }\n", ""),
    ("gate_test", "a new petal has the heap of the one before it", TASKS, "    task_set(id, T_HEAP, 0)\n", ""),
    ("damage", "nobody notices that a promised page was not there", HEAP, "i, true, false) == 0 { return -1 }", "i, true, false) == 1 { return -1 }"),
    ("loader_test", "a file may not have the first page of its part", PROGRAM, "if at < SPACE_FROM or at > HEAP_AT", "if at <= SPACE_FROM or at > HEAP_AT"),
    ("loader_test", "a file may not have the last page before memory on request", PROGRAM, "at > HEAP_AT - in_memory", "at >= HEAP_AT - in_memory"),
    ("loader_test", "a file may lie where memory on request goes", PROGRAM, "at > HEAP_AT - in_memory or", "at >= SPACE_END or"),
]
