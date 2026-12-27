"""The mistakes tests/mistakes.py plants in memory on request (step 5 of docs/kernel-memory.md); those of
the steps before and what each line means: planted.py."""
from planted import PROGRAM, SPACES, TASKS
HEAP, GATE = "core/heap.nn", "core/gate.nn"
MORE = [
    ("steps", "the processor is not told that pages went back", HEAP, "    hw_use_tables(space)\n", ""),
    ("steps", "the processor is told before the pages are gone from the tables", HEAP,
     "    for i in 1..many { heap_drop(space, 1, HEAP_AT + 4096 * (has - i), who) }\n    hw_use_tables(space)\n",
     "    hw_use_tables(space)\n    for i in 1..many { heap_drop(space, 1, HEAP_AT + 4096 * (has - i), who) }\n"),
    ("heap", "one call may ask for twice as many pages", HEAP, "let HEAP_MOST = 8 ", "let HEAP_MOST = 16 "),
    ("heap", "a heap begins one page late", SPACES, "let HEAP_AT = 824633720832\n", "let HEAP_AT = 824633724928\n"),
    ("steps", "a petal gets less than none", HEAP, "    if many < 1 or many > HEAP_MOST { return 0 }\n", "    if many > HEAP_MOST { return 0 }\n"),
    ("steps", "a petal gives less than none back", HEAP, "    if many < 1 or many > HEAP_MOST or many > has {", "    if many > HEAP_MOST or many > has {"),
    ("steps", "a petal gives more back than it has", HEAP, " or many > HEAP_MOST or many > has { return 0 }", " or many > HEAP_MOST { return 0 }"),
    ("steps", "the tables a heap needs are forgotten before it grows", HEAP, " + many + heap_tables(has + many) - heap_tables(has) > page_most(who)", " + many > page_most(who)"),
    ("heap", "the table for the next GiB is forgotten before it grows", HEAP, "return hw_shr(pages + 511, 9) + hw_shr(pages + 262143, 18) }", "return hw_shr(pages + 511, 9) }"),
    ("steps", "a petal is refused the last page it may have", HEAP, "heap_tables(has) > page_most(who)", "heap_tables(has) >= page_most(who)"),
    ("steps", "a heap's pages may be run and not changed", HEAP, "HEAP_AT + 4096 * i, true, false)", "HEAP_AT + 4096 * i, false, true)"),
    ("steps", "the first pages of a heap go back and not the last", HEAP, "HEAP_AT + 4096 * (has - i), who)", "HEAP_AT + 4096 * (i - 1), who)"),
    ("steps", "a table stays when its last page went back", HEAP, "    return i == 0\n", "    return false\n"),
    ("steps", "a table goes back while others of its pages are there", HEAP, "    return i == 0\n", "    return i < 511 and level > 2\n"),
    ("steps", "a page that went back is still in the heap's table", HEAP, "    hw_poke64(table + 8 * i, 0)\n", ""),
    ("damage", "a wrong page in a heap goes back in silence", HEAP, "    if not give_good { return -1 }\n", ""),
    ("damage", "whatever an entry on the way to a heap's page leads to is read as a table", HEAP, "if page_kind(below) == who and not heap_drop(", "if not heap_drop("),
    ("gate_test", "whoever asks for memory gets it, without the right", GATE,
     "    if (number == 9 or number == 10) and hw_and(task_get(task_now, T_RIGHTS), RIGHT_MEMORY) != 0 {", "    if number == 9 or number == 10 {"),
    ("gate_test", "the gate takes the second value for the number of pages", GATE, "memory_call(number, a)", "memory_call(number, b)"),
    ("gate_test", "the kernel forgets the pages that came", GATE, "    if number == 9 { task_set(task_now, T_HEAP, has + many) } else {", "    if number == 10 {"),
    ("gate_test", "the kernel forgets that pages went back", GATE, " else { task_set(task_now, T_HEAP, has - many) }\n", "\n"),
    ("gate_test", "what was refused is remembered all the same", GATE, "    if at == 0 { return -1 }\n    if number == 9 {", "    if number == 9 {"),
    ("gate_test", "the kernel goes on after damage in a heap", GATE, "    if at < 0 { memory_damaged(task_now) }\n", ""),
    ("gate_test", "a new petal has the heap of the one before it", TASKS, "    task_set(id, T_HEAP, 0)\n", ""),
    ("loader_test", "a file may lie where memory on request goes", PROGRAM, "at > HEAP_AT - in_memory or", "at >= SPACE_END or"),
]
