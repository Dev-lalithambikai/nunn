# Findings of the language tester (agent G), 25 Dec 2026

Each bug is written here the moment it is found: the program, what happened, what
should have happened, and whether it is fixed (with the test that failed before).

| # | Found | Status |
|---|---|---|
| 1 | abs() of a list: message (decision 223) | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 2 | round() of a boolean: 1 or 0 interpreted, a mistake compiled (decision 223) | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 3 | floor, ceil, round of a whole number above 2^53: compiled gives another number (floor(9007199254740993) = 9007199254740992) | left to agent N, who found it too (docs/findings-n.md) |
| 4 | floor, ceil, round, int of 10.0^300, ∞ and "not a number": compiled silently gives 9223372036854775807 or 0 | left to agent N, who found it too (docs/findings-n.md) |
| 5 | min(5), max(5): a mistake interpreted, 5 compiled; min of a map: a key interpreted, the map compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 6 | sum, mean, norm, argmax, min, max of a list holding a boolean, of "" and of a map: a value interpreted, a mistake compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 7 | abs(true): 1 interpreted, a mistake compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 8 | keys() of a list or text: a copy of it interpreted, a mistake compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 9 | int("१२"), int("1_000"): 12 and 1000 interpreted, a mistake compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 10 | sin, cos, tan of ∞: a mistake interpreted, nan compiled | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 11 | rand([1, 2]): makes a tensor interpreted and another one compiled | not decided: the interpreter gives a message now, compiled code nan; agent N |
| 12 | -["a"], -[[1]], ∑ over text, tensor or a number, exp(1000), (10.0^300)², floor(∞), mean([]), values(5), argmax(map), a map asked for a list key, text[0] = ...: a Python traceback from the interpreter, and exit status 0 | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 13 | print(sqrt): a Python address interpreted | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 14 | A record type used as a value (type(P)): the compiler cannot build it | open |
| 15 | Most "could not use those values" messages of the interpreter show Python's own words ('int' object is not iterable); compiled ones do not | fixed (tests/compare_random.py --values, tests/cases/builtin_values.nn) |
| 16 | `var xs: list<int> = [1]  fn change(v) { push(xs, v) }`: compiled code did not check the type a variable of the program was declared with when a function changed it (a text went into the list, a decimal into a text variable), and stopped with "could not settle the types" when it was a number | fixed (tests/cases/error_global_type.nn, typed_globals.nn) |
| 17 | mean([1 km, 2 km]): 1.5 km interpreted, a mistake compiled | fixed (tests/cases/builtin_values.nn) |
| 18 | A program that is not UTF-8, is a folder or is missing, a module that is not UTF-8: a Python traceback, and exit status 0; nunnc showed Rust's words | fixed (tests/attack/broken_input.py) |
| 19 | `1..100000000000` as a list: a traceback interpreted, an abort or panic compiled | fixed (broken_input.py) |
| 20 | `for i in 1..1000000000 { ... break }`: the interpreter made the whole list first (40 GB) | fixed (broken_input.py) |
| 21 | A form feed or U+2028 in a program: the interpreter's messages showed another line than the one with the mistake | fixed (broken_input.py) |
| 22 | A program that starts with a byte order mark (some Windows editors write one) was refused with an invisible character in the message | fixed in the three lexers (broken_input.py) |
| 23 | A whole number of more than 4300 digits: a Python traceback | fixed (broken_input.py) |
| 24 | trim, words, int, float compiled did not take U+001C to U+001F as spaces, chunks neither | fixed (compare_random.py) |
| 25 | `m[true]` found the entry of 1 compiled and `has({1: 2}, true)` was true: a boolean is no key | fixed (builtin_values.nn) |
| 26 | `10^10^10`, or a number squared again and again, interpreted: runs for hours and takes all memory | fixed: a mistake beyond a million digits (broken_input.py) |
| 27 | print(x, end: "") compiled: "the compiler cannot build named options yet" instead of the interpreter's "has no option" | fixed |
| 28 | int("௫") was a mistake although char_kind("௫") is "number" | fixed (compare_random.py --values) |
| 29 | sort, sorted, pop, reverse...: the hint was "did you mean 'sqrt'?" and the like | fixed: 14 hints, and section 3 of the guide |
| 30 | A function declared inside an `if` or a loop of the program itself that uses the program's variables, records or functions: the compiler refused it ("a variable declared after it") | fixed (tests/cases/fn_in_block.nn) |
| 31 | A nested function that uses a variable or function declared further on in the block it is in (two that call each other): the interpreter runs it, the compiler refuses it and says so | open |
| 32 | `for x in xs { push(xs, x) }`: the interpreter went on for ever, compiled code goes through the list as it was | fixed: as compiled (tests/cases/loop_while_changing.nn) |
| 33 | `print(g, grow())` where grow() changes g: compiled code printed the changed g for the first value (every built-in with a later argument that runs a function) | fixed (loop_while_changing.nn) |
| 34 | A list that holds a "not a number" was equal to itself interpreted, not compiled | fixed (loop_while_changing.nn) |
| 35 | `var x: list<f64> = [1]` and a field `x: f64` keep a whole number as int; a variable or parameter `x: f64` turns it into f64. The same everywhere | open, for the founder |
| 36 | remove(m, key) on a large map compiled: each one indexed the whole map again (30,000 took 22 s, the interpreter 0.2 s) | fixed: 0.5 s (tests/cases/map_remove.nn) |
| 37 | read() of a text file with Windows line ends: the interpreter gave "\n", compiled code the "\r\n" that is there, so read(write(x)) was not x | fixed: as compiled; lines() takes both (tests/one_liners.txt) |
| 38 | write() to a folder or to "", a WAV file cut short, a folder that may not be read: a Python traceback; compiled "(os error 21)" | fixed (one_liners.txt) |
| 39 | from_bits(2^63), memory_used(1): a Python traceback | fixed (one_liners.txt) |
| 40 | A picture file of 100 bytes that says it is 4294867189 x 1431689135 pixels ended a compiled program with a Rust panic (the sizes multiplied go past 64 bits); a PPM of 32 bytes gave an "image" of 4294967296 x 4294967296 without pixels | fixed (broken_input.py); on 32-bit processors smaller sizes were enough |
| 41 | A damaged PNG or a WAV file cut short: a Python traceback from the interpreter; a sound cut in the middle of a value was refused interpreted and read compiled | fixed (broken_input.py) |
| 42 | Compiled code does not look at a PNG's checksum, so a picture with one wrong byte is read; the interpreter refuses it | open, minor |
| 43 | `22 m * min(3, 4)`: min was read as minutes ("a m·s is not a function") | fixed (one_liners.txt) |
| 44 | `let g = 9.8 m/s²  print(70 kg * g)` prints 70 kg·g, not 686 N: a variable with a unit's name is silently the unit | open: as the grammar says; first proposal in docs/README.md, warned of in the guide |
| 45 | A nested function called with named values, `inner(b: 1, a: 2)`: the interpreter runs it, the compiler refused it and said so | fixed (tests/cases/nested_named_args.nn); a function held in another variable is still refused |
| 46 | `fn two() { let tick = counter()  return tick() }`, or `let up = module.up`, then `up(3)`: nunnc refused a right program ("'n' has not been declared"): the checker looked for the function's variables where it was called | fixed (tests/cases/fn_from_fn.nn) |
| 47 | A mistake inside a module's function was told with the module's line number but the program's name and text, in all three | fixed (tests/cases/error_module_fn.nn, error_called_back.nn, error_module_result.nn) |
| 48 | A module or a record type as a value (`print(c)`, `type(Box)`): the compiler refuses it and says so | open (as 14) |
| 49 | `tensor([[0.0], [[1]], [1.0]])` (one item nested deeper than the others): compiled code read it as if it were flat; the interpreter only said "could not use those values" | fixed (one_liners.txt) |
| 50 | `counts["a"]["b"] = "x"` in a `map<text, map<text, int>>`, `p.grid[0][1] = "x"`, `push(p.m["a"], "x")`...: 7 of 13 ways to change something inside something typed were not checked compiled: the wrong value went in silently | fixed (one_liners.txt) |
| 51 | `ps[next()].items[0] = 9` and `push(ps[next()].items, 7)`: next() ran twice, in all three | fixed (tests/cases/place_once.nn) |
| 52 | Native code kept 16 bytes for ever at each push to a list in a typed record field | fixed (capi.rs, gn_v_field_type) |
| 53 | CI of 0721ea3: `clock() < 5 s` false on a slow machine; examples/xor_net.nn changed by the test to end at exactly 1/2, where the last bit decides | fixed (the test programs, not the language) |
| 54 | `rand()` gives the bell curve (mean 0), but the editor's help said "from 0 to 1" and the guide nothing: `floor(rand(1)[0] * 6)` is a dice that throws -9 and 8 | fixed (help, grammar, guide with a right dice, hints for random and randint); a `random()` from 0 to 1 is a proposal |
| 55 | `∑(i in items) i.price * i.qty`: "'i' has not been declared, did you mean 'pi'?" | fixed: the hint says to put the product in brackets (tests/habits.md) |
| 56 | `[][0]`: "positions start at 0, so the last one is -1" | fixed: "it is empty" (tests/habits.md) |
| 57 | `9223372036854775807 / 1` wrong interpreted | agent N has fixed it (its finding 2) |
| 58 | A linked list or tree: `next: Node` cannot be none, and a field needs a type, so there is no "Node or none"; a list of at most one works | open, a proposal |
| 59 | print(["a\nb"]) shows the quotes escaped but the new line as a real one | open, minor |
| 60 | `let a = 5  fn a(x) { ... }`: a(1) ran the function interpreted, "int is not a function" compiled. Two functions of one name: the last one interpreted, "cannot build yet" compiled | fixed: "'a' is already declared here" in all three, decision 235 (tests/habits.md) |
| 61 | `fn f(x, x)`: accepted by all three, the first value was lost without a word | fixed: "parameter 'x' appears twice in f()" (tests/habits.md) |
| 62 | `fn f(a: bank.Account)`: "unknown type 'bank', did you mean 'bool'?" | fixed: the hint says to write Account (tests/habits.md, guide section 14) |
| 63 | "not a int", "a int is not a function" | open, minor: the word before int, image and audio |
| 64 | A function that calls itself fewer than 899 times, with blocks and brackets around the call: "called itself too many times" interpreted (Python's own limit came first), right compiled | fixed (tests/cases/deep_calls.nn) |
| 65 | Lists 5,000 deep inside each other: "a function called itself too many times" interpreted, in a program without a function; compiled code manages 100,000 | fixed: a message of its own; the depth itself stays Python's |
| 66 | `fn f(xs) { push(xs, 1) }`, `for i in ... { i = i + 1 }`: "'xs' was declared with let ... declare it with var", which nobody can do | fixed: "is given by the function or loop around it", hint var copy = xs (tests/habits.md) |
| 67 | `let f = fn(x) ...`, `let k = if ...`, `assert(...)`: no hint, or "did you mean 'sqrt'?" | fixed: 9 hints (tests/habits.md) |
| 68 | A long linked list (h = Node(i, [h])) is copied whole at each step interpreted: 50,000 take more than a minute, compiled an instant | open: as the interpreter is made |
| 69 | `print(area(2, 3))` above `fn area`: "did you mean 'lower'?" and the like | fixed: "it is declared further down: this line must come after it" (tests/habits.md) |
| 70 | `nunnc run prog.nn \| head -1` (and nunnc asm, ir): a Rust panic; interpreted "print() could not use those values (Broken pipe)" | fixed: all end quietly, status 141 (broken_input.py) |
| 71 | A native program writing onto a full disk (`prog > file`) lost its output and said exit status 0; nunnc run a panic | fixed: "the output could not be written", status 1 (broken_input.py) |
| 72 | nunnc run kept all its output until the program ended: a game showed nothing, a program that runs for ever filled the memory | fixed: each line goes out when it is printed |
| 73 | The character with the number 0 in a program's text: cut off there in native code, printed by the others | fixed: a mistake in all three lexers, char(0) makes one (broken_input.py) |
| 74 | Ctrl-C did not stop an interpreted program: a Python traceback, and the program ran on | fixed: it ends at once, status 130 (broken_input.py) |
| 75 | `write("/dev/null", ...)` run by root put an ordinary file in the device's place, in all three | fixed: "is a device or socket, not a file" (one_liners.txt) |
| 76 | A `while` loop is stopped after 10 million passes ("check that the loop condition eventually becomes false"), in native code after a few hundredths of a second: a simulation of 20 million steps, or a service that answered 10 million requests, ends with a mistake. for loops have no limit | fixed on 31 Dec: no limit any more (decision 343, compare_loops.py) |
| 77 | `fn at(g: list<list<int>>, r: int, c: int)`, called for each square of a 100 x 100 grid: more than 25 s interpreted and 13 s in native code; without the type 10 s and 0.004 s. The type of every item was read and checked again at each call, and the interpreter copied the grid each time | interpreted 1.3 s (0.3 s without the type): a value given to a parameter is no longer copied when nothing can change it meanwhile (tests/cases/lent_values.nn); compiled: fixed by agent J (decision 261), 100,000 such calls take 0.5 s |
| 78 | Interpreted, every text made and every list copied was measured for a memory budget that no task had set | fixed: joining a text 200,000 times 2.5 s -> 1.5 s |
| 79 | round(84.525, 2) (a bill with 5% tax): 84.53 interpreted, 84.52 compiled | agent N has fixed it (its finding 6) |
| 80 | `fn all() { return g }  for v in all() { push(g, v) }`: ran for ever interpreted, since the loop went through g itself | fixed: what a function gives back is a copy (lent_values.nn) |
| 81 | `total = total([1, 2])`, `statistics.mean = 5`, `print = 3`: "was declared with let ... declare it with var" of a function, a file, a built-in | fixed: "is a function", "is another file" (tests/habits.md) |
| 82 | search(s, vector: v) without a text: "search() could not use those values" | open, minor: write search(s, "", vector: v) |
| 83 | CI of 2010519: a changed copy of models_test.nn (`delet`) is refused compiled and right interpreted, since its cleaning line stood in an `if` that was not taken | fixed: the test program's cleaning always runs |
| 84 | CI of 2010519: train_test.nn with a rate of 2.5 instead of 0.02 trains to other numbers on i686 and ARMv7. The last digit of exp() and ^ is the C library's: the x86-64 program prints ARMv7's numbers when the library may not use FMA (GLIBC_TUNABLES) | the test program keeps the rate at most 0.05; the last digit itself is open, for the founder (agent N, 307 b) |

The compiler written in Nunn against the Rust one, on 4,449 programs of tests/compare_random.py
(1,650 random, all one-liners, 2,500 of the value programs): the same optimised IR for every one.
