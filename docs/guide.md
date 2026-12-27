# Learn Nunn

A first hour with Nunn, then a short tour of the rest. Every example below is a complete
program; the box after it is exactly what it prints. `tests/check_guide.py` runs them all
through the interpreter and the compiler, so this guide stays true.

Run a program with `python3 interpreter/nunn.py program.nn`, or compile it with
`compiler/target/release/nunnc build program.nn -o program` (see the README).

## Your first hour

You need Python 3.10 or later and this repository; nothing else to install (tensors, in
section 9, also need numpy).

**Minutes 0 to 10: run something.** Put this in a file `first.nn` in this repository's folder:

```nunn
print("Hello from Nunn")
print(2 + 3 * 4)
```

```output
Hello from Nunn
14
```

and run it with `python3 interpreter/nunn.py first.nn`. Then start
`python3 interpreter/nunn.py` without a file: it runs each line as you type it (`exit`
leaves). Try `√2`, `5 km to m` and `"ab" + "cd"`.

**Minutes 10 to 35: the language.** Read sections 1 to 6 below and change something in each
example before you run it: make `age` a `let`, ask for `marks[9]`, write `if age`. The
answers say what is wrong and how to fix it.

**Minutes 35 to 50: a whole program.** It turns lines of text into records, and records into
a small report:

```nunn
record Student { name: text, marks: list<int> }

// "Divya, 88, 92" becomes Student("Divya", [88, 92])
fn read_student(line: text) -> Student {
    let parts = split(line, ",")
    var marks = []
    for i in 1..len(parts) - 1 { push(marks, int(trim(parts[i]))) }
    return Student(trim(parts[0]), marks)
}

let class = "Divya, 88, 92\nArun, 71, 64, 90\nMeena, 95"
var best = none
var top = 0
for line in lines(class) {
    let s = read_student(line)
    let average = round(mean(s.marks), 1)
    print(s.name + ": " + average)
    if average > top {
        top = average
        best = s.name
    }
}
print("best:", best)
```

```output
Divya: 90
Arun: 75
Meena: 95
best: Meena
```

Make it your own: read the lines from a file with `read("class.csv")`, count how many marks
are above 80, or refuse a line without marks.

**Minutes 50 to 60: when it goes wrong.** Section 13 shows a program running line by line,
and section 14 splits a program into files.

### If you know Python or Rust

| Python or Rust | Nunn |
| --- | --- |
| `x = 5`, `let mut x = 5` | `var x = 5` (`let x = 5` never changes) |
| `x += 1` | `x = x + 1` |
| `def f(a):`, `fn f(a: i32) -> i32` | `fn f(a) { ... }`, `fn f(a: int) -> int { ... }` |
| `if x > 3:` ... `elif` | `if x > 3 { ... } else if ... { ... }` |
| `range(10)`, `0..10` | `0..9`: a range includes both its ends |
| `f"{name} is {age}"` | `name + " is " + age` |
| `xs.append(4)`, `xs.push(4)`, `xs.len()` | `push(xs, 4)`, `len(xs)` |
| `4 in xs`, `key in d` | `has(xs, 4)`, `has(d, key)` |
| `if xs:` | `if len(xs) > 0 { ... }`: a condition is true or false |
| `7 // 2`, `7 / 2` in Rust | `floor(7 / 2)`; `7 / 2` is 3.5 |
| `class`, `struct` | `record`, and functions that take it |
| `f(size=3)` | `f(size: 3)` |
| `None`, `True`, `&&`, `!x` | `none`, `true`, `and`, `not x` |
| `# note` | `// note` |
| `b = a` shares a list | `var b = a` is a copy |
| `[1] + [2, 3]` is a longer list | `+` adds lists item by item: see section 3 |
| `sorted(xs)`, `reversed(xs)` | `import lists`, then `lists.sorted(xs)`, `lists.reversed(xs)` |
| `xs[1:3]` | a loop: see section 3; for text `import texts`, then `texts.part(t, 1, 3)` |
| `import csv`, `datetime`, `statistics` | `import csv`, `dates`, `statistics`: [the library](library.md) |
| `1e5` | `100000.0` or `10.0^5` |
| `try` / `except` | test first: `if has(d, key) { ... }`, `if exists(path) { ... }` |
| `input()` | not yet: `args()` gives the words after the program's name |

Write any of these the old way and Nunn says what to write here:

```nunn
var marks = [72, 85]
marks.append(91)
```

```output
Error on line 2: a list has no fields
    2 | marks.append(91)
  Hint: functions are not written after a dot in Nunn: write push(list, item)
```

Two habits it cannot catch yet: `print "hi"` without brackets prints an empty line, and
`7 // 2` is 7, because `//` starts a comment.

## 1. Values and names

`let` gives a name to a value that never changes; `var` makes a variable you can change.
Whole numbers, decimals, text, true/false and `none` are the basic values.

```nunn
let name = "Meena"
var age = 14
age = age + 1
print(name, "is", age)
print(7 / 2, 6 / 2, 7 % 3, 2 ^ 10)
print(type(age), type(3.5), type(name), type(true))
```

```output
Meena is 15
3.5 3 1 1024
int f64 text bool
```

`/` gives a whole number when the division is exact, a decimal otherwise.

Very large and very small numbers are written with a power of ten: `6.022e23`, `1e-9`.

## 2. Maths written like on paper

```nunn
fn area(r: f64) -> f64 {
    return π * r²
}
print(round(area(2), 3))
print(∑(i in 1..10) i²)
print(√16, 3 ≤ 4, 5 ≠ 5)
```

```output
12.566
385
4 true false
```

Ranges include both ends: `1..10` is 1, 2, ... 10, as in mathematics. Every symbol has
a typing-friendly form: `pi`, `sqrt(x)`, `<=`, `!=`.

`∑` adds what comes right after its brackets, up to the next `*` or `+`, so put a product in
brackets: `∑(i in items) (i.price * i.qty)`.

## 3. Lists and maps

```nunn
var marks = [72, 85, 91]
push(marks, 64)
print(marks, len(marks), marks[0], sum(marks) / len(marks))
var ages = {"ravi": 30, "meena": 25}
ages["arun"] = 41
print(ages["meena"], keys(ages), has(ages, "ravi"))
```

```output
[72, 85, 91, 64] 4 72 78
25 ["ravi", "meena", "arun"] true
```

Giving a list to a new name makes a real copy, so changing one never changes the other:

```nunn
let a = [1, 2, 3]
var b = a
b[0] = 100
print(a, b)
```

```output
[1, 2, 3] [100, 2, 3]
```

Between lists, `+ - * /` work item by item, like vectors: `[1, 2] + [3, 4]` is `[4, 6]`, not
a longer list. To put lists together or copy a part, write a loop; these are short enough
to copy. Sorting is in Nunn's own library ([docs/library.md](library.md), with dates, CSV files,
statistics and more on text):

```nunn
import lists
fn joined(a: list, b: list) -> list {
    var out = a
    for x in b { push(out, x) }
    return out
}
fn part(xs: list, first: int, last: int) -> list {
    var out = []
    for i in first..last { push(out, xs[i]) }
    return out
}
print(joined([1, 2], [3]), part([10, 20, 30, 40], 1, 2))
print(lists.sorted([3, 1, 2]), lists.sorted(["pear", "fig", "apple"]))
print([1, 2] + [3, 4], [1, 2] * 10, [5, 6, 7][-1])
```

```output
[1, 2, 3] [20, 30]
[1, 2, 3] ["apple", "fig", "pear"]
[4, 6] [10, 20] 7
```

`<` and `>` compare numbers and quantities; for text, `min(a, b) == a` says that `a` comes
first (by the characters' Unicode numbers).

To count things, look first whether the map has the key:

```nunn
var times: map<text, int> = {}
for w in words("जल ही जीवन है जल") {
    if has(times, w) { times[w] = times[w] + 1 } else { times[w] = 1 }
}
print(times)
```

```output
{"जल": 2, "ही": 1, "जीवन": 1, "है": 1}
```

## 4. Decisions and loops

Conditions must be true or false (a number is never treated as one).

```nunn
for n in 1..15 {
    if n % 15 == 0 { print("FizzBuzz") }
    else if n % 3 == 0 { print("Fizz") }
    else if n % 5 == 0 { print("Buzz") }
    else if n > 12 { print(n) }
}
var k = 1
while k < 100 { k = k * 3 }
print(k)
```

```output
Fizz
Buzz
Fizz
Fizz
Buzz
Fizz
13
14
FizzBuzz
243
```

## 5. Functions

Types on parameters and results are optional; when given, they are checked. Values can
be given by name.

```nunn
fn greet(who: text, times: int) -> text {
    var out = ""
    for i in 1..times { out = out + "namaste " }
    return out + who
}
print(greet("Asha", 1))
print(greet(who: "Asha", times: 2))
fn apply(f, x) { return f(x) }
print(apply(sqrt, 81))
```

```output
namaste Asha
namaste namaste Asha
9
```

Functions can live inside functions and keep the variables around them:

```nunn
fn counter() {
    var n = 0
    fn next() -> int {
        n = n + 1
        return n
    }
    return next
}
let tick = counter()
print(tick(), tick(), tick())
```

```output
1 2 3
```

Chance: `rand(n)` gives n random numbers on the bell curve around 0 (most between -2 and 2),
as science and AI want them, **not** from 0 to 1. Games want every number equally often;
this short function makes one from 0 to 1 out of two of them. After `seed(7)` the same
numbers come in every run, which makes a program easy to test.

```nunn
seed(7)
fn chance() -> f64 {
    let r = rand(2)
    return exp(-(r[0]² + r[1]²) / 2)
}
fn dice() -> int { return floor(chance() * 6) + 1 }
var times = [0, 0, 0, 0, 0, 0]
for i in 1..6000 {
    let d = dice()
    times[d - 1] = times[d - 1] + 1
}
print(min(times) > 900, max(times) < 1100, sum(times))
```

```output
true true 6000
```

## 6. Mistakes are explained

Nunn finds many mistakes before the program runs and says how to fix them:

```nunn
let speed = 5 km + 3 kg
```

```output
Error on line 1: cannot use '+' on length and mass
    1 | let speed = 5 km + 3 kg
  Hint: both sides must measure the same kind of thing
```

## 7. Units

Quantities carry their units. Results are shown in familiar units and convert with `to`.

```nunn
let weight = 70 kg * 9.8 m/s²
let trip = 5 km + 300 m
print(weight, trip, trip / 15 min to km/h)
let model = 4.85 GB
print(model < 6 GB, 6 GB - model)
```

```output
686 N 5.3 km 21.2 km/h
true 1.15 GB
```

A unit's name right after a number, or after `*` or `/` behind another unit, is always the
unit, even when a variable has the same name. Put such a variable first or in brackets:

```nunn
let g = 9.8 m/s²
print(70 kg * (g), g * 70 kg)
print(70 kg * g)
```

```output
686 N 686 N
70 kg·g
```

## 8. Records

```nunn
record Student { name: text, marks: list, school: text = "KV Chennai" }
let s = Student("Divya", [88, 92])
print(s.name, s.school, sum(s.marks))
print(s)
```

```output
Divya KV Chennai 180
Student(name: "Divya", marks: [88, 92], school: "KV Chennai")
```

## 9. Tensors

Tensors are the numbers of AI. Shapes are checked on every operation.

```nunn
let W = tensor([[1, 2], [3, 4]])
let x = tensor([1.0, -1.0])
print(W · x, relu(W · x), W.T, W.shape)
let q = quantize(tensor([0.5, -0.25, 1.0]), 8)
print(q, dequantize(q))
```

```output
[-1, -1] [0, 0] [[1, 3], [2, 4]] [2, 2]
[64, -32, 127] (i8, scale 0.007874015748) [0.503937006, -0.251968503, 1]
```

Model weights are saved and loaded in the safetensors format, which most open AI models
use: a map from names to tensors.

```nunn
let model = {"w": tensor([[1, 2], [3, 4]], "f32"), "b": tensor([0.5, -0.5], "f32")}
write("model.safetensors", model)
let m = read("model.safetensors")
print(keys(m), m["w"] · m["b"])
```

```output
["w", "b"] [-0.5, -0.5]
```

Large models are kept in 8 (or 4) bits a weight. `quantize(w, 8)` gives the whole tensor one
scale; `per_row: true` gives each row its own, so a row of small numbers keeps its detail
next to a row of large ones. `read("model.safetensors", quantize: 8)` reads a model that
way: every decimal matrix is quantized per row as it is read, a quarter of the memory of
f32, and `·` works on the quantized matrix directly.

```nunn
let w = tensor([[1.0, -2.0, 0.5], [100.0, 3.0, -50.0]], "f32")
print(quantize(w, 8))
print(quantize(w, 8, per_row: true))
```

```output
[[1, -3, 1], [127, 4, -64]] (i8, scale 0.7874015748)
[[64, -127, 32], [127, 4, -64]] (i8, row scales [0.01574803144, 0.787401557])
```

`aios/ai/llm.nn` is a whole language model written this way: it loads a transformer's
weights with `read` and writes text with `·`, `softmax` and `relu`.

## 10. Text, images and sound

```nunn
print(tokens("Nunn பாடம் हिंदी lesson"))
let beep = tone(440 Hz, 250 ms)
print(beep, beep.duration)
let img = image(ones(4, 6, 3) * tensor([1.0, 0.5, 0.0]))
print(img, gray(img))
```

```output
["nunn", "பாடம்", "हिंदी", "lesson"]
audio 0.25 s, 16000 Hz, mono 0.25 s
image 6×4 RGB image 6×4 gray
```

Text is indexed by character, and `char_kind` says what kind of character one is, by
Unicode: letter, number, mark (like the vowel sign in "ि"), space or other.

```nunn
let word = "गणित 1"
print(word[1], char_kind(word[1]), char_kind(word[2]), char_kind(word[5]), char_kind("+"))
```

```output
ण letter mark number other
```

`int` and `float` read a number from text, in the digits 0 to 9 or those of an Indian script;
text that is not a number is a mistake that ends the program, so look first when the text
comes from a file or a person. In text, `\n` is a new line, `\t` a tab, `\"` a quote and
`\\` a backslash.

```nunn
fn is_whole(t: text) -> bool {
    for c in t { if char_kind(c) != "number" { return false } }
    return t != ""
}
for t in ["12", "௧௨", "12a"] {
    if is_whole(t) { print(int(t) + 1) } else { print("not a number:", t) }
}
```

```output
13
13
not a number: 12a
```

`code` gives a character's Unicode number and `char` turns a number back into a character.
`args()` gives the words written after the program's name when it was started
(`python3 interpreter/nunn.py prog.nn a b` gives `["a", "b"]`).

```nunn
print(code("A"), code("த"), char(65), char(2980))
```

```output
65 2980 A த
```

## 11. Searching by meaning

A store keeps text, images, sound or vectors and finds the closest ones.

```nunn
var notes = store()
add(notes, "Rice needs standing water in the early weeks", {"topic": "farming"})
add(notes, "Share prices rose after the results", {"topic": "markets"})
add(notes, "Drip irrigation saves water in dry seasons", {"topic": "farming"})
for hit in search(notes, "how much water for the crop", top: 2) {
    print(hit["topic"], "|", hit["value"])
}
```

```output
farming | Rice needs standing water in the early weeks
farming | Drip irrigation saves water in dry seasons
```

## 12. Tasks: work with limits

A task is a function with a contract: how much memory it may use, how long it may take
and how much power it should draw. Going over a limit is a clear error.

```nunn
task average(xs: list) -> f64
    memory <= 1 KB
    latency < 1 s
    power eco
{
    print("using", memory_used(), "in", power_mode(), "mode")
    return mean(xs)
}
print(average([3, 4, 5]))
print(average(1..200))
```

```output
using 0 B in eco mode
4
using 0 B in eco mode
Error on line 7: task 'average' went over its memory budget (1.624 KB needed, 1 KB allowed)
    7 | return mean(xs)
  Hint: raise the budget, or process the data in smaller pieces
```

(The list handed to `mean` inside the task is a copy, and copies count: 200 numbers take
1.624 KB.)

## 13. Watching a program run

`--trace` shows every line as it runs, and each value that changed:

```nunn
fn double(x) {
    let twice = x * 2
    return twice
}
var total = 0
for n in 1..2 { total = total + double(n) }
print(total)
```

```output --trace
1 | fn double(x) {
5 | var total = 0
        total = 0
6 | for n in 1..2 { total = total + double(n) }
        n = 1
6 | for n in 1..2 { total = total + double(n) }
        x = 1
  2 | let twice = x * 2
        twice = 2
  3 | return twice
        n = 2
        total = 2
6 | for n in 1..2 { total = total + double(n) }
        x = 2
  2 | let twice = x * 2
        twice = 4
  3 | return twice
        total = 6
7 | print(total)
6
```

For a longer program, `python3 interpreter/nunn.py --debug program.nn` stops at the first
line and waits. Enter runs one line, `n` runs one without going into functions, `b 12` marks
line 12 and `c` carries on to it, `v` shows the variables, `h` lists the rest; anything else
you type is run as Nunn, so `total + 1` shows its value. It also stops where a mistake
happens, with the variables as they were.

## 14. Several files, and packages

`import` uses another file: `import shapes.area as area` reads `shapes/area.nn`, looked for
next to your program. Names starting with `_` stay private to their file.

```nunn shapes/area.nn
fn circle(r: f64) -> f64 { return π * r² }
```

```nunn
import shapes.area as area
print(round(area.circle(2), 2))
```

```output
12.57
```

A record of another file is made with the file's name, `bank.Account("Asha")`, but as a type
it is written by its own: `fn close(a: Account)`.

To share that folder, pack it: give it a name, a version and a licence.

```sh
python3 interpreter/nunn.py tools/package.nn shapes shapes 1.0.0 MIT
```

This writes `shapes/nunn.json`, which holds them and the SHA-512 of every file. Anyone can
now copy the folder next to their own program and import from it as above (`import shapes`
alone reads its `main.nn`). If a file in it was changed or is missing, the import is
refused:

```text
Error on line 1: package 'shapes' was changed: area.nn is not the file that was packed
    1 | import shapes.area as area
  Hint: get the package again; if you made the change yourself, pack it again with tools/package.nn
```

This protects against damage and quiet edits, not against someone who packs their own
version under the same name: take packages from people you trust. Nothing is downloaded.
Programs inside the folder itself are not held to it, so an author can change and try the
code before packing it again.

## Where next

- `examples/` has longer programs; `docs/grammar.md` is the exact syntax.
- `docs/README.md` records every design decision and why it was made.
- `docs/ir.md` explains how the compiler turns a program into machine code.
