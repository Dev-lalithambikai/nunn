# Learn Nunn

A short tour for someone writing their first Nunn program. Every example below is a
complete program; the box after it is exactly what it prints. `tests/check_guide.py`
runs them all through the interpreter and the compiler, so this guide stays true.

Run a program with `python3 interpreter/nunn.py program.nn`, or compile it with
`compiler/target/release/nunnc build program.nn -o program` (see the README).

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

## Where next

- `examples/` has longer programs; `docs/grammar.md` is the exact syntax.
- `docs/README.md` records every design decision and why it was made.
- `docs/ir.md` explains how the compiler turns a program into machine code.
