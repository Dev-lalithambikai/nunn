# What people used to Python, Rust or C write first, and what Nunn answers

Each program below is a likely first mistake (or a near miss that must work); the box after
it is exactly what Nunn says. `python3 tests/check_habits.py` runs them all through the
interpreter, `nunnc` and the checker written in Nunn. The hints are in
`interpreter/habits.txt`.

```nunn
x = 5
print(x)
```

```output
Error on line 1: 'x' has not been declared
    1 | x = 5
  Hint: declare it first: var x = ...
```

```nunn
def add(a, b) {
    return a + b
}
```

```output
Error on line 1: Nunn has no 'def'
    1 | def add(a, b) {
  Hint: write functions as fn name(a, b) { ... }
```

```nunn
fn add(a, b):
    return a + b
```

```output
Error on line 1: expected '{' but found ':'
    1 | fn add(a, b):
  Hint: write { instead of the : and } where the block ends
```

```nunn
let x = 5
if x > 3:
    print("big")
```

```output
Error on line 2: expected '{' but found ':'
    2 | if x > 3:
  Hint: write { instead of the : and } where the block ends
```

```nunn
let x = 5
if x > 9 {
    print("a")
} elif x > 3 {
    print("b")
}
```

```output
Error on line 4: Nunn has no 'elif'
    4 | } elif x > 3 {
  Hint: write else if
```

```nunn
# a comment
let x = 5
```

```output
Error on line 1: I don't recognise the character '#'
    1 | # a comment
  Hint: comments start with //
```

```nunn
let name = 'Ravi'
```

```output
Error on line 1: I don't recognise the character '''
    1 | let name = 'Ravi'
  Hint: text goes inside straight double quotes: "..."
```

```nunn
let name = "Ravi"
print(f"hello {name}")
```

```output
Error on line 2: Nunn has no 'f'
    2 | print(f"hello {name}")
  Hint: if you meant f"...": join text and values with +, "hello " + name
```

```nunn
let ok = True
```

```output
Error on line 1: 'True' has not been declared
    1 | let ok = True
  Hint: write true
```

```nunn
let ok = None
```

```output
Error on line 1: 'None' has not been declared
    1 | let ok = None
  Hint: write none
```

```nunn
var x = 5
x += 1
```

```output
Error on line 2: expected a value but found '='
    2 | x += 1
  Hint: write it in full: x = x + 1
```

```nunn
var x = 5
x++
print(x)
```

```output
Error on line 2: expected a value but found '+'
    2 | x++
  Hint: write x = x + 1
```

```nunn
for i in range(10) {
    print(i)
}
```

```output
Error on line 1: 'range' has not been declared
    1 | for i in range(10) {
  Hint: write for i in 0..9 { ... }: a range includes both its ends
```

```nunn
var xs = [1]
xs.append(2)
```

```output
Error on line 2: a list has no fields
    2 | xs.append(2)
  Hint: functions are not written after a dot in Nunn: write push(list, item)
```

```nunn
let xs = [1]
print(xs.len())
```

```output
Error on line 2: a list has no fields
    2 | print(xs.len())
  Hint: functions are not written after a dot in Nunn: write len(value)
```

```nunn
let mut x = 5
```

```output
Error on line 1: expected '=' but found 'x'
    1 | let mut x = 5
  Hint: write var name = value for a value that changes
```

```nunn
println!("hi")
```

```output
Error on line 1: I don't recognise the character '!'
    1 | println!("hi")
  Hint: write not x; print and other functions are called without !
```

```nunn
println("hi")
```

```output
Error on line 1: 'println' has not been declared
    1 | println("hi")
  Hint: write print(value)
```

```nunn
let x = 5;
print(x)
```

```output
Error on line 1: I don't recognise the character ';'
    1 | let x = 5;
  Hint: a statement ends with its line: leave the ; out
```

```nunn
let a = true
if a && a {
    print(1)
}
```

```output
Error on line 2: I don't recognise the character '&'
    2 | if a && a {
  Hint: write and between conditions; a value is passed by its name alone
```

```nunn
let a = true
if !a {
    print(1)
}
```

```output
Error on line 2: I don't recognise the character '!'
    2 | if !a {
  Hint: write not x; print and other functions are called without !
```

```nunn
let x = 5
if x = 5 {
    print(1)
}
```

```output
Error on line 2: expected '{' but found '='
    2 | if x = 5 {
  Hint: to compare two values, write ==
```

```nunn
let x = 5
x = 6
```

```output
Error on line 2: 'x' was declared with let, so it cannot change
    2 | x = 6
  Hint: declare it with var x = ... if it should change
```

```nunn
fn f(a) { return a }
print(f(a = 5))
```

```output
Error on line 2: expected ',' but found '='
    2 | print(f(a = 5))
  Hint: give a value by name with a colon: area(r: 2)
```

```nunn
let xs = [1, 2, 3]
print(xs[3])
```

```output
Error on line 2: position 3 is outside the list (it has 3 items)
    2 | print(xs[3])
  Hint: positions start at 0, so the last one is 2
```

```nunn
struct P { x: f64 }
```

```output
Error on line 1: 'struct' has not been declared
    1 | struct P { x: f64 }
  Hint: write record Name { field: type }; functions work on records from outside
```

```nunn
class P {
    x: f64
}
```

```output
Error on line 1: 'class' has not been declared
    1 | class P {
  Hint: write record Name { field: type }; functions work on records from outside
```

```nunn
from math import sqrt
```

```output
Error on line 1: 'from' has not been declared
    1 | from math import sqrt
  Hint: write import name, then name.thing; maths, tensors, text and files need no import
```

```nunn
print("hi"
let x = 5
```

```output
Error on line 2: expected ',' but found 'let'
    2 | let x = 5
  Hint: separate arguments with commas, or close the ( from line 1
```

```nunn
print(7 // 2)
```

```output
Error on line 2: expected ',' but found the end of the program
  Hint: separate arguments with commas, or close the ( from line 1
```

```nunn
let x = 1
match x {
    1 => print("a")
}
```

```output
Error on line 2: Nunn has no 'match'
    2 | match x {
  Hint: write if ... { } else if ... { } else { }
```

```nunn
let xs = [1]
if 1 in xs {
    print(1)
}
```

```output
Error on line 2: expected '{' but found 'in'
    2 | if 1 in xs {
  Hint: to ask whether a list or map holds a value, write has(list, value)
```

```nunn
for i in 0..=3 {
    print(i)
}
```

```output
Error on line 1: expected a value but found '='
    1 | for i in 0..=3 {
  Hint: a range includes both its ends: write 0..3
```

```nunn
let f = lambda x: x + 1
```

```output
Error on line 1: Nunn has no 'lambda'
    1 | let f = lambda x: x + 1
  Hint: write a small function, fn double(x) { return x * 2 }, and use its name
```

```nunn
let f = |x| x + 1
```

```output
Error on line 1: I don't recognise the character '|'
    1 | let f = |x| x + 1
  Hint: write or between conditions; functions are written fn name(x) { ... }
```

```nunn
let xs = [1]
if xs {
    print(1)
}
```

```output
Error on line 2: a condition must be true or false, not list
    2 | if xs {
  Hint: compare it, e.g. x > 0 or x == 0
```

```nunn
let count = 1
print(cuont)
```

```output
Error on line 2: 'cuont' has not been declared
    2 | print(cuont)
  Hint: did you mean 'count'?
```

```nunn
let x: str = "a"
```

```output
Error on line 1: unknown type 'str'
    1 | let x: str = "a"
  Hint: did you mean 'text'?
```

```nunn
print(str(5))
```

```output
Error on line 1: 'str' has not been declared
    1 | print(str(5))
  Hint: text(value) turns a value into text
```

```nunn
fn f(a, b) { return a }
print(f(1))
```

```output
Error on line 2: f() takes 2 value(s) but got 1
    2 | print(f(1))
```

```nunn
let xs = [1, 2, 3]
print(xs[0:2])
```

```output
Error on line 2: expected ']' but found ':'
    2 | print(xs[0:2])
  Hint: Nunn has no slices: copy the items you want with push(part, xs[i]) in a loop
```

```nunn
let m = {"a": 1}
print(m["b"])
```

```output
Error on line 2: "b" is not in the map
    2 | print(m["b"])
  Hint: check first with has(map, key)
```

```nunn
print(1 / 0)
```

```output
Error on line 1: division by zero
    1 | print(1 / 0)
  Hint: check the divisor is not 0 before dividing
```

```nunn
let x = 1
let y = 2 if x > 0 else 3
```

```output
Error on line 2: expected '{' but found 'else'
    2 | let y = 2 if x > 0 else 3
  Hint: an if has blocks: var x = 1, then if test { x = 2 } else { x = 3 }
```

```nunn
let ys = [x * 2 for x in 1..3]
```

```output
Error on line 1: expected ',' but found 'for'
    1 | let ys = [x * 2 for x in 1..3]
  Hint: fill the list in a loop: for x in xs { push(out, x * 2) }
```

```nunn
let x = null
```

```output
Error on line 1: 'null' has not been declared
    1 | let x = null
  Hint: write none
```

```nunn
const N = 5
```

```output
Error on line 1: 'const' has not been declared
    1 | const N = 5
  Hint: write let NAME = value: a let never changes
```

```nunn
function f(a) {
    return a
}
```

```output
Error on line 1: Nunn has no 'function'
    1 | function f(a) {
  Hint: write functions as fn name(a, b) { ... }
```

```nunn
let v = vec![1, 2]
```

```output
Error on line 1: I don't recognise the character '!'
    1 | let v = vec![1, 2]
  Hint: write not x; print and other functions are called without !
```

```nunn
let v = Point::new(1)
```

```output
Error on line 1: expected a value but found ':'
    1 | let v = Point::new(1)
  Hint: reach inside a module or record with a dot: name.thing
```

```nunn
let a = 1
let b = &a
```

```output
Error on line 2: I don't recognise the character '&'
    2 | let b = &a
  Hint: write and between conditions; a value is passed by its name alone
```

```nunn
let x = 5
print(x);
```

```output
Error on line 2: I don't recognise the character ';'
    2 | print(x);
  Hint: a statement ends with its line: leave the ; out
```

```nunn
try {
    print(1)
}
```

```output
Error on line 1: Nunn has no 'try'
    1 | try {
  Hint: Nunn has no exceptions: test first with if, e.g. has(map, key) or exists(path)
```

```nunn
let s = "abc"
print(s.upper())
```

```output
Error on line 2: a text has no fields
    2 | print(s.upper())
  Hint: functions are not written after a dot in Nunn: write upper(text)
```

```nunn
let x: i32 = 5
```

```output
Error on line 1: unknown type 'i32'
    1 | let x: i32 = 5
  Hint: did you mean 'int'?
```

```nunn
let t = (1, 2)
```

```output
Error on line 1: expected ')' but found ','
    1 | let t = (1, 2)
  Hint: several values together are a list: [1, 2]
```

```nunn
fn f(a) {
    return a

print(f(1))
```

```output
Error on line 1: a block was opened with { but never closed
    1 | fn f(a) {
  Hint: add a closing }
```

```nunn
while True {
    break
}
```

```output
Error on line 1: 'True' has not been declared
    1 | while True {
  Hint: write true
```

```nunn
let s = "a
let t = 1
```

```output
Error on line 1: text is missing its closing quote
    1 | let s = "a
  Hint: end the text with "
```

```nunn
print(squrt(4))
```

```output
Error on line 1: 'squrt' has not been declared
    1 | print(squrt(4))
  Hint: did you mean 'sqrt'?
```

```nunn
import numpy as np
```

```output
Error on line 1: cannot find module 'numpy'
    1 | import numpy as np
  Hint: maths, tensors, random numbers, JSON, time and files are built in: no import needed (docs/guide.md)
```

```nunn
loop {
    break
}
```

```output
Error on line 1: Nunn has no 'loop'
    1 | loop {
  Hint: write while true { ... } and leave it with break
```

```nunn
impl P {
}
```

```output
Error on line 1: 'impl' has not been declared
    1 | impl P {
  Hint: Nunn has no methods: write a function that takes the record, fn area(r: Rect) { ... }
```

```nunn
pub fn f() { return 1 }
```

```output
Error on line 1: 'pub' has not been declared
    1 | pub fn f() { return 1 }
  Hint: every name in a file can be used from outside it, unless it starts with _
```

```nunn
fn f() {
    pass
}
f()
```

```output
Error on line 2: 'pass' has not been declared
    2 | pass
  Hint: leave the block empty: { }
```

```nunn
let x = 1
if x == 1 { print(1) }
else if x is 2 { print(2) }
```

```output
Error on line 3: expected '{' but found 'is'
    3 | else if x is 2 { print(2) }
  Hint: write == to compare, != for the opposite
```

```nunn
var xs = [1]
xs.push(2)
```

```output
Error on line 2: a list has no fields
    2 | xs.push(2)
  Hint: functions are not written after a dot in Nunn: write push(list, item)
```

```nunn
let x = 1
print(x is none)
```

```output
Error on line 2: expected ',' but found 'is'
    2 | print(x is none)
  Hint: write == to compare, != for the opposite
```

```nunn
let a, b = 1, 2
```

```output
Error on line 1: expected '=' but found ','
    1 | let a, b = 1, 2
  Hint: declare one name at a time
```

```nunn
fn f() { return 1, 2 }
```

```output
Error on line 1: expected a value but found ','
    1 | fn f() { return 1, 2 }
  Hint: several values together are a list: return [1, 2]
```

```nunn
fn f(a, b = 2) { return a }
```

```output
Error on line 1: expected ',' but found '='
    1 | fn f(a, b = 2) { return a }
  Hint: a parameter has no default value: give every value in the call
```

```nunn
let x = 5 as f64
```

```output
Error on line 1: 'as' has not been declared
    1 | let x = 5 as f64
  Hint: convert with int(x), float(x) or text(x)
```

```nunn
let s = input("name? ")
```

```output
Error on line 1: 'input' has not been declared
    1 | let s = input("name? ")
  Hint: a program reads the words after its name with args(), and files with read(path)
```

```nunn
print(“hello”)
```

```output
Error on line 1: I don't recognise the character '“'
    1 | print(“hello”)
  Hint: text goes inside straight double quotes: "..."
```

```nunn
def add(a, b) {
    a + b
}
print(add(1, 2))
```

```output
Error on line 1: Nunn has no 'def'
    1 | def add(a, b) {
  Hint: write functions as fn name(a, b) { ... }
```

```nunn
let x = 5
if (x = 5) {
    print(1)
}
```

```output
Error on line 2: expected ')' but found '='
    2 | if (x = 5) {
  Hint: to compare two values, write ==
```

```nunn
let match = 3
let range = [1, 2]
print(match, range[0])
let y = (1 + 2
```

```output
Error on line 5: expected ')' but found the end of the program
  Hint: close the ( from line 4
```

```nunn
print(Point::new(1))
```

```output
Error on line 1: expected a value but found ':'
    1 | print(Point::new(1))
  Hint: reach inside a module or record with a dot: name.thing
```

```nunn
print(5 − 3)
```

```output
Error on line 1: I don't recognise the character '−'
    1 | print(5 − 3)
  Hint: use the keyboard's - for minus
```

```nunn
let xs = [1, 2
let y = 3
```

```output
Error on line 2: expected ',' but found 'let'
    2 | let y = 3
  Hint: separate list items with commas, or close the [ from line 1
```

```nunn
print(1
    + 2)
```

```output
Error on line 2: expected ',' but found '+'
    2 | + 2)
  Hint: a line starting with + is a new statement: put the + at the end of the line before
```

```nunn
let total = 1
    + 2
```

```output
Error on line 2: expected a value but found '+'
    2 | + 2
  Hint: a line starting with + is a new statement: put the + at the end of the line before
```

```nunn
let prices = [2.5, 4.0]
print(∑(p in prices) p * 1.18 + p)
```

```output
Error on line 2: 'p' has not been declared
    2 | print(∑(p in prices) p * 1.18 + p)
  Hint: ∑ adds only what comes right after its brackets: write ∑(p in ...) (p * 2)
```

```nunn
var waiting = []
print(waiting[0])
```

```output
Error on line 2: position 0 is outside the list (it has 0 items)
    2 | print(waiting[0])
  Hint: it is empty: look at len(...) first
```

```nunn
let dice = randint(1, 6)
```

```output
Error on line 1: 'randint' has not been declared
    1 | let dice = randint(1, 6)
  Hint: there is no such function yet: docs/guide.md, section 5, has a dice to copy (rand() gives numbers on the bell curve around 0)
```

```nunn
fn largest(xs: list<bank.Account>) { return xs[0] }
```

```output
Error on line 1: unknown type 'bank'
    1 | fn largest(xs: list<bank.Account>) { return xs[0] }
  Hint: a record of another file is written by its own name: Account, not bank.Account
```

```nunn
fn area(r) { return r * r }
fn area(w, h) { return w * h }
```

```output
Error on line 2: 'area' is already declared here
    2 | fn area(w, h) { return w * h }
  Hint: give one of the two another name
```

```nunn
let area = 5
fn area(w, h) { return w * h }
```

```output
Error on line 2: 'area' is already declared here
    2 | fn area(w, h) { return w * h }
  Hint: give one of the two another name
```

```nunn
fn add(a, a) { return a + a }
```

```output
Error on line 1: parameter 'a' appears twice in add()
    1 | fn add(a, a) { return a + a }
```

```nunn
fn with_total(xs) {
    push(xs, sum(xs))
    return xs
}
print(with_total([1, 2]))
```

```output
Error on line 2: 'xs' is given by the function or loop around it, so it cannot change
    2 | push(xs, sum(xs))
  Hint: change a copy: var copy = xs
```

```nunn
for i in 1..10 { i = i + 1 }
```

```output
Error on line 1: 'i' is given by the function or loop around it, so it cannot change
    1 | for i in 1..10 { i = i + 1 }
  Hint: change a copy: var copy = i
```

```nunn
let double = fn(x) { return x * 2 }
```

```output
Error on line 1: expected a value but found 'fn'
    1 | let double = fn(x) { return x * 2 }
  Hint: a function needs a name: write fn double(x) { return x * 2 } on its own line and use the name double
```

```nunn
let kind = if 5 > 3 { "big" } else { "small" }
```

```output
Error on line 1: expected a value but found 'if'
    1 | let kind = if 5 > 3 { "big" } else { "small" }
  Hint: if gives no value: write var x = 0 first and set it inside the if
```

```nunn
fn kind(n) { return if n > 3 { "big" } else { "small" } }
```

```output
Error on line 1: expected a value but found 'if'
    1 | fn kind(n) { return if n > 3 { "big" } else { "small" } }
  Hint: write if ... { return a } else { return b }
```

```nunn
assert(1 + 1 == 2)
```

```output
Error on line 1: 'assert' has not been declared
    1 | assert(1 + 1 == 2)
  Hint: write if not (a == b) { print("what is wrong") }
```

```nunn
print(area(2, 3))
fn area(w, h) { return w * h }
```

```output
Error on line 1: 'area' has not been declared
    1 | print(area(2, 3))
  Hint: it is declared further down: this line must come after it
```

```nunn
let total = total + 1
```

```output
Error on line 1: 'total' has not been declared
    1 | let total = total + 1
  Hint: declare it first: let total = ...
```

```nunn
fn total(xs) { return sum(xs) }
total = total([1, 2])
```

```output
Error on line 2: 'total' is a function, so it cannot change
    2 | total = total([1, 2])
  Hint: give the variable another name
```

```nunn
import statistics
statistics.mean = 5
```

```output
Error on line 2: 'statistics' is another file: only its own functions change its variables
    2 | statistics.mean = 5
  Hint: write a function there that changes them, and call it
```

```nunn
record Box { size: int }
Box.size = 5
```

```output
Error on line 2: 'Box' is a record, so it cannot change
    2 | Box.size = 5
  Hint: give the variable another name
```
