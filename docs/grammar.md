# Nunn grammar, v0.5

This is the exact definition of Nunn's syntax as of 24 Nov 2026. The Python
interpreter follows it today, and the Rust compiler will be built from it.
When the two disagree, this document is fixed first, then the code.

Notation (EBNF): `{ x }` = zero or more, `[ x ]` = optional, `a | b` = either,
`"x"` = literal text, UPPERCASE = a token from the lexer.

## 1. Lexical rules

```ebnf
comment     = "//" { any character except newline } ;
NUMBER      = digit { digit | "_" } [ "." digit { digit } ] [ power ] ;   (* 1_000, 3.14, 6.022e23 *)
power       = ( "e" | "E" ) [ "+" | "-" ] digit { digit } ;        (* times ten to the power; always a decimal *)
STRING      = '"' { character | escape } '"' ;                     (* one line only *)
escape      = "\n" | "\t" | "\r" | "\" any ;
IDENT       = start { letter | number | mark | "_" } ;
start       = letter | "_" | "π" | "τ" | "∞" ;
digit       = "0" … "9" ;                                         (* ASCII digits only *)
letter      = any Unicode letter (categories L*) ;                (* a, क, த, π *)
number      = any Unicode number (categories N*) except "²" "³" ;  (* 7, १, ½ *)
mark        = any Unicode combining mark (categories M*) ;        (* ि, ் *)
```

- `letter`, `number` and `mark` are exactly what the built-in `char_kind(c)` answers
  ("letter", "number", "mark"); `tests/compare_chars.py` checks both front ends on every
  character. So `नमस्ते` and `நன்றி` are names, a name cannot start with a vowel sign or
  a digit, and symbols such as `€` or `Ⓐ` are not part of names.
- `\r` in text is a carriage return (since 27 Nov 2026; before, it was just `r`).

- Whitespace separates tokens. **Newlines matter in three places** (section 4).
- `²` and `³` are never part of a name or number: `x²` is `x` then `²`.

**Reserved words:**
`let var fn task record import return if else while for in and or not true false none break continue`

**Contextual words** (ordinary names except in one position): `to` (unit conversion), `as` (imports),
`memory`, `latency`, `power` (task contracts), and unit names after a number.

**Symbols, with their typing-friendly equivalents:**

| Symbol | Meaning | ASCII form |
| --- | --- | --- |
| `·` | dot product / multiply | `dot(a, b)`, `*` |
| `×` | multiply | `*` |
| `÷` | divide | `/` |
| `^` | power | `**` |
| `²` `³` | square, cube | `^2`, `^3` |
| `√` | square root | `sqrt(x)` |
| `∑` | summation | `sum(list)` |
| `≤` `≥` `≠` | comparisons | `<=` `>=` `!=` |
| `π` `τ` `∞` | constants | `pi`, `2 * pi`, none |

## 2. Statements

```ebnf
program     = { statement } ;
statement   = declaration | function | task | record | import | return | "break" | "continue"
            | if | while | for | assignment | expression ;

declaration = ( "let" | "var" ) IDENT [ ":" type ] "=" expression ;
assignment  = target "=" expression ;
target      = IDENT { "[" expression "]" | "." IDENT } ;

record      = "record" IDENT "{" { field [ "," ] } "}" ;
field       = IDENT ":" type [ "=" expression ] ;         (* a default value *)
import      = "import" IDENT { "." IDENT } [ "as" IDENT ] ;   (* lib.geometry -> lib/geometry.nn *)

function    = "fn" IDENT "(" [ params ] ")" [ "->" type ] block ;
task        = "task" IDENT "(" [ params ] ")" [ "->" type ] { contract } block ;
params      = param { "," param } [ "," ] ;
param       = IDENT [ ":" type ] ;
contract    = "memory" limit | "latency" limit | "power" ( "eco" | "balanced" | "max" ) ;
limit       = ( "<=" | "<" ) additive ;            (* memory: a data size; latency: a time *)

type        = IDENT                                   (* int f64 f32 text bool list map, a kind, a record *)
            | "list" "<" type ">"                     (* list<f64> *)
            | "map" "<" type "," type ">"             (* map<text, int> *)
            | ( "Vector" | "Matrix" | "Tensor" ) "<" type_arg { "," type_arg } ">" ;
type_arg    = IDENT | NUMBER | "_" | "[" [ type_arg { "," type_arg } ] "]" ;
(* f64, Force, Point, list<list<int>>, Vector<f32, 3>, Matrix<f64, n, n>, Tensor<f16, [2, 3, 4]> *)
block       = "{" { statement } "}" ;

return      = "return" [ expression ] ;            (* no value when "}" follows *)
if          = "if" expression block [ "else" ( if | block ) ] ;
while       = "while" expression block ;
for         = "for" IDENT "in" expression block ;
```

## 3. Expressions, lowest precedence first

```ebnf
expression     = or ;
or             = and { "or" and } ;
and            = not { "and" not } ;
not            = "not" not | comparison ;
comparison     = range { ( "==" | "!=" | "<" | "<=" | ">" | ">=" ) range } ;
range          = additive [ ".." additive ] [ "to" unit ] ;
additive       = multiplicative { ( "+" | "-" ) multiplicative } ;
multiplicative = unary { ( "*" | "/" | "%" | "·" ) unary } ;
unary          = "-" unary | "√" unary | power ;
power          = postfix [ "^" unary ] ;                  (* right-associative *)
postfix        = primary { "(" [ args ] ")" | "[" expression "]" | "." IDENT | "²" | "³" } ;
args           = arg { "," arg } [ "," ] ;
arg            = [ IDENT ":" ] expression ;              (* named values come after positional ones *)
primary        = NUMBER [ unit ] | STRING | IDENT | "true" | "false" | "none"
               | "(" expression ")" | list | map | summation ;
list           = "[" [ expression { "," expression } [ "," ] ] "]" ;
map            = "{" [ entry { "," entry } [ "," ] ] "}" ;
entry          = expression ":" expression ;
summation      = "∑" "(" IDENT "in" expression ")" unary ;

unit           = unit_atom { ( "/" | "*" | "·" ) unit_atom } ;
unit_atom      = UNIT [ "²" | "³" | "^" [ "-" ] NUMBER ] ;       (* a whole number: m^2, s^-1 *)
```

| Level | Operators | Example |
| --- | --- | --- |
| 1 (loosest) | `or` | `a or b` |
| 2 | `and` | |
| 3 | `not` | |
| 4 | `== != < <= > >=` | `x <= 10` |
| 5 | `..` then `to` | `1..n`, `speed to km/h` |
| 6 | `+ -` | |
| 7 | `* / % ·` | |
| 8 | unary `-`, `√` | `-x`, `√2` |
| 9 | `^` (right to left) | `2^3^2` = `2^9` |
| 10 (tightest) | call, index, field, `²`, `³`, unit after a number | `f(x)`, `xs[0]`, `p.x`, `r²`, `9.8 m/s²` |

## 4. Rules the grammar alone does not show

1. **Newlines.** A statement needs no `;`. To keep that unambiguous:
   - `+` or `-` at the start of a line begins a new statement (`let y = 5` then `-3` on the next line are two statements).
   - `(` or `[` at the start of a line never continues the previous line as a call or index.
   - A unit or `to` must be on the same line as the number or expression it belongs to.
   - A second statement on a line must do something: `let c = 2 π` is a mistake (write
     `2 * π`), not c = 2 and then π. `f(1) print(2)` is two statements.
2. **Units after a number.** A known unit name directly after a number literal is
   part of it: `5 kg`, `3 km/h`, `4GB`. A unit expression continues across `/`, `*`
   or `·` only while the next token is also a unit, so `5 kg * 9.8 m/s²` is
   `(5 kg) * (9.8 m/s²)`. Units never attach to a variable: write `x * 1 m`. A unit's name
   with `(` after it is a function: `5 m * min(a, b)`. A variable with a unit's name (`g`,
   `m`, `h`, `s`, `t`...) is not seen there: `70 kg * g` is 70 kilogram-grams; write
   `70 kg * (g)` or `g * 70 kg`.
3. **Ranges are inclusive,** as in mathematics: `1..3` is `[1, 2, 3]`.
4. **Conditions must be `true` or `false`.** `if 5 { }` is an error, not "true".
5. **`let` never changes, `var` can.** That includes list items and `push`.
6. **Value semantics.** Binding a value (declaration, assignment, argument, list
   item) gives the new name its own copy; nothing is ever shared by accident.
7. **Records and modules.** `Point(1, y: 2)` builds a record (positional values
   first, then named; missing fields take their default). A module runs once, the
   first time it is imported; its names starting with `_` are private. `import a.b`
   finds a/b.nn next to the file that imports it, else next to the main program, else
   in the folder above the main program (so aios/ai/ programs import aios/lotus/ as
   `lotus.signing`, and a library's modules import each other by their plain names).
   Last comes Nunn's own library, lib/ beside the interpreter or compiler
   (`import dates`; docs/library.md, decision 270).
   Circular imports are an error. A folder with a `nunn.json` is a package (docs/README.md,
   decision 170): `import a` where there is no a.nn but a package's folder a finds a/main.nn,
   and a module of a package is refused when any file the package lists was changed, unless
   the main program is inside the package itself.
8. **Maps** keep the order entries were added; keys are text or numbers; looping
   over a map goes through its keys. `has(m, k)`, `keys(m)`, `values(m)`, and
   `remove(m, k)` (which needs a `var` map, like `push`).
9. **Tensor shapes.** In `Vector<t, n>`, `Matrix<t, r, c>` and `Tensor<t, [dims]>`
   a number must match exactly, a name must be the same size everywhere it appears
   (`Matrix<f64, n, n>` is square), and `_` matches any size. `nunnc check` follows
   shapes written as numbers (`zeros(3, 4)`, `tensor([[1, 2], [3, 4]])`, declared
   types) through `·`, `+ - * /`, `.T`, `transpose` and `reshape` before the program
   runs. The value is stored as
   the declared number type `t`. `a · b` on tensors is matrix multiplication with the
   inner sizes checked; `+ - * / ^` work element by element.
   `hadamard(t, n)` gives each block of n values along t's last size through the
   normalized Walsh-Hadamard transform ((1/sqrt(n)) H x, n a power of two that divides
   the last size; f32 values, n log n steps); it is its own inverse.
   `conv(x, w, stride, pads, dilations, groups)` convolves an image x [C, H, W] with
   w [M, C / groups, kh, kw] (stride [sh, sw], pads [top, left, bottom, right] of zeros,
   dilations [dh, dw]) into [M, Ho, Wo]; `pool(x, kind, kernel, stride, pads)` gives each
   window's largest value ("max") or mean ("avg" over the values inside x, "avg_pad"
   counting the pads); `concat(ts, axis)` joins a list of tensors along one size. These
   three give f32 when their tensors are f32, else f64. `permute(t, order)` reorders the
   sizes (size i of the result is size order[i] of t) and `take(t, positions, axis)`
   picks slices along one size (-1 counts from the end); both keep t's type.
10. **Text, images and audio** are values. `read(path)` picks the type from the file
    name (.txt and similar give text, .png/.jpg an image, .wav audio, .safetensors a
    map of tensors: model weights); `write(path, v)` saves text, PNG, WAV or a map of
    tensors as .safetensors. `read("model.gguf")` gives `{"metadata": ..., "tensors": ...}`
    from llama.cpp's GGUF files (F32, F16, BF16, F64, whole numbers, Q8_0 and Q4_0).
    `read("model.onnx")` gives an ONNX model as a map: "ir_version", "producer",
    "opsets", "metadata", "name", "inputs" and "outputs" (each a map of "name", "type"
    and "shape"), "nodes" (each "op", "name", "domain", "inputs", "outputs" and
    "attributes", graph attributes as maps of the same kind), "tensors" (the
    initializers; one of no sizes is a plain number) and "types" (each initializer's
    ONNX type, "float", "uint8", "int8"...); values kept in another file and string
    tensors are refused. `read("model.pth")` (or .pt) gives a PyTorch checkpoint's
    tensors (and numbers) by name, without running anything in it: only the names
    torch.save uses are accepted (any other refuses the file).
    `exists(path)` says whether a file or folder is there,
    `files(folder)` lists a folder's files in order and `folders(folder)` its folders,
    `delete(path)` removes a file and
    `sleep(time)` waits (`sleep(50 ms)`; a bare number is a mistake), and
    `from_json(text)` reads JSON into maps, lists, numbers, text, bool and none.
    `bits(x)` gives a decimal's 64 bits as a whole number and `from_bits(n)` the decimal back.
    Whole numbers are 64-bit words for the bit built-ins (two's complement, as compiled
    code stores them): `bit_and(a, b)`, `bit_or(a, b)`, `bit_xor(a, b)`, `bit_not(a)`,
    `shift_left(a, n)` (bits pushed past bit 63 are dropped), `shift_right(a, n)` (zeros
    come in at the top, so it is a logical shift), `wrap_add(a, b)` and `wrap_mul(a, b)`
    (sums and products modulo 2^64, where `+` and `*` stop with an overflow mistake). A
    shift must be 0 to 63. They exist for cryptography and binary formats (aios/lotus/).
    `random_bytes(n)` gives n bytes (0-255) from the operating system's random source,
    for keys and nonces (`rand()` is for simulations, not secrets: it gives numbers on the
    bell curve, mean 0 and standard deviation 1); `file_sha512(path)`
    gives the SHA-512 of a file's bytes as hexadecimal text, at machine speed.
    `execute(argv)` or `execute(argv, input)` runs a program: argv is a list of text
    whose first item is the program's absolute path (no shell and no PATH search, so no
    word is ever taken as shell syntax); input is given on its standard input. It gives
    `[status, output]`: the exit status (128 + the signal's number when a signal ended
    it) and its standard output followed by its standard error, each cut at 1 MiB, bytes
    that are not UTF-8 read as "�". It waits until the program ends; limits on time and
    memory belong to the sandbox it runs in (`aios-petal`). A program that cannot be
    started is the mistake "could not start ...".
    `read(path)` turns bytes that are not UTF-8 into "�"; `write(path, value)` writes a
    new file and renames it over the old one (never through a symbolic link at that
    name); `files(folder)` and `folders(folder)` leave symbolic links out.
    `write(path, value, key: k)` seals the file (AES-256-GCM, or ChaCha20-Poly1305 on
    chips without AES instructions) with a key of 32 bytes (`random_bytes(32)`), and
    `read(path, key: k)` opens it: text, PNG, WAV and .safetensors files (with
    `quantize:` too). A sealed file that was changed, renamed, or sealed with another key
    is the mistake "this file cannot be opened with this key"; `read(path)` of a sealed
    file is the mistake "this file is sealed". The plain bytes never reach the disk.
    `read(path, sha512: h)` reads a file only when its bytes have the SHA-512 `h` (128
    hexadecimal digits, as `file_sha512(path)` gives them), and uses exactly the bytes it
    hashed; otherwise it is the mistake "this file is not the one that was checked".
    Local (Unix) sockets let programs on one machine talk: `listen(path)` gives a
    server, `connect(path)` and `accept(server)` give a connection (each a whole
    number counting up from 1), `send(c, line)` writes one line (it may not hold a
    newline) and says true, or false when the other side has gone (or, on a connection
    `accept()` gave, has not taken the line in 30 s), `receive(c)` reads one
    (`""` once the other side has closed; a line longer than 1 MiB comes in 1 MiB pieces),
    `waiting(server)` says whether a connection is waiting to be accepted (and
    `waiting(c)` whether a whole line has come, so `receive(c)` will not wait), and
    `close(s)` closes either (a server's socket file is removed). Bytes that are not
    lines (a TLS record, a file) go with `send_bytes(c, bytes)` (a list of whole numbers
    0-255, sent as they are; false when the other side has gone) and `receive_bytes(c,
    n)` (up to n bytes, 1 to 1 MiB, as they come, waiting for at least one; `[]` once
    the other side has closed). `connect("tcp:HOST:PORT")` reaches this machine or the
    owner's own network (127.x, 10.x, 172.16-31.x, 192.168.x), `listen("tcp:...")`
    listens there, and `connect("net:HOST:PORT")` reaches any machine by DNS name or
    address, or gives 0 when no such machine answers (a net: connection gives up after
    30 s of silence): that is the Data
    Gate's way out (decision 153); apps in AIOS petals have no network at all.
    `peer(c)` gives the user
    (uid) the program at the other end of connection c runs as, from the kernel, so a
    program cannot pretend to be another. `clock()` gives the time since the program
    started (`s`), from a clock that never goes back, whatever the date is set to.
    `threads()` says how many threads a large tensor product uses in compiled code (every
    core unless NUNN_THREADS says otherwise) and `threads(n)` sets it; results never
    depend on it.
    Paths start from the program's folder. Images and audio
    never change in place: `gray`, `resize`, `crop`, `flip`, `trim`, `volume`, `mix`
    return new values, and `a + b` joins two audio clips. Times and frequencies take
    units: `tone(440 Hz, 500 ms)`, `trim(a, 0 s, 2 s)`, `chunks(a, 1 s)`.
11. **Types are checked.** A type on a `let`/`var`, a record field, a parameter or a
    result (`-> T`) is checked every time a value arrives there: when it is declared,
    when the function is called, when it returns, and whenever a typed `var` changes
    (`x = ...`, `xs[i] = ...`, `m[k] = ...`, `push(xs, ...)`). A function with `-> T` that ends
    without `return` is an error. `list<T>` checks every item and `map<K, V>` every key
    and value. `int` is accepted where `f64` is asked for; a kind (`Length`, `Force`)
    needs a quantity with those units. Lower-case type names are checked when the
    program is read, so `x: flaot` is an error even in a function that never runs.
    Leaving the type off still accepts anything. `nunnc check` finds many of these
    mistakes before the program runs (see docs/README.md, decision 14).
12. **Stores** are searchable collections: `store(dim: 256)` makes an empty one and
    `vectors("folder")` indexes every text, image and WAV file in a folder. `add(s, value,
    details?, vector: t)` needs a `var` store, like `push`. `search(s, query, top: 5,
    where: {...}, mode: "hybrid" | "meaning" | "keyword", vector: t)` returns a list of
    maps with `id`, `score`, `type`, the details and `value`. Built-in functions take
    named options like these; an unknown option is an error.
13. **Comparisons do not chain.** `a < b < c` compares `a < b` (a boolean) with `c`,
   which is an error. Write `a < b and b < c`.
14. **Code may be nested at most 256 levels deep.** Every bracket, block, `else if`,
   operator in a chain (`1 + 2 + 3 ...`), call, field or index in a chain (`a.b[0](x)`),
   prefix `-`, `not` or `√`, `^`, `∑` and `list<`/`map<` inside a type is one level
   deeper; more is the mistake "this is nested too deeply (more than 256 levels)". The
   three parsers count the same places, so they agree; the limit keeps every parser,
   checker and evaluator within its stack (it was a crash before, 3 Dec 2026).
15. **`break` and `continue` only inside a loop, `return` only inside a function.**
   This is checked when the program is read. A loop's `break` cannot be inside a
   function defined in that loop: a function never stops the loop that called it.

## 5. Open questions

- Indian-language keyword packs: one grammar with switchable keyword tables.
- Methods on records (`p.length()`) and interfaces.
- bf16 and 4-bit types as declared storage types, not only through quantize().
- Whether `≤ ≥ ≠` should print back in symbol form in error messages.
