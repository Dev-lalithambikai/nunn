# Findings of agent N: wrong numbers

Checked against mathematics (Python's `fractions` and `decimal`, exact sums, published values), not against the reference.
Each entry: what was run, what came out, what is right, which implementations, state.

State words: **fixed** (with a test in tests/check_numbers.py), **open**, **taste** (a proposal in docs/README.md). "interp" is the reference, "vm" is `nunnc run`, "native" is `nunnc build`.

## 1. Whole numbers and decimals

1. `int(10.0^19)`, `floor(10.0^300)`, `ceil`, `round`: a decimal too big for 64 bits silently became 9223372036854775807 (vm) or -9223372036854775808 (native floor/ceil). Right: a mistake is reported (interp gives the exact whole number). fixed
2. `9007199254740993 / 1` = 9007199254740992 and `9223372036854775807 / 7` = 1317624576693539328 in interp (right: ...993 and ...401): the quotient went through a decimal. vm and native right. fixed
3. `9007199254740993 == 9007199254740992.0` true, `>` false in vm and native: the whole number was rounded to a decimal before comparing. interp right. fixed
4. `(-8.0) ^ 0.5` prints a complex number `(1.73e-16+2.82j)` in interp, `nan` in vm/native; `sqrt(-8.0)` is a mistake in all. fixed
5. `0 ^ -1`, `0.0 ^ -1`: interp "division by zero", vm/native `inf`; `1 / 0.0` is a mistake everywhere. fixed
6. `round(2.675, 2)`: 2.68 in vm/native; the decimal is 2.67499999999999982..., so 2.67 (interp). `round(1.5, 400)` nan in vm/native. fixed
7. `sum([10.0^16, 1.0, -(10.0^16)])`: interp 1 (Python >= 3.12 adds with compensation; older Pythons do not), vm/native 0. fixed
8. `(-9223372036854775807 - 1) / -1` and `% -1`: `nunnc run` panics. native right. fixed
9. `exp(710)`, `10.0 ^ 400`, `mean([])`, `sin(infinity)`: Python errors come out of interp. vm/native `inf`, `inf`, a proper mistake, `nan`. fixed
10. `-6.0 % 3.0` is -0.0 in vm/native, 0.0 in interp (Python's sign rule). fixed
11. `norm([10.0^200, 10.0^200])` = inf (right: 1.414e200), `norm([3e-200, 4e-200])` = 0 (right: 5e-200), all three. fixed
12. `max([1.0, nan, 3.0])` = 3 but `min([nan, 3.0])` = nan: with "not a number" in a list the answer depends on the order (tensors always give nan). `max(9007199254740992.0, 9007199254740993)` picks the smaller in vm/native. fixed

## 2. sin, cos, tan, exp, log, power

13. The C library's functions are good: worst error found against 1400-bit arithmetic over the whole range: sin, cos 0.51 units in the last place, tan 0.68, exp and log 0.503. No action.
14. The last digit depends on the processor: with and without FMA (the same x86 machine, `GLIBC_TUNABLES`) sin, cos, tan, exp, pow differ in about 1 answer in 1000, log 1 in 6000. The comment in interpreter/tensors.py ("the same answer on every machine") is not true for f64. taste (proposal)

## 3. Units

15. All 43 units have their published values. No action.
16. `value(7 cm) == 7` is false (7.000000000000001), `floor(value(29 cm))` = 28: 7 cm is stored as 7 * 0.01 m and divided again. All three. fixed
17. `value(1 g/mL to kg/L) == 1` is false: the scale of a compound unit is rounded at every step. All three. fixed
18. `0.1 m + 0.2 m == 0.3 m` is true (== on quantities allows 1e-12) and `0.1 m + 0.2 m > 0.3 m` is true too. All three. fixed
19. `mean([1 km, 5 m])`: 0.5025 km in interp, a mistake in vm/native. fixed

## 4. Tensors

20. Whole-number tensors overflow without a word, all three: `tensor([100, 100], "i8") · tensor([100, 100], "i8")` = 32 (right: 20000), `tensor([100], "i8") * 2` = -56, `sum(tensor([9223372036854775807, 1], "i64"))` = -9223372036854775808, `2 ^ tensor([100], "i64")` = 0, `abs(tensor([-128], "i8"))` = -128. Plain whole numbers are told ("too big for 64 bits"). fixed
21. Changing the type wraps silently: `tensor(tensor([300.7]), "i8")` = 44, `t[0] = 300` on an i8 tensor = 44 in vm/native (a Python crash in interp), `let t: Vector<i8, 2> = tensor([300, 1.5])` = [44, 1]; `tensor([10.0^19], "i64")` is told by interp and is 9223372036854775807 in vm/native; `tensor(tensor([10.0^10]), "i32")` differs between interp and compiled. fixed
22. `sum(ones(100000, "f16"))` = inf, `sum(ones(300, 300, "f16"))` = inf (right: 100000, 90000): a sum is a plain number but was rounded to the tensor's type. f32 sums keep 7 digits of a 16-digit answer. All three. fixed
23. `sqrt(tensor([2], "i8"))` = 1.4140625 and `exp(tensor([12], "i8"))` = inf (right: 162754.79): i8 tensors were worked out in f16. All three. fixed
24. `max(tensor([]))`: none, `argmax(tensor([]))`: 0 in vm/native; a mistake in interp. `quantize(tensor([]), 8)`, `softmax(tensor([]))`: a Python message in interp. fixed
25. `0 / tensor([0.0])` = nan silently (`1 / tensor([0.0])` is a mistake); `tensor([-8.0]) ^ 0.5` = nan silently (sqrt is a mistake). All three. fixed
26. **`let x = 1.5e-3` gives x = 1.5, without a word, in all three**: read as `let x = 1.5` and then `e - 3` (e is 2.718...) on the same line. `let dt = 1e-6` is 1. fixed (306)
27. **`let c = 2 π` gives c = 2, without a word, in all three**: `π` is read as a second statement on the line. fixed (306)
28. `5 m^-1` was 0.2 1/m (read as `(5 m)^-1`), so `5 m·s^-1` was 0.2, not 5 m/s; `4 m^0.5` was 4 without a unit. fixed (302)
29. cos(6381956970095103 * 2^797), the decimal nearest to a multiple of pi/2: the C library is 8 units in the last place away. The only such case found. No action.
30. The same bits on every processor (tests/check_numbers.py in CI): i686 against the interpreter on x86-64: `+ - * / %`, sqrt, rounding, sums, units and tensors the same to the last bit; 11 of 2,145 results of sin, cos, tan, exp, log and `^` have another last digit (all within 1 unit in the last place; tan 2). The reason is the C library (14).
31. `round(5 < 7, 2)` (a truth value counts as 1, as in arithmetic): the repair of 6 made it a mistake in vm/native; interp 1. Found by compare_run's changed programs. fixed; since decision 230 (agent G) a truth value is never a number, and all three say so
32. A native ARMv7 program with 16 MB of machine code stops before its first line (illegal instruction). Not Nunn: a C program of that size (`.space 16 MB`, `arm-linux-gnueabihf-gcc -static`, GNU ld 2.46) stops at the same place, in the C library's start. Programs up to 15 MB are right. The check's programs were made smaller. No action.
33. `argmax(tensor([9007199254740992, 9007199254740993], "i64"))` = 0 in vm/native (right: 1; interp 1): the whole numbers became decimals first. fixed
34. `mean(tensor([2^62, 1, -2^62], "i64"))` = 0 in all three (right: 1/3), for the same reason. fixed
35. `argmax([1.0, nan, 3.0])` = 2 and `argmax([nan, 3.0])` = 0 in all three: the place of not-a-number decided; tensors say where it is (1). fixed, as max() was (12)
36. `1 ^ 1000000000000`, `(-1) ^ 1000000000001`, `0 ^ 1000000000000`: "too big for 64 bits" in vm/native (right: 1, -1, 0; interp and tensors right). fixed
37. `sqrt(x)` and `log(x)` of not-a-number, x declared f64, in native programs: "math domain error" on every processor (right: not-a-number, as in interp and vm). Found by random expressions checked against an evaluator of their own (45,446 values in each, nothing else found). fixed
38. `let a: f32 = 0.1` keeps all 64 bits, in all three. taste (307 d)
39. Convolution, pooling, the Hadamard transform and products with 8 and 4-bit matrices, against exact fractions with an error bound for every value: all right. No action.
40. A constant division by zero in a line that never runs (`if false { print(1 / 0) }`) stops the program before it starts in vm/native; interp runs. Told early, on purpose. No action.
