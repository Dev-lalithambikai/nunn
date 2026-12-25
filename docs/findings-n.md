# Findings of agent N: wrong numbers

Checked against mathematics (Python's `fractions` and `decimal`, exact sums, published values), not against the reference.
Each entry: what was run, what came out, what is right, which implementations, state.

State words: **fixed** (with a test in tests/check_numbers.py), **open**, **taste** (a proposal in docs/README.md). "interp" is the reference, "vm" is `nunnc run`, "native" is `nunnc build`.

## 1. Whole numbers and decimals

1. `int(10.0^19)`, `floor(10.0^300)`, `ceil`, `round`: a decimal too big for 64 bits silently became 9223372036854775807 (vm) or -9223372036854775808 (native floor/ceil). Right: a mistake is reported (interp gives the exact whole number). open
2. `9007199254740993 / 1` = 9007199254740992 and `9223372036854775807 / 7` = 1317624576693539328 in interp (right: ...993 and ...401): the quotient went through a decimal. vm and native right. open
3. `9007199254740993 == 9007199254740992.0` true, `>` false in vm and native: the whole number was rounded to a decimal before comparing. interp right. open
4. `(-8.0) ^ 0.5` prints a complex number `(1.73e-16+2.82j)` in interp, `nan` in vm/native; `sqrt(-8.0)` is a mistake in all. open
5. `0 ^ -1`, `0.0 ^ -1`: interp "division by zero", vm/native `inf`; `1 / 0.0` is a mistake everywhere. open
6. `round(2.675, 2)`: 2.68 in vm/native; the decimal is 2.67499999999999982..., so 2.67 (interp). `round(1.5, 400)` nan in vm/native. open
7. `sum([10.0^16, 1.0, -(10.0^16)])`: interp 1 (Python >= 3.12 adds with compensation; older Pythons do not), vm/native 0. open
8. `(-9223372036854775807 - 1) / -1` and `% -1`: `nunnc run` panics. native right. open
9. `exp(710)`, `10.0 ^ 400`, `mean([])`, `sin(infinity)`: Python errors come out of interp. vm/native `inf`, `inf`, a proper mistake, `nan`. open
10. `-6.0 % 3.0` is -0.0 in vm/native, 0.0 in interp (Python's sign rule). open
11. `norm([10.0^200, 10.0^200])` = inf (right: 1.414e200), `norm([3e-200, 4e-200])` = 0 (right: 5e-200), all three. open
