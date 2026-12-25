# Findings of the language tester (agent G), 25 Dec 2026

Each bug is written here the moment it is found: the program, what happened, what
should have happened, and whether it is fixed (with the test that failed before).

| # | Found | Status |
|---|---|---|
| 1 | abs() of a list: message (decision 223) | open |
| 2 | round() of a boolean: 1 or 0 interpreted, a mistake compiled (decision 223) | open |
| 3 | floor, ceil, round of a whole number above 2^53: compiled gives another number (floor(9007199254740993) = 9007199254740992) | open |
| 4 | floor, ceil, round, int of 10.0^300, ∞ and "not a number": compiled silently gives 9223372036854775807 or 0 | open |
| 5 | min(5), max(5): a mistake interpreted, 5 compiled; min of a map: a key interpreted, the map compiled | open |
| 6 | sum, mean, norm, argmax, min, max of a list holding a boolean, of "" and of a map: a value interpreted, a mistake compiled | open |
| 7 | abs(true): 1 interpreted, a mistake compiled | open |
| 8 | keys() of a list or text: a copy of it interpreted, a mistake compiled | open |
| 9 | int("१२"), int("1_000"): 12 and 1000 interpreted, a mistake compiled | open |
| 10 | sin, cos, tan of ∞: a mistake interpreted, nan compiled | open |
| 11 | rand([1, 2]): makes a tensor interpreted and another one compiled | open |
| 12 | -["a"], -[[1]], ∑ over text, tensor or a number, exp(1000), (10.0^300)², floor(∞), mean([]), values(5), argmax(map), a map asked for a list key, text[0] = ...: a Python traceback from the interpreter, and exit status 0 | open |
| 13 | print(sqrt): a Python address interpreted | open |
| 14 | A record type used as a value (type(P)): the compiler cannot build it | open |
| 15 | Most "could not use those values" messages of the interpreter show Python's own words ('int' object is not iterable); compiled ones do not | open |
