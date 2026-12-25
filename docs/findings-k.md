# What agent K met in the language while writing the library (25 Dec 2026)

Each was seen with the interpreter and nunnc of commit 1fe57cc; the library works around it.

## Mistakes

1. **`read("a.txt")` gives other text compiled than interpreted** when the file's lines end
   in `\r\n` or `\r` (every file saved on Windows): the interpreter makes them `\n`, nunnc
   (run and build) keeps them. One of the two is right; keeping them is the honest one,
   making them `\n` the convenient one. lib/csv.nn does it itself.
2. **`round(x, digits)` is wrong in compiled programs for larger numbers**: `round(3919663669858.09375, 7)`
   is ...8.0932617 in nunnc (run and build) and ...8.09375 in the interpreter, Python and by
   hand; `round(581787148625.4395, 3)` is .440, not .439 (the number is a little below the
   half). x * 10^digits is rounded there before it is cut. lib/texts.nn works its digits out
   in whole numbers instead.

## Missing, in the order the library wanted them

1. `stop("why")`: ending with a mistake in one's own words, shown on the line that called
   the library. lib/mistake.nn looks the words up in an empty map now, so `is not in the
   map` stands after them, and the line shown is not the user's (docs/findings-l.md, 1).
2. The date and time: `clock()` starts at 0 with the program. lib/dates.nn runs the system's
   `date` command; on Windows there is no way at all.
3. A decimal in text with all its digits: `text(0.1 + 0.2)` is 0.3, so a number written to a
   file is not the one read back. lib/exact.nn searches for the digits, 100 times slower
   than the runtime could (Rust's `{}` prints exactly these).
4. `sort(list)`: lib/lists.nn has one, written in Nunn; a built-in would be far
   faster (20,000 numbers: 10 s in the interpreter, 0.1 s compiled, 0.005 s in Python).
5. `<` between two texts ("'<' needs numbers, but got text"), so names cannot be put in
   order without going through their characters' numbers.
6. Hints for Python's names of what lib/ has now (interpreter/habits.txt): `import datetime`
   -> `import dates`, `xs.sort()` and `sorted(xs)` -> `import lists`, `f"{x:.2f}"` ->
   `texts.decimals(x, 2)`.
7. A record's fields need a type, so a field that is a number or a quantity cannot be
   written (statistics.line() gives a map instead).

## For agent M (installing Nunn)

lib/ must be in the package, next to nunnc (tools/make_package.py): it is found at or above
the folder of nunnc by its lib/nunn.json (decision 270). Its files must keep their bytes
(.gitattributes `* -text` does it), or it is refused as changed.
