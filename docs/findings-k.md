# What agent K met in the language while writing the library (25 Dec 2026)

Each was seen with the interpreter and nunnc of commit 1fe57cc; the library works around it.

## Missing, in the order the library wanted them

1. `stop("why")`: ending with a mistake in one's own words, shown on the line that called
   the library. lib/mistake.nn looks the words up in an empty map now, so `is not in the
   map` stands after them, and the line shown is not the user's (docs/findings-l.md, 1).
2. The date and time: `clock()` starts at 0 with the program. lib/dates.nn runs the system's
   `date` command; on Windows there is no way at all.

## For agent M (installing Nunn)

lib/ must be in the package, next to nunnc (tools/make_package.py): it is found at or above
the folder of nunnc by its lib/nunn.json (decision 270). Its files must keep their bytes
(.gitattributes `* -text` does it), or it is refused as changed.
