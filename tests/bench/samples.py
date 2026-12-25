"""Counts samples.c's addresses by function: samples.py PROGRAM ADDRESSES [LINES]"""
import bisect
import collections
import os
import re
import subprocess
import sys

prog = os.path.realpath(sys.argv[1])
maps, syms, count = [], {}, collections.Counter()


def symbols(path):
    """[(address, name)] of a file, sorted; empty when it has none."""
    if path not in syms:
        r = subprocess.run(["nm", "-C", "--defined-only", path], capture_output=True, text=True).stdout
        out = [(int(p[0], 16), p[2]) for p in (l.split(" ", 2) for l in r.splitlines()) if len(p) == 3 and p[1] in "tTwW"]
        syms[path] = sorted(out)
    return syms[path]


for line in open(sys.argv[2], errors="replace"):
    if line.startswith("map "):
        p = line.split()
        if len(p) > 6:
            a, b = (int(x, 16) for x in p[1].split("-"))
            maps.append((a, b, int(p[3], 16), p[6]))
    elif line.startswith("at "):
        at = int(line[3:], 16)
        name = "?"
        for a, b, off, path in maps:
            if a <= at < b:
                name = f"({os.path.basename(path)}: copying, malloc, exp, ...)"   # libraries are stripped
                if path == prog:
                    base = min(x for x, _, _, q in maps if q == path)
                    s = symbols(path)
                    i = bisect.bisect_right(s, (at - base, "\U0010ffff")) - 1
                    name = s[i][1] if i >= 0 else "?"
                break
        count[re.sub(r"::h[0-9a-f]{16}$", "", name)] += 1
total = sum(count.values())
print(f"{total} samples")
for name, c in count.most_common(int(sys.argv[3]) if len(sys.argv) > 3 else 15):
    print(f"{c / total:6.1%}  {name[:120]}")
