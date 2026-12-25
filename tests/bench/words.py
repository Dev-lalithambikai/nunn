"""The ten most used words of a text file: python3 words.py FILE [--counter]"""
import sys
from collections import Counter

text = open(sys.argv[1], encoding="utf-8").read().lower()
if "--counter" in sys.argv:
    count = Counter(text.split())
else:
    count = {}
    for line in text.splitlines():
        for w in line.split(" "):
            count[w] = count.get(w, 0) + 1
print(len(count))
for w, n in sorted(count.items(), key=lambda x: (-x[1], x[0]))[:10]:
    print(w, n)
