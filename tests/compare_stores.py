#!/usr/bin/env python3
"""Random vector-store programs must print the same interpreted and compiled.

Builds stores of text (English and Indian-language words), vectors, tones and
images, copies them (value semantics: the copy's graph gets its own generator),
adds more, and searches in every mode with filters, printing ids and scores.

    python3 tests/compare_stores.py [seed] [count] [--native]
"""
import os, pathlib, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
S = tempfile.mkdtemp()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rng = random.Random(int(args[0]) if args else 1)
N = int(args[1]) if len(args) > 1 else 40
NATIVE = "--native" in sys.argv
WORDS = ("rice water crop field rain soil price share stock market bank loan doctor fever health clinic "
         "physics energy force mass light speed the of and to दुनिया पानी खेत தமிழ் மழை TCS Infosys 42 2026").split()

def sentence():
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 9)))

def gen():
    dim = rng.choice([4, 8, 256])
    lines = ["seed(%d)" % rng.randint(0, 50), "var s = store(dim: %d)" % dim if dim != 256 else "var s = store()"]
    for i in range(rng.randint(3, 40)):
        k = rng.random()
        meta = ', {"group": %d}' % rng.randint(0, 2) if rng.random() < 0.6 else ""
        if dim != 256 or k < 0.2:
            lines.append('add(s, "%s"%s, vector: rand(%d))' % (sentence(), meta, dim))
        elif k < 0.75:
            lines.append('add(s, "%s"%s)' % (sentence(), meta))
        elif k < 0.88:
            lines.append("add(s, tone(%d Hz, %d ms)%s)" % (rng.randint(100, 2000), rng.choice([50, 120, 300]), meta))
        else:
            lines.append("add(s, image(ones(%d, %d, 3) * tensor([%.2f, %.2f, %.2f]))%s)" % (
                rng.randint(2, 12), rng.randint(2, 12), rng.random(), rng.random(), rng.random(), meta))
        if rng.random() < 0.08:
            lines.append("var c%d = s" % i)
            lines.append('add(c%d, "%s")' % (i, sentence()) if dim == 256 else
                         'add(c%d, "x", vector: rand(%d))' % (i, dim))
            lines.append("print(c%d, sizeof(c%d))" % (i, i))
    lines.append("print(s, sizeof(s), s.count, get(s, 0))")
    for _ in range(rng.randint(2, 8)):
        top = rng.randint(1, 6)
        mode = rng.choice(["hybrid", "meaning", "keyword"])
        where = ', where: {"group": %d}' % rng.randint(0, 2) if rng.random() < 0.3 else ""
        if dim != 256:
            q = '"%s", vector: rand(%d)' % (sentence(), dim)
        else:
            q = rng.choice(['"%s"' % sentence(), "tone(%d Hz, 120 ms)" % rng.randint(100, 2000)])
        lines.append("for h in search(s, %s, top: %d, mode: \"%s\"%s) { print(h[\"id\"], h[\"score\"], h[\"type\"]) }"
                     % (q, top, mode, where))
    if dim == 256 and rng.random() < 0.5:
        lines.append('print(embed("%s")[0:0] == none)' % sentence() if False else 'print(sum(embed("%s")))' % sentence())
    return "\n".join(lines) + "\n"

bad = compared = 0
for i in range(N):
    t = gen()
    path = os.path.join(S, "st.gn")
    open(path, "w").write(t)
    a = subprocess.run(["python3", "interpreter/ganit.py", path], capture_output=True, text=True)
    if subprocess.run(["compiler/target/release/ganitc", "check", path], capture_output=True).returncode:
        continue
    if NATIVE:
        bb = subprocess.run(["compiler/target/release/ganitc", "build", path, "-o", os.path.join(S, "stx")] + BUILD,
                            capture_output=True, text=True)
        b = bb if bb.returncode else subprocess.run(EXEC + [os.path.join(S, "stx")], capture_output=True, text=True)
    else:
        b = subprocess.run(["compiler/target/release/ganitc", "run", path], capture_output=True, text=True)
    compared += 1
    if a.stdout + a.stderr != b.stdout + b.stderr:
        bad += 1
        if bad <= 3:
            print(t)
            print("--- interp\n" + a.stdout + a.stderr + "--- compiled\n" + b.stdout + b.stderr)
print(f"{compared} random store programs compared, {bad} differ")
sys.exit(1 if bad else 0)
