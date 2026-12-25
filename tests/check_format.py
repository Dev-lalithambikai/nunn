#!/usr/bin/env python3
"""The formatter (devtools/fmt.nn, compiled) never changes what a program means: on every .nn
file in the repository, on those files with their spaces shaken, and on random programs, the
Rust parser reads the same program before and after, every comment is still there in the same
order, and formatting twice changes nothing more. Files with other spaces in the same lines
get one and the same layout.

    python3 tests/check_format.py [--programs 400] [--seed 1]"""
import argparse, pathlib, random, re, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PIECE = re.compile(r'(//[^\n]*)|("(?:\\[^\n]|[^"\\\n])*")|(\n)|([ \t\r]+)|([0-9][0-9_]*(?:\.[0-9]+)?)|(->|\.\.|[=!<>]=|\*\*)|([^\W\d]\w*)|(.)')

def programs():
    """Every Nunn program in the repository (as git knows them: other tests write scratch files)."""
    names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.nn"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [ROOT / n for n in names if n and (ROOT / n).exists()]

def tree(path):
    r = subprocess.run([str(NUNNC), "sexpr", str(path)], capture_output=True, text=True)
    return None if r.returncode else re.sub(r"\((\w+) \d+", r"(\1", r.stdout)

def comments(text):
    return [m[1].rstrip() for m in PIECE.finditer(text) if m[1]]

def shaken(text, rnd):
    """The same words on the same lines, with other spaces between them."""
    out, start = [], True
    for m in PIECE.finditer(text):
        if m[3]:
            out.append(rnd.choice(["", " ", "\t"]) + "\n" + "\n" * rnd.choice([0, 0, 0, 0, 2])); start = True
            if rnd.random() < .5: out.append(" " * rnd.randrange(9))
        elif m[4]:
            if not start: out.append(rnd.choice([" ", "  ", "\t", "     "]))
        else:
            out.append(m[0]); start = False
            if m[8] and m[0] in "()[]{},+=·%":   # a space beside these changes nothing
                out.append(rnd.choice(["", "", " "]))
    return "".join(out)

class Maker:
    """Random programs that parse, in every form the grammar has."""
    def __init__(self, rnd): self.r, self.loops, self.fns = rnd, 0, 0
    def one(self, *fs): return self.r.choice(fs)
    def sp(self): return self.r.choice(["", " ", " ", "  ", "\t"])
    def some(self, f, most=3): return [f() for _ in range(self.r.randrange(most + 1))]
    def name(self): return self.one("a", "x1", "total", "कुल", "மதிப்பு", "_p", "to", "as", "memory", "list", "m", "s", "π", "σ_2")
    def brackets(self, a, items, b):
        brk = lambda: self.r.choice(["", "", "", " ", "\n", "\n  ", " // note, with [ and {\n"])
        return a + brk() + ("," + self.sp()).join(i + brk() for i in items) + (brk() if items else self.sp()) + b
    def unit(self):
        a = lambda: self.one("m", "km", "kg", "s", "h", "GB") + self.one("", "", "²", "³", "^2", " ^ 3")
        return a() + "".join(self.sp() + self.one("/", "*", "·") + self.sp() + a() for _ in range(self.r.randrange(3)))
    def text(self): return '"' + self.one("", "a  b", "// no", "\\\"", "{", "வணக்கம்", "tab\\t") + '"'
    def type(self, d=2):
        t = self.one("int", "f64", "text", "Force", "Matrix<f64, n , [3,4]>", "Vector < f32,3 >")
        if d and self.r.random() < .4: t = self.one(f"list<{self.type(d-1)}>", f"map <text,{self.sp()}{self.type(d-1)} >")
        return t
    def value(self, d):
        num = self.one("7", "1_000", "3.140", "0")
        if d <= 0: return self.one(num, num + self.sp() + self.unit(), self.text(), self.name(), "true", "none")
        v = lambda: self.value(d - 1)
        k = self.r.randrange(13)
        if k < 4:
            op = self.one("+", "-", "*", "/ ", "%", "·", "×", "÷", "==", "!=", "<", "<=", "≥", "and", "or")
            word = op in ("and", "or")
            after = " " if word else self.sp()
            if self.r.random() < .15: after = "\n   "
            before = " " if word else self.sp()
            if op not in "+-" and self.r.random() < .1: before = "\n "
            return v() + before + op + after + v()
        if k == 4: return self.one("-", "√", "- ", "not ") + "(" + v() + ")"
        if k == 5: return "(" + self.sp() + v() + self.sp() + ")" + self.one("", "²", "³", "^2", " ^ -x", " ** (2)")
        if k == 6: return self.name() + self.sp() + self.brackets("(", self.some(v) + self.one([], [self.name() + self.sp() + ":" + self.sp() + v()]), ")")
        if k == 7: return self.brackets("[", self.some(v, 4), "]")
        if k == 8: return self.brackets("{", [v() + self.sp() + ":" + self.sp() + v() for _ in range(self.r.randrange(3))], "}")
        if k == 9: return "∑" + self.sp() + "(i in " + v() + ")" + self.sp() + "(" + v() + ")"
        if k == 10: return "(" + v() + ")" + self.sp() + ".." + self.sp() + v()
        if k == 11: return self.name() + self.sp() + "[" + v() + "]" + self.one("", ".x", " . T")
        return "(" + self.value(0) + " to " + self.unit() + ")"
    def block(self, d):
        if self.r.random() < .2: return "{" + self.sp() + self.statement(0) + self.sp() + "}"
        return "{" + self.one("", " // why") + "\n" + self.body(d) + self.one("", "  ", "\t\t") + "}"
    def loop(self, d):
        self.loops += 1; b = self.block(d); self.loops -= 1
        return b
    def fn(self, d):
        was, self.loops = self.loops, 0
        self.fns += 1; b = self.block(d); self.fns -= 1; self.loops = was
        return b
    def params(self): return self.brackets("(", self.some(lambda: self.name() + self.one("", self.sp() + ":" + self.sp() + self.type())), ")")
    def statement(self, d):
        v, sp = lambda: self.value(self.r.randrange(4)), self.sp
        k = self.r.randrange(15 if d > 0 else 7)
        if k <= 2: return self.one("let ", "var  ") + self.name() + self.one("", sp() + ":" + sp() + self.type()) + sp() + "=" + self.one(sp(), "\n") + v()
        if k == 3: return self.name() + self.one("", "[" + v() + "]", ".f") + sp() + "=" + sp() + v()
        if k == 4: return "print(" + v() + ")"
        if k == 5: return self.one("return " + v() if self.fns else v(), "break" if self.loops else "import a . b as  c")
        if k == 6: return "import lib.maths"
        if k <= 8: return "if " + v() + " " + self.block(d - 1) + self.one("", " else " + self.block(d - 1), "\nelse if x " + self.block(d - 1), "// so\nelse{ }")
        if k == 9: return "while  " + v() + self.one(" ", "\n") + self.loop(d - 1)
        if k == 10: return "for i in " + v() + " " + self.loop(d - 1)
        if k == 11: return "fn " + self.name() + sp() + self.params() + self.one("", sp() + "->" + sp() + self.type()) + sp() + self.fn(d - 1)
        if k == 12: return "task t " + self.params() + self.one(" ", "\n") + "memory <= 2 KB" + self.one(" ", "\n  ") + "latency<5 ms" + self.one("\n", " power eco ") + self.fn(d - 1)
        if k == 13: return "record R " + self.brackets("{", ["f%d" % n + sp() + ":" + self.type() + self.one("", sp() + "=" + sp() + self.value(1)) for n in range(self.r.randrange(4))], "}")
        return v()
    def body(self, d):
        return "".join(self.one("", " ", "    ", "\t", "\n\n\n") + self.one("", "", "", "// a comment\n", "//   ஏன்?  \n") + self.statement(d) + self.one("", "", "  // after", "//x") + "\n"
                       for _ in range(self.r.randrange(1, 6)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    rnd = random.Random(o.seed)
    bad = 0
    def wrong(name, what):
        nonlocal bad
        bad += 1; print(f"FAIL {name}: {what}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fmt = tmp / "fmt"
        subprocess.run([str(NUNNC), "build", str(ROOT / "devtools" / "fmt.nn"), "-o", str(fmt)], check=True)
        for sub in ("before", "after"): (tmp / sub).mkdir()
        shaken_of = {}
        files = programs()
        for n, p in enumerate(sorted(files)):
            text = p.read_text(encoding="utf-8")
            name = "file%03d_%s" % (n, p.name)
            (tmp / "before" / name).write_text(text, encoding="utf-8")
            (tmp / "before" / ("shaken_" + name)).write_text(shaken(text, rnd), encoding="utf-8")
            shaken_of["shaken_" + name] = name
        tried = made = 0
        while made < o.programs and tried < o.programs * 20:
            tried += 1
            p = tmp / "before" / ("random%05d.nn" % tried)
            p.write_text(Maker(rnd).body(3), encoding="utf-8")
            if tree(p) is None: p.unlink()
            else: made += 1
        for p in (tmp / "before").iterdir(): shutil.copy(p, tmp / "after")
        once = subprocess.run([str(fmt), str(tmp / "after")], capture_output=True, text=True)
        if " formatted, " not in once.stdout or "would change this program" in once.stdout: wrong("fmt", once.stdout[-2000:] + once.stderr)
        first = {p.name: p.read_text(encoding="utf-8") for p in (tmp / "after").iterdir()}
        twice = subprocess.run([str(fmt), "--check", str(tmp / "after")], capture_output=True, text=True).stdout
        if not re.search(r"^0 to format, ", twice, re.M): wrong("twice", twice[-3000:])
        layouts = 0
        for p in sorted((tmp / "before").iterdir()):
            text = p.read_text(encoding="utf-8")
            t = tree(p)
            if t is None:       # a program with a mistake is left as it is
                if first[p.name] != text: wrong(p.name, "has a mistake, and was changed")
                continue
            if tree(tmp / "after" / p.name) != t: wrong(p.name, "means something else")
            if comments(first[p.name]) != comments(text): wrong(p.name, "comments changed")
            if p.name in shaken_of:
                layouts += 1
                # empty lines, and comments set under each other, are the writer's choice
                flat = lambda s: [" ".join(l.split()) if "//" in l else l for l in s.split("\n") if l.strip()]
                a, b = flat(first[p.name]), flat(first[shaken_of[p.name]])
                if a != b:
                    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), 0)
                    wrong(p.name, f"another layout: {a[n]!r} and {b[n]!r}")
        print(f"{len(files)} files, {layouts} of them shaken, {made} random programs: {bad} wrong")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
