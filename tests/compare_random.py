#!/usr/bin/env python3
"""Random programs, and every built-in and operator on every kind of value: the
interpreter, `nunnc run` and native code must agree, and none may crash.

    python3 tests/compare_random.py                    # seeds 0 to 299, tests/one_liners.txt, the values
    python3 tests/compare_random.py --programs 5000 --seed 1000 [--native] [--keep]
    python3 tests/compare_random.py --values           # only the values

The programs are wider than those of the other compare_*.py scripts: records in lists in
maps, changes deep inside them after copies were made, closures that share a variable,
functions as values, big and negative numbers, empty lists, names and text in Tamil and
Hindi, loops with break and continue, recursion, units. Each is made from its seed alone, so
"seed 1234" is enough to see one again: --seed 1234 --programs 1 --keep prints it.
"""
import argparse, concurrent.futures, os, pathlib, random, resource, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_checker import interpret_full, nunn  # noqa: E402

WIDE = "this whole number is too big for 64 bits"   # the interpreter's have no limit

# ------------------------------------------------------------------ random programs

NAMES = ["a", "b", "total", "x1", "எண்", "பெயர்", "संख्या", "नाम", "ß", "Δt", "long_name", "_h"]
TEXTS = ["", "a", "Meena", "தமிழ்", "हिंदी पाठ", "a,b,,c", " two  words ", "ÀÉ", "🙂x", "12", "-3.5", 'q\\"q', "l\\nm"]
INTS = [0, 1, 2, 3, 7, 10, 100, 255, 1_000_000, 2 ** 31, 2 ** 40 + 1]
FLOATS = ["0.5", "2.0", "0.1", "3.25", "1000000.5", "0.0001"]


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.n = 0
        self.lines = []
        self.records = {}    # name -> [(field, type)]
        self.fns = []        # (name, [types], result type), callable from here
        self.scopes = [{}]   # name -> (type, can change)
        self.depth = 0
        self.hidden = None   # a variable being given a new value: a text made of several of
                             # itself, in a loop, would fill the memory

    # types: "int" "f64" "text" "bool" "km", ("list", t), ("map", "text" or "int", t), ("rec", name)
    def type_(self, deep=2):
        r = self.r
        k = r.random()
        if deep and k < 0.25: return ("list", self.type_(deep - 1))
        if deep and k < 0.35: return ("map", r.choice(["text", "int"]), self.type_(deep - 1))
        if self.records and k < 0.5: return ("rec", r.choice(list(self.records)))
        return r.choice(["int", "int", "int", "f64", "text", "text", "bool", "km"])

    def name(self, prefix=None):
        self.n += 1
        return f"{prefix or self.r.choice(NAMES)}{self.n}"

    def text_of(self, t):
        if t == "km": return "Length"
        if t[0] == "list": return f"list<{self.text_of(t[1])}>"
        if t[0] == "map": return f"map<{t[1]}, {self.text_of(t[2])}>"
        return t[1] if t[0] == "rec" else t

    def out(self, line):
        self.lines.append("    " * (len(self.scopes) - 1) + line)

    def seen(self, want=None, change=False):
        found = {}
        for s in self.scopes: found.update(s)
        return [n for n, (t, c) in found.items() if (want is None or t == want) and (c or not change) and n != self.hidden]

    def kind(self, name):
        for s in reversed(self.scopes):
            if name in s: return s[name][0]

    def places(self, want, change=False):
        """Expressions that name a value of a type, some of them inside others."""
        found = []
        def walk(e, t, deep):
            if t == want: found.append(e)
            if deep and t[0] == "rec":
                for f, ft in self.records[t[1]]: walk(f"{e}.{f}", ft, deep - 1)
            if deep and t[0] == "list" and self.r.random() < 0.5: walk(f"{e}[{self.r.choice(['0', '-1', '1'])}]", t[1], deep - 1)
            if deep and t[0] == "map" and self.r.random() < 0.3:
                walk(f"{e}[{self.key(t[1])}]", t[2], deep - 1)
        for n in self.seen(change=change): walk(n, self.kind(n), 2)
        return found

    def key(self, k):
        return self.r.choice(['"a"', '"தமிழ்"', '"k"']) if k == "text" else self.r.choice(["0", "1", "-5", "12345678901"])

    def literal(self, t, d=2):
        r = self.r
        if t == "int":
            return str(r.choice(INTS)) if r.random() < 0.5 else str(r.randint(-20, 20))
        if t == "f64": return r.choice(["", "-"]) + r.choice(FLOATS)
        if t == "text": return f'"{r.choice(TEXTS)}"'
        if t == "bool": return r.choice(["true", "false"])
        if t == "km": return f"{r.randint(0, 50)} {r.choice(['km', 'm', 'cm'])}"
        if t[0] == "list":
            n = r.choice([0, 1, 2, 2, 3, 3, 4])
            if t[1] == "int" and r.random() < 0.3: return f"({r.randint(-3, 3)}..{r.randint(-3, 12)})"
            return "[" + ", ".join(self.expr(t[1], d - 1) for _ in range(n)) + "]"
        if t[0] == "map":
            keys = r.sample(['"a"', '"தமிழ்"', '"k"'] if t[1] == "text" else ["0", "1", "(-5)", "12345678901"], r.randint(0, 3))
            return "{" + ", ".join(f"{k}: {self.expr(t[2], d - 1)}" for k in keys) + "}"
        fields = self.records[t[1]]
        cut = r.randint(0, len(fields))
        return f"{t[1]}(" + ", ".join((f"{f}: " if i >= cut else "") + self.expr(ft, d - 1)
                                      for i, (f, ft) in enumerate(fields)) + ")"

    def unseen(self, t, other=0.1):
        """A value the checker knows nothing about; now and then of another type."""
        t = self.r.choice(["int", "text", "bool", "f64"]) if self.r.random() < other else t
        if t == "int": return f'from_json("{self.r.randint(-9, 99)}")'
        if t == "f64": return f'from_json("{self.r.choice(["0.5", "-2.25", "1e3"])}")'
        if t == "bool": return f'from_json("{self.r.choice(["true", "false"])}")'
        if t == "text": return f'from_json("\\"{self.r.choice(["x", "தமிழ்", ""])}\\"")'
        if t == ("list", "int"): return f'from_json("{[self.r.randint(-9, 99) for _ in range(self.r.randint(0, 3))]}")'
        if t == ("map", "text", "int"): return 'from_json("{\\"a\\": 5, \\"k\\": -1}")'

    def expr(self, t, d=3):
        r = self.r
        if r.random() < 0.04:
            e = self.unseen(t)
            if e: return e
        if d <= 0 or r.random() < 0.2:
            p = self.places(t) if r.random() < 0.75 else None
            return r.choice(p) if p else self.literal(t, d)
        fns = [f for f in self.fns if f[2] == t]
        if fns and r.random() < 0.25:
            f = r.choice(fns)
            cut = r.randint(0, len(f[1])) if f[3] and r.random() < 0.3 else len(f[1])
            return f"{f[0]}(" + ", ".join((f"{n}: " if i >= cut else "") + self.expr(a, d - 1)
                                          for i, (n, a) in enumerate(zip(f[3] or f[1], f[1]))) + ")"
        e = lambda u: self.expr(u, d - 1)
        some = lambda: self.type_(1)
        if t == "int":
            return r.choice([
                lambda: f"({e('int')} {r.choice('+-*')} {e('int')})",
                lambda: f"({e('int')} % {r.choice([2, 3, 10, -7, 1000])})",
                lambda: f"floor({e('int')} / {r.choice([2, 3, 7, -4])})",
                lambda: f"len({e(r.choice(['text', ('list', some()), ('map', 'text', some())]))})",
                lambda: f"-{e('int')}" if r.random() < 0.5 else f"abs({e('int')})",
                lambda: f"sum({e(('list', 'int'))})",
                lambda: f"∑(i in {e(('list', 'int'))}) (i * {r.randint(-3, 3)})",
                lambda: f"{r.choice(['min', 'max'])}({e('int')}, {e('int')})",
                lambda: f"round({e('f64')})",
                lambda: f"find({e('text')}, {e('text')})",
                lambda: (lambda x: f"({x} · {x})")(e(('list', 'int'))),
                lambda: f"int({e('bool')})",
                lambda: f"apply({r.choice(['abs', 'floor', 'ceil', 'round'])}, {e('int')})",
                lambda: f"sum(each({r.choice(['abs', 'floor', 'round'] * 3 + ['text'] + [f[0] for f in self.fns if f[1:3] == (['int'], 'int')])}, {e(('list', 'int'))}))",
                lambda: f"({r.randint(-9, 9)})^{r.randint(0, 5)}"])()
        if t == "f64":
            return r.choice([
                lambda: f"({e('f64')} {r.choice('+-*')} {e(r.choice(['f64', 'int']))})",
                lambda: f"({e('f64')} / {e('f64')})",
                lambda: f"sqrt(abs({e('f64')}))",
                lambda: f"round({e('f64')}, {r.randint(1, 4)})",
                lambda: f"float({e('int')})",
                lambda: f"value({e('km')} / 1 m) * 1.0",
                lambda: f"sum([{e('f64')}, {e('f64')}])"])()
        if t == "text":
            return r.choice([
                lambda: f"({e('text')} + {e(r.choice(['int', 'f64', 'text', 'bool', 'km']))})",
                lambda: f"text({e(some())})",
                lambda: f"{r.choice(['upper', 'lower', 'trim'])}({e('text')})",
                lambda: f"join({e(('list', 'text'))}, {e('text')})",
                lambda: f"replace({e('text')}, \"a\", {e('text')})",
                lambda: f"type({e(some())})",
                lambda: f"apply({r.choice(['text', 'upper', 'lower', 'type', 'trim'])}, {e('text')})",
                lambda: f"join(each({r.choice(['text', 'lower', 'upper'])}, words({e('text')})), \"-\")",
                lambda: f"{e('text')}[{r.randint(-2, 2)}]"])()
        if t == "bool":
            u = some()
            return r.choice([
                lambda: f"({e('int')} {r.choice(['<', '<=', '>', '>=', '==', '!='])} {e(r.choice(['int', 'f64']))})",
                lambda: f"({e(u)} {r.choice(['==', '!='])} {e(u)})",
                lambda: f"({e('bool')} {r.choice(['and', 'or'])} {e('bool')})",
                lambda: f"(not {e('bool')})",
                lambda: f"has({e(('list', 'int'))}, {e('int')})",
                lambda: f"has({e(('map', 'text', u))}, {e('text')})",
                lambda: f"has({e('text')}, {e('text')})",
                lambda: f"({e('km')} < {e('km')})"])()
        if t == "km":
            return r.choice([
                lambda: f"({e('km')} {r.choice('+-')} {e('km')})",
                lambda: f"({e('km')} * {e(r.choice(['int', 'f64']))})",
                lambda: f"({e('km')} to {r.choice(['m', 'km', 'cm'])})",
                lambda: f"sum([{e('km')}, {e('km')}])",
                lambda: f"mean([{e('km')}, {e('km')}])"])()
        if t == ("list", "int") and r.random() < 0.4:
            return r.choice([lambda: f"({e(t)} * {e('int')})", lambda: (lambda x: f"({x} - {x})")(e(t))])()
        if t == ("list", "text") and r.random() < 0.5:
            return r.choice([lambda: f"split({e('text')}, \",\")", lambda: f"words({e('text')})", lambda: f"lines({e('text')})",
                             lambda: f"keys({e(('map', 'text', some()))})"])()
        if t[0] == "list" and r.random() < 0.15: return f"values({e(('map', 'int', t[1]))})"
        return self.literal(t, d)

    def declare(self, change=None):
        r = self.r
        t = self.type_()
        value = self.expr(t)
        n = self.name() if r.random() < 0.98 or not self.seen() or len(self.scopes) == 1 else r.choice(self.seen())
        if n in self.scopes[-1] or n.startswith("loop"): n = self.name()
        change = r.random() < 0.8 if change is None else change
        typed = f": {self.text_of(t)}" if r.random() < 0.3 else ""
        self.out(f"{'var' if change else 'let'} {n}{typed} = {value}")
        self.scopes[-1][n] = (t, change)
        return n

    def body(self, size, loop, result=None, names=()):
        self.scopes.append(dict(names))
        inner = len(self.fns)
        for _ in range(self.r.randint(1, size)): self.statement(loop, result)
        del self.fns[inner:]          # functions made inside are not seen outside
        self.scopes.pop()

    def statement(self, loop=False, result=None):
        r = self.r
        k = r.random()
        self.depth += 1
        if k < 0.22 or self.depth > 4: self.declare()
        elif k < 0.5:
            t = self.type_()
            places = self.places(t, change=True)
            if places:
                p = r.choice(places)
                value = lambda t: r.random() < 0.15 and self.unseen(t, 0.5) or self.expr(t)
                if r.random() < 0.8: self.hidden = p.split(".")[0].split("[")[0]
                if t[0] == "list" and r.random() < 0.6: self.out(f"push({p}, {value(t[1])})")
                elif t[0] == "map" and r.random() < 0.6: self.out(f"{p}[{self.key(t[1])}] = {value(t[2])}")
                elif t[0] == "map" and r.random() < 0.3:
                    key = self.key(t[1])
                    self.out(f"if has({p}, {key}) {{ remove({p}, {key}) }}")
                else: self.out(f"{p} = {value(t)}")
                self.hidden = None
        elif k < 0.62:
            self.out(f"if {self.expr('bool')} {{")
            self.body(3, loop, result)
            if r.random() < 0.5:
                self.out("} else {")
                self.body(3, loop, result)
            self.out("}")
        elif k < 0.75:
            over = r.choice([("list", self.type_(1)), "text", ("map", "text", "int")])
            n = self.name("loop")
            self.out(f"for {n} in {self.expr(over, 2)} {{")
            self.body(3, True, result, {n: ("text" if over == "text" or over[0] == "map" else over[1], False)})
            self.out("}")
        elif k < 0.8:
            n = self.name("count")
            self.out(f"var {n} = 0")
            self.out(f"while {n} < {r.randint(1, 6)} {{")
            self.out(f"    {n} = {n} + 1")
            self.body(2, True, result)
            self.out("}")
        elif k < 0.84 and loop: self.out(f"if {self.expr('bool')} {{ {r.choice(['break', 'continue'])} }}")
        elif k < 0.87 and result: self.out(f"if {self.expr('bool')} {{ return {self.expr(result)} }}")
        elif k < 0.92 and self.depth < 3: self.function()
        elif k < 0.94: self.maker()
        else: self.out(f"print({', '.join(self.expr(self.type_()) for _ in range(r.randint(1, 3)))})")
        self.depth -= 1

    def maker(self):
        """A function made by another function, used where it is (tests/cases/fn_from_fn.nn)."""
        make, up, n = self.name("make"), self.r.choice(["up", "down", self.name("fn_")]), self.name()
        self.out(f"fn {make}({n}: int) {{ var here = {n}  fn {up}(k: int) {{ here = (here * 3 + k) % 1000  return here + {n} }}  return {up} }}")
        for _ in range(self.r.randint(1, 2)):
            made = self.name("made")
            self.out(f"let {made} = {make}({self.expr('int')})")
            self.fns.append((made, ["int"], "int", None))

    def function(self):
        r = self.r
        n, params, result = self.name("fn_"), [self.type_(1) for _ in range(r.randint(0, 3))], self.type_(1)
        names = [self.name() for _ in params]
        typed = r.random() < 0.5
        task = r.random() < 0.1
        self.out(f"{'task' if task else 'fn'} {n}(" + ", ".join(p + (f": {self.text_of(t)}" if typed else "") for p, t in zip(names, params)) + ")"
                 + (f" -> {self.text_of(result)}" if r.random() < 0.5 else "") + (" memory <= 100 MB" if task else "") + " {")
        self.scopes.append({p: (t, False) for p, t in zip(names, params)})
        inner = len(self.fns)
        for _ in range(r.randint(0, 4)): self.statement(False, result)
        self.out(f"return {self.expr(result)}")
        self.scopes.pop()
        del self.fns[inner:]          # functions made inside are not seen outside
        self.out("}")
        self.fns.append((n, params, result, names))

    def program(self):
        r = self.r
        self.out("fn apply(f, x) { return f(x) }")
        self.out("fn each(f, xs) { var out = []  for x in xs { push(out, f(x)) }  return out }")
        for _ in range(r.randint(0, 2)):
            n, fields = self.name("Rec"), [(self.name("f"), self.type_(1)) for _ in range(r.randint(1, 3))]
            self.out(f"record {n} {{ " + ", ".join(f"{f}: {self.text_of(t)}" for f, t in fields) + " }")
            self.records[n] = fields
        for _ in range(r.randint(1, 3)): self.declare(True)
        self.function()
        if r.random() < 0.4:   # two closures that share a variable
            a, b, m = self.name("fn_"), self.name("make"), self.name()
            self.out(f"fn {b}() {{ var {m} = {self.expr('int')}  fn up(k) {{ {m} = {m} + k  return {m} }}  return up }}")
            self.out(f"let {a} = {b}()")
            self.out(f"let {a}b = {b}()")
            self.out(f"print({a}(2), {a}(3), {a}b(1), {a}(1))")
        if r.random() < 0.3: self.maker()
        for _ in range(r.randint(3, 12)): self.statement()
        for n in self.scopes[0]: self.out(f'print("{n}", {n})')
        return "\n".join(self.lines) + "\n"


# ------------------------------------------------------------------ every value

VALUES = ['0', '1', '-7', '0.5', '-2.5', 'true', 'false', 'none', '""', '"abc"', '"தமிழ் İß"', '" 12 "', '"१२"', '"1_000"',
          '"nan"', '"x1.5"', 'char(28) + "x" + char(133)', '[]', '[1, 2]', '[1.5, true]', '["b", "a"]', '[[1], [2, 3]]',
          '[1 km, 200 m]', '[1 km, 3 s]', '[1, 2 km]', '[1, "a"]', '{}', '{"a": 1}', '{1: 2, 2.5: "x"}', 'P(1, "q")',
          'g', 'sqrt', '5 km', '-3 s', 'tensor([1.0, -2.0])', 'tensor([[1, 2], [3, 4]])']
ONE = """len abs min max sum sqrt value unit sin cos tan log floor ceil round text int float type sizeof mean keys values
    has norm tensor zeros ones eye transpose relu softmax argmax words tokens lines join lower upper char_kind code char
    from_json bits from_bits trim bit_not exists dequantize concat image chunks split pixels gray get embed store print dot
    seed file_sha512 read delete""".split()
TWO = """min max round has join split find dot bit_and bit_or bit_xor shift_left shift_right wrap_add wrap_mul reshape
    quantize chunks""".split()
OPERATORS = "+ - * / % · == != < <= > >=".split()
USES = ["return -a", "return √a", "return not a", "return a²", "return ∑(i in a) i", "return a[0]", "return a[-1]", 'return a["a"]',
        "return a[a]", "return a.a", "return a.T", "return a()", "return a(1)", "return a to m",
        "for i in a { print(i) }", "if a { print(1) }", "var b = a  push(b, 1)  print(b, a)", "var b = a  remove(b, 1)  print(b)",
        "var b = a  remove(b, a)", "var b = a  b[0] = 5  print(b, a)", "var b = a  b[a] = 5  print(b)", "var b = a  b.a = 5  print(b)",
        'print([a, a], {"k": a})', "let b: int = a print(b)", "let b: f64 = a print(b)", "let b: list<int> = a print(b)",
        "let b: map<text, int> = a print(b)", "let b: P = a print(b)", "print(P(a, a))", "print({a: 1})", "print(1..a)"]


def value_programs():
    start = "record P { a: int, b: text }\nfn g(x) { return x }\n"
    for body in [f"return {f}(a)" for f in ONE] + USES:
        for v in VALUES: yield f"{body} | {v}", f"{start}fn f(a) {{ {body} }}\nprint(f({v}))\n"
    for body in [f"return {f}(a, b)" for f in TWO] + [f"return a {o} b" for o in OPERATORS]:
        for v in VALUES:
            for w in VALUES: yield f"{body} | {v} | {w}", f"{start}fn f(a, b) {{ {body} }}\nprint(f({v}, {w}))\n"


def one_liners():
    """tests/one_liners.txt: what people try first, and the corners of the language."""
    for line in (ROOT / "tests" / "one_liners.txt").read_text(encoding="utf-8").split("\n"):
        if line and not line.startswith("# "): yield line, line + "\n"


# ------------------------------------------------------------------ comparing

def little_memory(): resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))


def compiled(folder, k, text, native):
    path = folder / f"p{k}.nn"
    path.write_text(text, encoding="utf-8")
    said = []
    def run(cmd):
        try: r = subprocess.run(cmd, capture_output=True, timeout=30, cwd=folder, preexec_fn=little_memory)
        except subprocess.TimeoutExpired: return "timeout\n"
        crash = f"crash: status {r.returncode}\n" if r.returncode not in (0, 1) else ""
        return r.stdout.decode("utf-8", "backslashreplace") + r.stderr.decode("utf-8", "backslashreplace") + crash
    said.append(("nunnc run", run([str(NUNNC), "run", str(path)])))
    if native:
        exe = folder / f"p{k}.out"
        built = run([str(NUNNC), "build", str(path), "-o", str(exe)])
        said.append(("native", run([str(exe)]) if exe.exists() else built))
        if exe.exists(): exe.unlink()
    path.unlink()
    return said


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--native", action="store_true", help="native programs too")
    ap.add_argument("--values", action="store_true", help="only every built-in on every value")
    ap.add_argument("--keep", action="store_true", help="print the programs")
    ap.add_argument("--show", type=int, default=6, help="how many differences to print")
    o = ap.parse_args()
    if not NUNNC.exists(): sys.exit("build the compiler first: cd compiler && cargo build --release")
    jobs = []
    if not o.values: jobs += [(f"seed {s}", Gen(s).program()) for s in range(o.seed, o.seed + o.programs)]
    if o.values or "--programs" not in sys.argv: jobs += list(one_liners()) + list(value_programs())
    ran = full = stopped = unbuilt = wide = differ = crashed = 0
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        folder = pathlib.Path(folder)
        (folder / "d").mkdir()
        for name, data in {"bom.csv": b"\xef\xbb\xbfa,b\n1,2\n", "bad.txt": b"a\xff\xfeb", "bad.png": b"\x89PNG broken",
                           "bad.wav": b"RIFFxx", "bad.json": b'{"a":'}.items(): (folder / name).write_bytes(data)
        said = pool.map(lambda j: compiled(folder, j[0], j[1][1], o.native and j[1][0].startswith("seed")), enumerate(jobs))
        for (what, text), results in zip(jobs, said):
            if o.keep: print(f"--- {what} ---\n{text}")
            if any("memory allocation" in got for _, got in results):   # a text that doubles in a loop
                full += 1
                continue
            out, err = interpret_full(text, folder / "p.nn")
            bad = [] if not (out + err).count("crash: ") or "crash: " in text else [("interpreter", out + err)]
            for way, got in results:
                if got == out + err: continue
                # compiled whole numbers are 64-bit: up to there the output must be the same
                if "the compiler cannot build" in got: unbuilt += 1
                elif WIDE in got and out.startswith(got[:got.index("Error")]): wide += 1
                elif "Error" in got and got.startswith("Error") and not out.startswith(got) and checker_first(text, got, folder, out + err): stopped += 1
                else: bad.append((way, got))
            if bad:
                differ += 1
                if differ <= o.show:
                    print(f"DIFFERENT: {what}\n{text if what.startswith('seed') else ''}--- interpreter ---\n{out}{err}")
                    for way, got in bad: print(f"--- {way} ---\n{got}")
            else: ran += 1
    print(f"{len(jobs)} programs: {ran} the same everywhere ({wide} went past 64 bits, {unbuilt} use what the compiler cannot build yet, {stopped} stopped by the checker "
          f"at a mistake the interpreter never came to), {full} filled the memory, {differ} differ")
    sys.exit(1 if differ else 0)


def checker_first(text, got, folder, expected):
    """nunnc check stops a program before it runs, perhaps at a mistake on a line that the
    interpreter does not come to."""
    path = folder / "check.nn"
    path.write_text(text, encoding="utf-8")
    r = subprocess.run([str(NUNNC), "check", str(path)], capture_output=True, text=True)
    return r.returncode != 0 and r.stderr == got


if __name__ == "__main__":
    nunn.T.np.seterr(all="ignore")
    sys.setrecursionlimit(100000)
    main()
