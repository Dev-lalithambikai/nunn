#!/usr/bin/env python3
"""Nunn's numbers against mathematics: not against the interpreter, which can be wrong too.

The right answers come from Python's whole numbers, `fractions` and `decimal`, from series
worked out here in whole numbers, and from the published values of the units. Each check is
one printed line of a Nunn program, run by the interpreter, `nunnc run` and as a native
program (NUNN_TARGET and NUNN_EXEC choose another processor; see native_target.py).

    python3 tests/check_numbers.py [--seed n] [--only section]
"""
import concurrent.futures, math, os, pathlib, random, re, struct, subprocess, sys, tempfile
from decimal import Decimal, getcontext
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_target import BUILD, EXEC, TARGET  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = str(ROOT / "compiler/target/release/nunnc")
WORK = tempfile.mkdtemp()
arg = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
rng = random.Random(int(arg("--seed", 1)))
getcontext().prec = 80
TOP = 2**63
INF, NAN = math.inf, math.nan
SECTIONS = []        # (title, [(line of Nunn, what is right)], lines before them)
HELPERS = """
fn addi(a: int, b: int) -> int { return a + b }
fn subi(a: int, b: int) -> int { return a - b }
fn muli(a: int, b: int) -> int { return a * b }
fn modi(a: int, b: int) -> int { return a % b }
fn divi(a: int, b: int) { return a / b }
fn powi(a: int, b: int) { return a ^ b }
fn addf(a: f64, b: f64) -> f64 { return a + b }
fn mulf(a: f64, b: f64) -> f64 { return a * b }
fn divf(a: f64, b: f64) -> f64 { return a / b }
fn modf(a: f64, b: f64) -> f64 { return a % b }
fn powf(a: f64, b: f64) -> f64 { return a ^ b }
fn floorf(a: f64) -> int { return floor(a) }
fn ceilf(a: f64) -> int { return ceil(a) }
fn cmp(a: int, b: f64) -> text { return text(a < b) + text(a <= b) + text(a == b) + text(b < a) + text(b >= a) + text(a != b) }
fn cmpf(a: f64, b: f64) -> text { return text(a < b) + text(a <= b) + text(a == b) + text(b < a) + text(b >= a) + text(a != b) }
fn ways(a: f64, b: f64) -> int {
    var n = 0
    if a < b { n = n + 1 }
    if a <= b { n = n + 2 }
    if a == b { n = n + 4 }
    if a > b { n = n + 8 }
    if a >= b { n = n + 16 }
    if a != b { n = n + 32 }
    if not (a < b) { n = n + 64 }
    if a < b or b < a { n = n + 128 }
    while a < b { return n + 256 }
    return n
}
fn sqrtf(a: f64) -> f64 { return sqrt(a) }
fn sinf(a: f64) -> f64 { return sin(a) }
fn cosf(a: f64) -> f64 { return cos(a) }
fn tanf(a: f64) -> f64 { return tan(a) }
fn expf(a: f64) -> f64 { return exp(a) }
fn logf(a: f64) -> f64 { return log(a) }
"""

# ---------------------------------------------------------------- numbers in and out
def bits(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]

def unbits(n):
    return struct.unpack("<d", struct.pack("<q", n))[0]

def f(x):
    """A decimal in Nunn, to the last bit."""
    n = bits(float(x))
    return f"from_bits({n})" if n != -TOP else "(-0.0)"

def i(n):
    return f"({n})" if n > -TOP else f"({n + 1} - 1)"

def lst(xs):
    return "[" + ", ".join(i(x) if isinstance(x, int) else f(x) for x in xs) + "]"

def nearest(q):
    """The decimal nearest to a fraction (Python divides whole numbers with one rounding)."""
    try:
        return q.numerator / q.denominator
    except OverflowError:
        return INF if q > 0 else -INF

def to_type(x, t):
    """x (an f64) rounded to a tensor type, half to even."""
    if t == "f64" or math.isnan(x) or math.isinf(x):
        return x
    code = {"f32": "f", "f16": "e"}[t]
    try:
        return struct.unpack(code, struct.pack(code, x))[0]
    except OverflowError:
        return math.copysign(INF, x)

class Near:
    """Right when within `ulps` units in the last place (and `more`) of an exact value."""
    def __init__(self, exact, ulps, more=0):
        self.exact, self.ulps, self.more = Fr(exact), ulps, Fr(more)
    def error(self, x):
        if not math.isfinite(x):
            return 0.0 if x == nearest(self.exact) else INF
        return max(0.0, float((abs(Fr(x) - self.exact) - self.more) / Fr(math.ulp(nearest(self.exact)))))
    def __repr__(self):
        return f"within {self.ulps} ulp of {nearest(self.exact)!r}"

class Told:
    """Right when the program stops with a mistake that says this."""
    def __init__(self, text, exact=None):
        self.text, self.exact = text, exact   # exact: what the interpreter may give instead
    def __repr__(self):
        return f"told {self.text!r}"

def section(title, before=""):
    checks = []
    SECTIONS.append((title, checks, before))
    return lambda line, right: checks.append((line, right))

def same(x, y):
    return bits(x) == bits(y) or (math.isnan(x) and math.isnan(y))

# ---------------------------------------------------------------- 1. whole numbers and decimals
def whole_number():
    k = rng.random()
    if k < 0.3: return rng.choice([1, -1]) * (TOP - rng.randint(1, 5))
    if k < 0.5: return rng.choice([1, -1]) * (2**53 + rng.randint(-3, 3))
    if k < 0.8: return rng.choice([1, -1]) * rng.getrandbits(rng.randint(1, 62))
    return rng.randint(-9, 9)

def decimal_number():
    k = rng.random()
    if k < 0.6: return rng.choice([1, -1]) * rng.uniform(1, 2) * 2.0 ** rng.randint(-60, 60)
    if k < 0.8: return unbits(rng.getrandbits(64) - TOP) if rng.random() < 0.5 else float(rng.randint(-99, 99))
    return rng.choice([0.0, -0.0, 0.5, -0.5, 1.5, 2.5, 1e308, 5e-324, INF, -INF, NAN, 0.1])

def exact_op(op, a, b):
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    return a - b * (a // b)          # %: the sign of the divisor

def whole_numbers():
    chk = section("whole numbers: + - * % / ^ around 2^53 and 2^63")
    big = "too big for 64 bits"
    told = 0
    names = {"+": "addi", "-": "subi", "*": "muli", "%": "modi"}
    for _ in range(1200):
        a, b, op = whole_number(), whole_number(), rng.choice("+-*%/")
        if op in "%/" and b == 0: b = 7
        if op == "/":
            if a % b == 0:
                r = a // b
                if -TOP <= r < TOP: chk(f"divi({i(a)}, {i(b)})", r)
            else:
                chk(f"bits(divi({i(a)}, {i(b)}))", Near(Fr(a, b), 1.5))
            continue
        r = exact_op(op, a, b)
        for e in (f"{names[op]}({i(a)}, {i(b)})", f"[{i(a)}, 0][0] {op} [{i(b)}, 0][0]"):
            if -TOP <= r < TOP:
                chk(e, r)
            elif told < 40:
                told += 1
                chk(e, Told(big, r))
    for a in (-3, -2, -1, 0, 1, 2, 3, 7, 10, 3037000499, 3037000500):
        for n in (0, 1, 2, 3, 38, 39, 62, 63, 64):
            r = a ** n
            if -TOP <= r < TOP: chk(f"powi({i(a)}, {n})", r)
            elif n in (2, 63): chk(f"powi({i(a)}, {n})", Told(big, r))
        if a:
            chk(f"bits(powi({i(a)}, -3))", Near(Fr(1, a ** 3), 1))
    for e in ("divi(5, 0)", "modi(5, 0)", "divf(5.0, 0.0)", "modf(5.0, 0.0)", "powi(0, -1)", "powf(0.0, -1.0)"):
        chk(e, Told("division by zero"))
    chk(f"divi({i(-TOP)}, -1)", Told(big, TOP))
    chk(f"-[{i(-TOP)}][0]", Told(big, TOP))
    chk(f"abs({i(-TOP)})", Told(big, TOP))
    chk(f"sum([{TOP - 1}, 1])", Told(big, TOP))
    chk(f"mean([{TOP - 1}, {TOP - 3}]) == {f(float(TOP))}", True)

def mixed():
    chk = section("whole numbers against decimals")
    for _ in range(300):
        a = whole_number()
        b = rng.choice([float(a), math.nextafter(float(a), INF), math.nextafter(float(a), -INF),
                        float(a) + 0.5, decimal_number()])
        if math.isnan(b):
            r = [False] * 5 + [True]
        else:
            q = Fr(b) if math.isfinite(b) else b
            r = [a < q, a <= q, a == q, q < a, q >= a, a != q]
        right = "".join("true" if x else "false" for x in r)
        chk(f"cmp({i(a)}, {f(b)})", right)
        chk(f"text({lst([a])}[0] < {lst([b])}[0]) + text({lst([a])} == {lst([b])})",
            "".join("true" if x else "false" for x in (r[0], r[2])))
        if not math.isnan(b):
            chk(f"max({f(b)}, {i(a)}) == {i(a)}", a >= q)
            chk(f"min([{i(a)}, {f(b)}]) == {i(a)}", a <= q)

def rounding():
    chk = section("floor, ceil, round, int")
    def half_even(q):
        n = math.floor(q + Fr(1, 2))
        return n - 1 if q + Fr(1, 2) == n and n % 2 else n
    xs = [0.49999999999999994, 0.5, 1.5, 2.5, -0.5, -2.5, 4503599627370495.5, 4503599627370497.5,
          float(TOP), -float(TOP), math.nextafter(float(TOP), 0), 1e19, -1e19, 1e300, INF, -INF, NAN]
    xs += [rng.uniform(-1e3, 1e3) for _ in range(60)] + [rng.randint(-10**6, 10**6) / 4 for _ in range(60)]
    xs += [rng.uniform(-1, 1) * 2.0 ** rng.randint(0, 62) for _ in range(60)]
    for x in xs:
        for name, fn in (("floor", math.floor), ("floorf", math.floor), ("ceil", math.ceil), ("ceilf", math.ceil),
                         ("round", half_even), ("int", math.trunc)):
            if not math.isfinite(x):
                chk(f"{name}({f(x)})", Told("cannot become a whole number"))
                continue
            r = fn(Fr(x))
            if -TOP <= r < TOP: chk(f"{name}({f(x)})", r)
            else: chk(f"{name}({f(x)})", Told("too big for 64 bits", r))
    digits = [(2.675, 2), (1.005, 2), (0.125, 2), (0.375, 2), (1.5, 400), (1.5, -400), (5e-324, 323), (1e22, -22),
              (5e22, -23), (1.7976931348623157e308, -307), (55.0, -2), (50.0, -2), (45.0, -1), (0.0, 3)]
    digits += [(rng.uniform(-1, 1) * 10.0 ** rng.randint(-8, 12), rng.randint(-9, 12)) for _ in range(300)]
    digits += [(rng.randint(-10**7, 10**7) / 8, rng.randint(-5, 3)) for _ in range(200)]
    for x, n in digits:
        if n:
            chk(f"bits(round({f(x)}, {n}))", bits(math.copysign(nearest(half_even(Fr(x) * Fr(10) ** n) / Fr(10) ** n), x)))
    for a, n, r in ((1, 10**12, 1), (-1, 10**12 + 1, -1), (-1, 10**12, 1), (0, 10**12, 0), (-1, TOP - 1, -1)):
        chk(f"powi({i(a)}, {n})", r), chk(f"{i(a)} ^ {n}", r)
    for line in ("round(5 < 7, 2)", "round(7 < 5, 2)", "round(5 < 7, -1)", "round(5 < 7)"):
        chk(line, Told("needs a number, not a bool"))   # decision 230
    for _ in range(100):
        a, n = whole_number(), rng.randint(-19, 4)
        r = a if n >= 0 else half_even(Fr(a, 10 ** -n)) * 10 ** -n
        chk(f"round({i(a)}, {n})", r if -TOP <= r < TOP else Told("too big for 64 bits", r))

def decimals():
    chk = section("decimals: + * / % ^, NaN, infinities and minus zero")
    for _ in range(700):
        a, b = decimal_number(), decimal_number()
        op = rng.choice(["addf", "mulf", "divf", "modf"])
        if op in ("divf", "modf") and b == 0: b = 3.0
        if math.isnan(a) or math.isnan(b):
            r = NAN
        elif math.isfinite(a) and math.isfinite(b):
            q = {"addf": lambda: Fr(a) + Fr(b), "mulf": lambda: Fr(a) * Fr(b), "divf": lambda: Fr(a) / Fr(b),
                 "modf": lambda: Fr(a) - Fr(b) * math.floor(Fr(a) / Fr(b))}[op]()
            if op == "modf":   # rounded once when the signs differ; a remainder of 0 has the divisor's sign
                r = math.copysign(nearest(q), b)
            else:              # Python's own + * / are the processor's; the fraction says they are right
                r = {"addf": a.__add__, "mulf": a.__mul__, "divf": a.__truediv__}[op](b)
                assert r == nearest(q) or abs(q) < Fr(1, 2**1074)
        elif op == "addf": r = a + b
        elif op == "mulf": r = a * b
        elif op == "divf": r = a / b
        else: continue
        chk(f"bits({op}({f(a)}, {f(b)}))", r)
    for x, y in ((INF, 1), (NAN, 1), (NAN, NAN)):
        chk(f"{f(x)} == {f(y)}", False)
    chk(f"max([1.0, {f(NAN)}, 3])", "nan"), chk(f"min({f(NAN)}, 1)", "nan"), chk(f"min([3, {f(NAN)}])", "nan")
    chk("0.0 == -0.0", True), chk("bits(-0.0)", -TOP), chk("bits(abs(-0.0))", 0)
    chk("powf(-8.0, 0.5)", Told("whole-number powers")), chk("(-8.0) ^ (1/3)", Told("whole-number powers"))
    chk("sqrtf(-1.0)", Told("math domain")), chk("logf(0.0)", Told("math domain"))
    chk("bits(powf(-2.0, 3.0))", -8.0), chk("bits(powf(-10.0, 401.0))", -INF), chk("bits(expf(710.0))", INF)
    chk(f"bits(sinf({f(INF)}))", NAN)
    # not-a-number goes through every operation and is no smaller, equal or larger than anything
    for e in ("sqrtf(#)", "logf(#)", "expf(#)", "sinf(#)", "tanf(#)", "powf(#, 2.0)", "powf(2.0, #)", "addf(#, 1.0)", "divf(1.0, #)",
              "modf(#, 2.0)", "modf(2.0, #)", "sqrt(#)", "log(#)"):
        chk(f"bits({e.replace('#', f(NAN))})", NAN), chk(f"bits({e.replace('#', f(-NAN))})", NAN)
    chk(f"bits(sqrtf({f(INF)}))", INF), chk(f"bits(logf({f(INF)}))", INF), chk("bits(sqrtf(-0.0))", -0.0)
    chk(f"sqrtf({f(-INF)})", Told("math domain")), chk("logf(-0.0)", Told("math domain")), chk("sqrtf(-5e-324)", Told("math domain"))
    some = [NAN, -INF, -1.5, -0.0, 0.0, 5e-324, 2.0, INF]
    for x in some:
        for y in some:
            t = [x < y, x <= y, x == y, x > y, x >= y, x != y, not x < y, x < y or y < x, x < y]
            chk(f"ways({f(x)}, {f(y)})", sum(2 ** k for k, v in enumerate(t) if v))
            chk(f"cmpf({f(x)}, {f(y)})", "".join(str(v).lower() for v in (x < y, x <= y, x == y, y < x, y >= x, x != y)))

def printing():
    chk = section("reading and printing decimals")
    xs = [0.1, 1 / 3, 5e-324, 2.2250738585072014e-308, 2.225073858507201e-308, 1.7976931348623157e308, 1e23,
          9007199254740993.0, 123456789012345.0, 1e15, 1e14, 999999999999999.9, 0.0001, 0.00001, 9.9999999995, -0.0]
    xs += [unbits(rng.getrandbits(63)) for _ in range(250)] + [rng.uniform(-1e4, 1e4) for _ in range(100)]
    for x in xs:
        if not math.isfinite(x): continue
        chk(f'bits(float("{x!r}"))', x)
        long = format(Decimal(x), "f") if 1e-20 < abs(x) < 1e25 else None
        if long and x > 0:
            if "." not in long: long += ".0"
            chk(f"bits({long})", x)          # every digit written in the program
            chk(f"bits({repr(x) if 'e' not in repr(x) else long})", x)
        e = f"{abs(x):.16e}"
        chk(f"bits({e})", abs(x)), chk(f"bits({e.replace('e', 'E')} m / 1 m)", abs(x))
        whole = x == math.floor(x) and abs(x) < 1e15
        chk(f"text({f(x)})", str(int(x)) if whole else f"{x:.10g}")
    chk("1.5e-3 == 0.0015 and 1e6 == 1000000 and 3e8 m/s == 300000 km/s", True), chk("type(1e3)", "f64")
    for e in ("2 π", "2x", "1.5 e", "2 sin(1)"):    # none of these is a number with something left over
        chk(f"0)\nlet x = 3.0\nlet y = {e}\nprint(y", Told("does not belong"))
    chk("1e309", Told("too large")), chk("1e-9999", Told("power of ten"))
    # halfway between two decimals: to the even one; a digit more decides
    chk("bits(9007199254740993.0)", 9007199254740992.0), chk("bits(9007199254740993.00000000000000000001)", 9007199254740994.0)

# ---------------------------------------------------------------- 2. functions and sums
P = 1300      # bits after the point in the series below
def pi_bits(prec):
    def atan_inv(n):
        one = 1 << (prec + 20); t = s = one // n; k, sign = 3, -1
        while t:
            t //= n * n; s += sign * (t // k); k += 2; sign = -sign
        return s
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 20
PI = pi_bits(P + 1100)

def sin_cos(x):
    """sin and cos of the decimal x, exact to about 2^-1200."""
    v = Fr(x)
    n = (v.numerator << (P + 1100)) // v.denominator     # x with P + 1100 bits after the point
    q, r = divmod(n, PI // 2)                             # quarter turns
    r >>= 1100
    r8 = r >> 6
    s, t, k = 0, r8, 1
    while t:
        s += t; t = -(t * r8 >> P) * r8 >> P; k += 2; t = t // ((k - 1) * k) if t >= 0 else -(-t // ((k - 1) * k))
    c = math.isqrt((1 << 2 * P) - s * s)
    for _ in range(6):
        s, c = 2 * s * c >> P, (c * c - s * s) >> P
    s, c = [(s, c), (c, -s), (-s, -c), (-c, s)][q % 4]
    return Fr(s, 1 << P), Fr(c, 1 << P)

def functions():
    chk = section("sqrt, sin, cos, tan, exp, log and ^ over the whole range")
    wide = [rng.choice([1, -1]) * rng.uniform(1, 2) * 2.0 ** rng.randint(-1070, 1022) for _ in range(120)]
    near = [rng.uniform(-10, 10) for _ in range(120)] + [k * math.pi / 2 for k in range(1, 30)]
    for x in wide + near:
        s, c = sin_cos(x)
        chk(f"bits(sinf({f(x)}))", Near(s, 1)), chk(f"bits(cosf({f(x)}))", Near(c, 1))
        chk(f"bits(tanf({f(x)}))", Near(s / c, 2))
        a = abs(x)
        r = nearest(Fr(math.isqrt(int(Fr(a) * 4 ** 1200)), 2 ** 1200))      # one rounding: exact enough
        chk(f"bits(sqrtf({f(a)}))", r)
        chk(f"bits(logf({f(a)}))", Near(Fr(Decimal(a).ln()), 1))
    # the decimal nearest to a multiple of pi/2: the C library's worst case, 8 ulp (docs/findings-n.md)
    chk(f"bits(cosf({f(6381956970095103 * 2.0 ** 797)}))", Near(sin_cos(6381956970095103 * 2.0 ** 797)[1], 8))
    for x in [rng.uniform(-745, 709.7) for _ in range(150)] + [rng.uniform(-1, 1) for _ in range(60)]:
        chk(f"bits(expf({f(x)}))", Near(Fr(Decimal(x).exp()), 1))
        a, b = abs(x) + 0.01, rng.uniform(-60, 60)
        chk(f"bits(powf({f(a)}, {f(b)}))", Near(Fr((Decimal(b) * Decimal(a).ln()).exp()), 1))
    for a in range(1, 25):
        for n in range(0, 20):
            if a ** n < 2 ** 53: chk(f"bits(powf({f(a)}, {f(n)}))", Near(a ** n, 1))

def sums():
    chk = section("sums of many numbers")
    eps = Fr(1, 2 ** 53)
    for k in range(60):
        n = rng.choice([1, 2, 7, 8, 9, 50, 127, 129, 300])
        spread = rng.choice([1, 20, 200])
        xs = [rng.choice([1, -1]) * rng.uniform(1, 2) * 2.0 ** rng.randint(-spread, spread) for _ in range(n)]
        if k % 3 == 0: xs += [-x for x in xs[: n // 2]]
        if k % 7 == 0: xs = xs + [rng.randint(-9, 9)] + [5]
        n, exact, size = len(xs), sum(map(Fr, xs)), sum(abs(Fr(x)) for x in xs)
        chk(f"bits(sum({lst(xs)}))", Near(exact, 1, 2 * n * n * eps * eps * size))
        chk(f"bits(mean({lst(xs)}))", Near(exact / n, 2, 2 * n * eps * eps * size))
        chk(f"bits({lst(xs)} · {lst([1.0] * n)})", Near(exact, 1, n * eps * size))
        fl = lst(list(map(float, xs)))
        chk(f"bits(sum(tensor({fl})))", Near(exact, 1, 20 * eps * size))
        sq = sum(Fr(x) ** 2 for x in xs)
        root = Fr(math.isqrt(int(sq * 4 ** 400)), 2 ** 400)
        chk(f"bits(norm({lst(xs)}))", Near(root, 3)), chk(f"bits(norm(tensor({fl})))", Near(root, 12))
    chk("sum([10.0^16, 1.0, -(10.0^16)])", 1), chk("sum([])", 0), chk("sum([1, 2.5])", 3.5)
    chk("bits(∑(i in 1..1000) 0.1)", Near(1000 * Fr(0.1), 1, 1000 * eps * 1000 * Fr(0.1)))
    for k in (200, -200, 160, -160):
        chk(f"bits(norm([3 * 10.0^{k}, 4 * 10.0^{k}]))", Near(5 * Fr(10) ** k, 6))
        chk(f"bits(norm(tensor([3 * 10.0^{k}, 4 * 10.0^{k}])))", Near(5 * Fr(10) ** k, 6))
    chk("mean([])", Told("the list is empty")), chk("mean(tensor([]))", Told("empty"))

# ---------------------------------------------------------------- 3. units
# From the SI brochure (9th edition) and IEC 80000-13: size in SI base units, and dimensions
SI = {"m": (1, "m"), "km": (1000, "m"), "cm": (Fr(1, 100), "m"), "mm": (Fr(1, 1000), "m"), "nm": (Fr(1, 10**9), "m"),
      "kg": (1, "kg"), "g": (Fr(1, 1000), "kg"), "mg": (Fr(1, 10**6), "kg"),
      "s": (1, "s"), "ms": (Fr(1, 1000), "s"), "min": (60, "s"), "h": (3600, "s"), "day": (86400, "s"),
      "A": (1, "A"), "K": (1, "K"), "mol": (1, "mol"), "cd": (1, "cd"),
      "L": (Fr(1, 1000), "m^3"), "mL": (Fr(1, 10**6), "m^3"),
      "N": (1, "kg·m/s^2"), "J": (1, "N·m"), "kJ": (1000, "N·m"), "Wh": (3600, "N·m"), "kWh": (3600000, "N·m"),
      "W": (1, "J/s"), "kW": (1000, "J/s"), "Pa": (1, "N/m^2"), "kPa": (1000, "N/m^2"),
      "Hz": (1, "s^-1"), "kHz": (1000, "s^-1"), "MHz": (10**6, "s^-1"), "GHz": (10**9, "s^-1"),
      "C": (1, "A·s"), "V": (1, "W/A"),
      "B": (1, "B"), "KB": (1000, "B"), "MB": (10**6, "B"), "GB": (10**9, "B"), "TB": (10**12, "B"),
      "KiB": (2**10, "B"), "MiB": (2**20, "B"), "GiB": (2**30, "B"), "TiB": (2**40, "B")}

def units():
    sys.path.insert(0, str(ROOT / "interpreter"))
    from units import UNITS
    assert set(UNITS) == set(SI), f"units without a published value here: {set(UNITS) ^ set(SI)}"
    chk = section("units against their published values")
    def value(e, exact):
        """A whole answer must be exact; others within the rounding of the steps."""
        chk(f"bits(value({e}))", float(exact) if Fr(exact).denominator == 1 and exact < 10**15 else Near(exact, 3))
    for u, (size, base) in SI.items():
        value(f"1 {u} to {base}", size)
        for w, (size2, base2) in SI.items():
            if base == base2:
                for n in (1, 7, rng.randint(1, 999)):
                    value(f"{n} {u} to {w}", n * Fr(size) / size2)
        for n in list(range(1, 60)) + [rng.randint(60, 10**6) for _ in range(5)]:
            value(f"{n} {u}", n)
        x = rng.uniform(0.001, 1000)
        value(f"{f(x)} * 1 {u}", Fr(x))
        chk(f"1 {u} == {rng.choice(['1', '1.0'])} {u} and 2 {u} > 1 {u} and 1 {u} <= 1 {u}", True)
    metre, second, gram = ("m", "km", "cm", "mm", "nm"), ("s", "ms", "min", "h", "day"), ("kg", "g", "mg")
    sz = lambda u: Fr(SI[u][0])
    for _ in range(150):       # speeds, densities, accelerations, areas
        n = rng.randint(1, 500)
        a, b, c, d = rng.choice(metre), rng.choice(second), rng.choice(metre), rng.choice(second)
        value(f"{n} {a}/{b} to {c}/{d}", n * sz(a) / sz(b) / sz(c) * sz(d))
        value(f"{n} {a}/{b}^2 to {c}·{d}^-2", n * sz(a) / sz(b) ** 2 / sz(c) * sz(d) ** 2)
        p = rng.choice([2, 3])
        value(f"{n} {a}^{p} to {c}^{p}", n * (sz(a) / sz(c)) ** p)
        g, h, v, w = rng.choice(gram), rng.choice(gram), rng.choice(("L", "mL")), rng.choice(("L", "mL"))
        value(f"{n} {g}/{v} to {h}/{w}", n * sz(g) / sz(v) / sz(h) * sz(w))
        value(f"{n} {g}/{v} to {h}/{c}^3", n * sz(g) / sz(v) / sz(h) * sz(c) ** 3)
    for e, r in (("5 m^-1", "5 m^-1"), ("5 m·s^-1 to m/s", "5 m/s"), ("(2 m)^3", "8 m³"), ("sqrt(16 m^4)", "4 m²"),
                 ("sqrt(4 cm² to m²) to cm", "2 cm"), ("(2 m)^-1", "0.5 1/m"), ("(5 m)^0", "1"), ("20 mg / 4 mL to g/L", "5 g/L"),
                 ("90 km / 45 min to km/h", "120 km/h"), ("1 / (4 ms) to Hz", "250 Hz"), ("300 K - 299.5 K", "0.5 K"),
                 ("-40 K", "-40 K"), ("5 m/s to km/h", "18 km/h"), ("70 kg * 9.8 m/s²", "686 N"), ("2 V * 3 A to W", "6 W"),
                 ("1.5 GiB to MiB", "1536 MiB"), ("1 GB / 10 MB", "100"), ("floor(value(29 cm))", "29"),
                 ("0.1 m + 0.2 m == 0.3 m", "true"), ("0.1 m + 0.2 m <= 0.3 m", "true"), ("0.1 m + 0.2 m > 0.3 m", "false"),
                 ("0.3 m < 0.1 m + 0.2 m", "false"), ("0.3 m >= 0.1 m + 0.2 m", "true"), ("1 m < 1.001 m", "true"),
                 ("5 cm³ == 5 mL", "true"), ("max(1 km, 999 m)", "1 km"), ("sum([1 km, 5 m])", "1.005 km"), ("mean([1 km, 5 m])", "0.5025 km")):
        chk(e, r)
    chk("1 m^2.5", Told("whole number")), chk("1 m + 1 s", Told("cannot use '+'")), chk("sqrt([2 m][0])", Told("square root of length"))
    chk("[5 m][0] / 0", Told("division by zero")), chk("[-4 m²][0] ^ 2 to m^4", "16 m^4")

# ---------------------------------------------------------------- 4. tensors
RANGE = {"i8": 2**7, "i32": 2**31, "i64": 2**63}
EPS = {"f64": Fr(1, 2**53), "f32": Fr(1, 2**24), "f16": Fr(1, 2**11)}

def values(t, n, small=False):
    if t in RANGE:
        top = RANGE[t] - 1
        return [rng.randint(-9, 9) if small or rng.random() < 0.3 else rng.randint(-top - 1, top) for _ in range(n)]
    e = {"f64": 40, "f32": 20, "f16": 5}[t]
    return [to_type(rng.choice([1, -1]) * rng.uniform(1, 2) * 2.0 ** rng.randint(-e, e), t) for _ in range(n)]

def nest(xs, shape):
    if len(shape) == 1: return lst(xs)
    k = len(xs) // shape[0] if shape[0] else 0
    return "[" + ", ".join(nest(xs[j * k:(j + 1) * k], shape[1:]) for j in range(shape[0])) + "]"

def tensor(xs, shape, t):
    return f'tensor({nest(xs, shape)}, "{t}")'

def places(shape, out):
    """Where each value of the broadcast result comes from."""
    pad = [1] * (len(out) - len(shape)) + list(shape)
    where = [0]
    for size, o in zip(pad, out):
        where = [w * size + (j if size > 1 else 0) for w in where for j in range(o)]
    return where

ALL = ("fn all(t) -> text {\n    let v = reshape(t, [t.size])\n    var s = \"\"\n"
                  "    if t.size > 0 {\n        for i in 0..t.size - 1 { s = s + \" \" + text(bits(v[i])) }\n    }\n    return s\n}\n"
                  "fn ints(t) -> text {\n    let v = reshape(t, [t.size])\n    var s = \"\"\n"
                  "    if t.size > 0 {\n        for i in 0..t.size - 1 { s = s + \" \" + text(v[i]) }\n    }\n    return s\n}\n")

def tensors():
    chk = section("tensors: every type, shape and broadcast; bounds of products", ALL)
    words = lambda xs: " ".join(str(x) for x in xs)
    shapes = [([1], [1]), ([5], [5]), ([5], [1]), ([1, 4], [4]), ([3, 4], [4]), ([3, 1], [1, 4]), ([3, 1], [4]), ([2, 3], [2, 3]),
              ([2, 1, 3], [4, 1]), ([1, 1], [2, 2]), ([9], [9]), ([17], [1])]
    told = 0
    for t in ("f64", "f32", "f16", "i64", "i32", "i8"):
        for sa, sb in shapes:
            out = [max(x, y) for x, y in zip([1] * (len(sb) - len(sa)) + sa, [1] * (len(sa) - len(sb)) + sb)]
            xs, ys = values(t, math.prod(sa)), values(t, math.prod(sb))
            for op in "+-*/":
                if op == "/": ys = [y or 3 for y in ys]
                e = f"{tensor(xs, sa, t)} {op} {tensor(ys, sb, t)}"
                pairs = [(xs[p], ys[q]) for p, q in zip(places(sa, out), places(sb, out))]
                if op == "/":
                    w = "f64" if t in RANGE else t      # x and y first become f64
                    chk(f"all({e})", [to_type(float(x) / float(y), w) for x, y in pairs])
                    continue
                if t in RANGE:
                    r = [exact_op(op, x, y) for x, y in pairs]
                    if all(-RANGE[t] <= v < RANGE[t] for v in r): chk(f"ints({e})", " " + words(r))
                    elif told < 40: told += 1; chk(f"ints({e})", Told(f"does not fit in {t}"))
                else:
                    r = [to_type(x + y if op == "+" else x - y if op == "-" else x * y, t) for x, y in pairs]
                    chk(f"all({e})", r)
        # sums and products
        for n in (1, 7, 40, 200):
            small = t in RANGE
            xs, ys = values(t, n, small), values(t, n, small)
            tx, ty = tensor(xs, [n], t), tensor(ys, [n], t)
            total, size = sum(map(Fr, xs)), sum(abs(Fr(x)) for x in xs)
            dot, dsize = sum(Fr(x) * Fr(y) for x, y in zip(xs, ys)), sum(abs(Fr(x) * Fr(y)) for x, y in zip(xs, ys))
            if small:
                chk(f"sum({tx})", int(total))
                chk(f"{tx} · {ty}", int(dot) if -RANGE[t] <= dot < RANGE[t] else Told(f"does not fit in {t}"))
            else:
                chk(f"bits(sum({tx}))", Near(total, 1, 20 * EPS["f64"] * size))
                adds = EPS["f32" if t == "f16" else t]      # f16 adds in f32, rounded once at the end
                bound = Fr(101, 100) * (n + 1) * adds * dsize
                chk(f"bits({tx} · {ty})", Near(dot, 1, bound + Fr(101, 100) * EPS[t] * (abs(dot) + bound)))
            chk(f"bits(mean({tx}))", Near(total / n, 2, 20 * EPS["f64"] * size))
            if n > 1: chk(f"max({tx}) == {lst([max(xs)])}[0] and min({tx}) == {lst([min(xs)])}[0]", True)
            chk(f"argmax({tx})", xs.index(max(xs)))
        for n, k, m in ((1, 1, 1), (3, 4, 2), (1, 5, 3), (4, 1, 4), (6, 7, 5), (9, 16, 9)):
            xs, ys = values(t, n * k, True), values(t, k * m, True)
            e = f"{tensor(xs, [n, k], t)} · {tensor(ys, [k, m], t)}"
            r = [[(Fr(xs[a * k + p]), Fr(ys[p * m + b])) for p in range(k)] for a in range(n) for b in range(m)]
            if t in RANGE:
                r = [int(sum(x * y for x, y in c)) for c in r]
                chk(f"ints({e})", " " + words(r) if all(-RANGE[t] <= v < RANGE[t] for v in r) else Told("does not fit"))
            else:
                adds, near = EPS["f32" if t == "f16" else t], []
                for c in r:
                    exact, size = sum(x * y for x, y in c), sum(abs(x * y) for x, y in c)
                    bound = Fr(101, 100) * (k + 1) * adds * size
                    near.append(Near(exact, 1, bound + Fr(101, 100) * EPS[t] * (abs(exact) + bound)))
                chk(f"all({e})", near)
        # functions: f64 for whole numbers, one rounding to the type for the others
        xs = [abs(x) or 1 for x in values(t, 8, t in RANGE)]
        w = "f64" if t in RANGE else t
        chk(f"all(sqrt({tensor(xs, [8], t)}))", [to_type(math.sqrt(x), w) for x in xs])
        chk(f"all(log({tensor(xs, [8], t)}))", [Near(Fr(Decimal(x).ln()), 1, Fr(101, 100) * EPS[w] * abs(Fr(Decimal(x).ln()))) for x in xs])
        xs = [to_type(rng.uniform(-9, 9), w) if t == w else rng.randint(-9, 9) for _ in range(8)]
        ex = [Fr(Decimal(x).exp()) for x in xs]
        chk(f"all(exp({tensor(xs, [8], t)}))", [Near(q, 1, Fr(101, 100) * EPS[w] * q + (Fr(1, 2**25) if w == "f16" else 0)) for q in ex])
        chk(f"all(softmax({tensor(xs, [8], t)}))", [Near(q / sum(ex), 2, 60 * EPS[w] * q / sum(ex) + (Fr(1, 2**23) if w == "f16" else 0)) for q in ex])
        # slices, and types into types
        xs = values(t, 12)
        T = tensor(xs, [3, 4], t)
        show = "ints" if t in RANGE else "all"
        enc = (lambda v: " " + words(v)) if t in RANGE else list
        chk(f"{show}({T}[1])", enc(xs[4:8])), chk(f"{show}({T}[-1])", enc(xs[8:])), chk(f"{show}({T}.T)", enc([xs[r * 4 + c] for c in range(4) for r in range(3)]))
        chk(f"{show}(take({T}, [2, 0], 0))", enc(xs[8:] + xs[:4])), chk(f"{show}(take({T}, [-1], 1))", enc(xs[3::4]))
        chk(f"{show}(reshape({T}, [2, 6])[1])", enc(xs[6:])), chk(f"{show}(permute({T}, [1, 0]))", enc([xs[r * 4 + c] for c in range(4) for r in range(3)]))
        # empty
        for e, r in (("sum", 0), ("norm", 0)): chk(f'{e}(zeros(0, "{t}"))', r)
        for e in ("max", "min", "mean", "argmax"): chk(f'{e}(zeros(0, "{t}"))', Told("empty"))
        chk(f'(zeros(2, 0, "{t}") · zeros(0, 3, "{t}")).shape', "[2, 3]"), chk(f'(zeros(0, 3, "{t}") · zeros(3, 2, "{t}")).shape', "[0, 2]")
        chk(f'(zeros(0, "{t}") + zeros(1, "{t}")).shape', "[0]")
    # numbers that do not fit are mistakes, wherever they go in
    for e in ('tensor([300.7], "i8")', 'tensor([10.0^19], "i64")', 'tensor([9223372036854775808.0], "i64")', 'tensor([∞], "i32")',
              f'tensor([{f(NAN)}], "i64")', 'tensor(tensor([300.7]), "i8")', 'tensor(tensor([300], "i32"), "i8")',
              'tensor(tensor([10.0^10]), "i32")', 'abs(tensor([-128], "i8"))', '-tensor([-128], "i8")', 'tensor([100], "i8") * 2',
              'sum(tensor([9223372036854775807, 1], "i64"))', 'tensor([2], "i64") ^ 63', '2 ^ tensor([100], "i64")', 'tensor([7], "i8") ^ 3',
              'tensor([5], "i8") + 1000', 'tensor([100, 100], "i8") · tensor([100, 100], "i8")',
              'put8(300)', 'put8(-129.0)', 'declared(tensor([300, 1.5]))'):
        chk(e, Told("does not fit in i"))
    for e in ("0 / tensor([0.0])", "tensor([1.0]) / 0", "tensor([1.0]) % 0", 'tensor([1], "i8") % 0', "tensor([0.0]) ^ -1"):
        chk(e, Told("division by zero"))
    chk("tensor([-8.0]) ^ (1/3)", Told("whole-number powers")), chk("sqrt(tensor([-1.0]))", Told("negative"))
    chk('ints(tensor([2, -2, 1, -1, 0, 3], "i64") ^ tensor([62, 63, 1000000001, 1000000001, 5, 39], "i64"))', " " + words([2**62, -2**63, 1, -1, 0, 3**39]))
    chk('tensor([-128, 127, 1.9, -1.9], "i8")', "[-128, 127, 1, -1]")
    for x, r in ((65519.0, 65504), (65520.0, "inf"), (2049, 2048), (2051, 2052)): chk(f'tensor([{x}], "f16")[0]', r)
    # whole numbers past 2^53 are not made decimals first
    b = 2**53
    chk(f'argmax(tensor([{b}, {b + 1}, {b + 1}], "i64"))', 1), chk(f'argmax(tensor([{-b - 1}, {-b}], "i64"))', 1)
    chk(f'bits(mean(tensor([{2**62}, 1, {-2**62}], "i64")))', 1 / 3), chk('mean(tensor([100, 101], "i8"))', 100.5)
    chk(f"argmax([1.0, {f(NAN)}, 3.0])", 1), chk(f"argmax(tensor([1.0, {f(NAN)}, 3.0]))", 1), chk("argmax([2, 7, 7])", 1)
    chk('sum(ones(100000, "f16"))', 100000), chk('ones(5000, "f16") · ones(5000, "f16")', 5000), chk('mean(ones(300, 300, "f16"))', 1)
    for e in ("[[0.0], [[1]]]", "[[[1]], [2]]", "[[1, 2], [3]]", "[1, [2]]"): chk(f"tensor({e})", Told("rows of a tensor"))
    # 8 and 4 bits: each value within half a step of its scale (and f32's rounding)
    for b, top in ((8, 127), (4, 7)):
        for shape in ([1], [5], [2, 3], [1, 7], [3, 1], [4, 33]):
            xs = values("f32", math.prod(shape))
            for row in ([False, True] if len(shape) > 1 else [False]):
                w = shape[-1] if row else len(xs)
                near = []
                for a in range(0, len(xs), w):
                    step = Fr(max(map(abs, xs[a:a + w]))) / top
                    near += [Near(x, 0, step * (Fr(1, 2) + Fr(top, 2**22))) for x in xs[a:a + w]]
                chk(f"all(dequantize(quantize({tensor(xs, shape, 'f32')}, {b}{', per_row: true' if row else ''})))", near)
        chk(f"all(dequantize(quantize(zeros(3), {b})))", [0.0] * 3)
        chk(f"quantize(tensor([]), {b}).shape", "[0]")

# ---------------------------------------------------------------- running
def images():
    chk = section("convolution, pooling, the Hadamard transform, products of 8 and 4-bit matrices", ALL)
    for t in ("f32", "f64"):
        eps = EPS[t]
        for k in range(24):
            groups, cg, mg = rng.choice([(1, 1, 1), (1, 2, 3), (2, 1, 2), (3, 2, 1)])
            C, M, kh, kw = groups * cg, groups * mg, rng.randint(1, 3), rng.randint(1, 3)
            H, W = rng.randint(5, 8), rng.randint(5, 8)
            (sh, sw), (dh, dw), pads = [rng.randint(1, 2) for _ in "ab"], [rng.randint(1, 2) for _ in "ab"], [rng.randint(0, 2) for _ in "abcd"]
            xs, ws = values(t, C * H * W), values(t, M * cg * kh * kw)
            ho, wo = (H + pads[0] + pads[2] - (kh - 1) * dh - 1) // sh + 1, (W + pads[1] + pads[3] - (kw - 1) * dw - 1) // sw + 1
            near = []
            for m, y, x in ((m, y, x) for m in range(M) for y in range(ho) for x in range(wo)):
                exact = size = Fr(0)
                for c, a, b in ((c, a, b) for c in range(cg) for a in range(kh) for b in range(kw)):
                    Y, X = y * sh + a * dh - pads[0], x * sw + b * dw - pads[1]
                    if 0 <= Y < H and 0 <= X < W:
                        q = Fr(xs[((m // mg * cg + c) * H + Y) * W + X]) * Fr(ws[((m * cg + c) * kh + a) * kw + b])
                        exact, size = exact + q, size + abs(q)
                near.append(Near(exact, 1, Fr(101, 100) * (cg * kh * kw + 1) * eps * size))
            chk(f"all(conv({tensor(xs, [C, H, W], t)}, {tensor(ws, [M, cg, kh, kw], t)}, [{sh}, {sw}], {pads}, [{dh}, {dw}], {groups}))", near)
            kind, pads = ("max", "avg", "avg_pad")[k % 3], [rng.randint(0, n - 1) for n in (kh, kw, kh, kw)]
            ho, wo = (H + pads[0] + pads[2] - kh) // sh + 1, (W + pads[1] + pads[3] - kw) // sw + 1
            near = []
            for c, y, x in ((c, y, x) for c in range(C) for y in range(ho) for x in range(wo)):
                got = [Fr(xs[(c * H + Y) * W + X]) for Y in range(y * sh - pads[0], y * sh - pads[0] + kh) for X in range(x * sw - pads[1], x * sw - pads[1] + kw)
                       if 0 <= Y < H and 0 <= X < W]
                n = len(got) if kind == "avg" else kh * kw
                near.append(Near(max(got) if kind == "max" else sum(got) / n, 0 if kind == "max" else 1, 0 if kind == "max" else Fr(101, 100) * (n + 1) * eps * sum(map(abs, got)) / n))
            chk(f'all(pool({tensor(xs, [C, H, W], t)}, "{kind}", [{kh}, {kw}], [{sh}, {sw}], {pads}))', near)
    for n in (1, 2, 4, 16, 64):
        xs = [to_type(rng.gauss(0, 1), "f32") for _ in range(2 * n)]
        root = Fr(math.isqrt(4 ** 200 // n), 2 ** 200)
        q = [[(-1) ** bin(a & b).count("1") * Fr(xs[r * n + b]) * root for b in range(n)] for r in range(2) for a in range(n)]
        chk(f"all(hadamard({tensor(xs, [2, n], 'f32')}, {n}))", [Near(sum(c), 0, (n.bit_length() + 3) * EPS["f32"] * sum(map(abs, c))) for c in q])
    # a quantized matrix times a tensor: as the matrix of its rounded values, within f32's error
    for k in range(24):
        n, m, p = (rng.choice([1, 2, 3, 7, 8, 9, 16, 31, 33, 65]) for _ in "nmp")
        b, row, t = (8, 4)[k % 2], k % 4 > 1, ("f32", "f16")[k // 4 % 2]
        ws, xs = [to_type(rng.gauss(0, 1), "f32") for _ in range(n * m)], [to_type(rng.gauss(0, 1), t) for _ in range(m * p)]
        top, near, D = (127, 7)[k % 2], [], []
        for a in range(n):
            scale = Fr(max(map(abs, ws[a * m:(a + 1) * m] if row else ws))) / top
            D += [round(Fr(w) / scale) * scale for w in ws[a * m:(a + 1) * m]]
        for a, c in ((a, c) for a in range(n) for c in range(p)):
            q = [D[a * m + j] * Fr(xs[j * p + c]) for j in range(m)]
            near.append(Near(sum(q), 0, (m + 4) * 2 * EPS[t] * sum(map(abs, q))))
        chk(f"all(quantize({tensor(ws, [n, m], 'f32')}, {b}{', per_row: true' if row else ''}) · {tensor(xs, [m, p], t)})", near)

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return p.stdout, p.stderr, p.returncode

def ways(src, name):
    path = os.path.join(WORK, name + ".nn")
    open(path, "w").write(src)
    yield "interpreter", run([sys.executable, str(ROOT / "interpreter/nunn.py"), path])
    if not TARGET:
        yield "nunnc run", run([NUNNC, "run", path])
    out, err, rc = run([NUNNC, "build", path, "-o", path[:-3]] + BUILD)
    yield f"native {TARGET or ''}".strip(), (out, err, rc) if rc else run(EXEC + [path[:-3]])

LAST = """fn put8(x) {
    var t = tensor([1, 2], "i8")
    t[0] = x
    return t
}
fn declared(t) {
    let v: Vector<i8, 2> = t
    return v
}
"""

def right(got, want, way):
    """None when right, else what is wrong."""
    if isinstance(want, list):
        parts = got.split()
        if len(parts) != len(want): return "a different number of values"
        return next((r for r in (right(g, w, way) for g, w in zip(parts, want)) if r), None)
    if isinstance(want, Near):
        x = unbits(int(got))
        e = want.error(x) if not math.isnan(x) else INF
        WORST[way] = max(WORST.get(way, 0), e / want.ulps if want.ulps else 0)
        return None if e <= want.ulps else f"{x!r}, {e:.3g} ulp away"
    if isinstance(want, float) and re.fullmatch(r"-?\d+", got) and got != str(want):
        return None if same(unbits(int(got)), want) or float(got) == want and abs(want) < 1e6 and want else f"{unbits(int(got))!r}"
    if isinstance(want, bool): want = "true" if want else "false"
    if isinstance(want, float): want = f"{want:.10g}"
    return None if got == str(want) else got

WORST = {}
def main():
    for make in (whole_numbers, mixed, rounding, decimals, printing, functions, sums, units, tensors, images):
        if arg("--only", make.__name__) == make.__name__: make()
    total, wrong, last_digit = 0, 0, []
    def report(way, line, want, what):
        nonlocal wrong
        wrong += 1
        if wrong <= 40: print(f"WRONG  {way}: {line[:300]}\n       gives {str(what)[:300]}\n       right: {str(want)[:300]}")
    for title, checks, before in SECTIONS:
        head = HELPERS + LAST + before
        value = [(l, w) for l, w in checks if not isinstance(w, Told)]
        told = [(l, w) for l, w in checks if isinstance(w, Told)]
        found = 0
        # at most 400 lines and 200 kB a program: the C library of ARMv7 cannot start one with
        # 16 MB of machine code (docs/findings-n.md, 32)
        parts, size = [[]], 0
        for l, w in value:
            if len(parts[-1]) == 400 or size + len(l) > 200_000: parts.append([]); size = 0
            parts[-1].append((l, w)); size += len(l)
        for some in parts:
            outs = {}
            for way, (out, err, rc) in ways(head + "\n".join(f"print({l})" for l, _ in some) + "\n", "p"):
                lines = out.splitlines()
                outs[way] = lines
                if rc or len(lines) != len(some):
                    at = min(len(lines), len(some) - 1)
                    report(way, some[at][0], some[at][1], "stopped: " + err.strip()[:400])
                for (l, w), got in zip(some, lines):
                    total += 1
                    try: bad = right(got, w, way)
                    except ValueError: bad = got
                    if bad: report(way, l, w, bad)
            both = list(outs.values())
            last_digit += [l for (l, _), *g in zip(some, both[0], both[-1]) if g[0] != g[1] and not (l.startswith("bits") and all(math.isnan(unbits(int(x))) for x in g))]
        def one(k):
            l, w = told[k]
            return [(way, o) for way, o in ways(head + f"print({l})\n", f"t{k}")]
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            for (l, w), outs in zip(told, pool.map(one, range(len(told)))):
                for way, (out, err, rc) in outs:
                    total += 1
                    if way == "interpreter" and w.exact is not None and not rc and out.strip() == str(w.exact): continue
                    if not rc or w.text not in err or "Traceback" in err: report(way, l, w, (out + err).strip()[:300])
        print(f"{title}: {len(checks)} checks", flush=True)
    worst = ", ".join(f"{w} {e:.2f}" for w, e in WORST.items())
    print(f"the interpreter and the native program differ in {len(last_digit)} answers (last digits of sin, exp...)"
          + (f", e.g. {last_digit[0][:90]}" if last_digit else ""))
    print(f"{total} answers checked, {wrong} wrong (largest error, as a part of what is allowed: {worst})")
    sys.exit(1 if wrong else 0)

if __name__ == "__main__":
    main()
