#!/usr/bin/env python3
"""OpenQASM 3 programs with classical code (quantum/qasm3.nn, decision 181) against Python
and numpy.

Three kinds of random programs, each made here as text together with a Python function that
does what the text says (the specification's rules, written apart from qasm3.nn):

- expressions of int[n], uint[n], bit[n], float and bool values with every operator, in
  registers read after one shot: the same bits, wrapped at the same width;
- programs whose classical code can be worked out beforehand (constants, variables set in
  loops over ranges and sets, while, if / else, break and continue, gate definitions with
  loops, indices such as q[(i + 1) % n]): from_qasm() must give a plain circuit whose
  amplitudes are numpy's to 1e-9 and which reads back the same from to_qasm() and
  to_qasm3();
- programs that depend on what is measured (while (c[0] == 0), else, counters, sums of
  bits, bits set by the program): each count of 1000 shots within five standard deviations
  of the exact chance, found by following every result of every measurement, without noise
  and with readout errors.

Interpreter, `nunnc run` and (with --native) a native build must print the same.

    python3 tests/compare_qasm3.py [seed] [count] [--native]
"""
import json, math, pathlib, random, struct, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_quantum as cq

ROOT, NUNNC = cq.ROOT, cq.NUNNC


def keep(v, kind, w):
    """v as a variable of that type keeps it."""
    v &= (1 << w) - 1
    return v - (1 << w) if kind == "int" and v >> (w - 1) else v


def c_div(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


# An expression is (text, function of the variables). ints() makes one whose value has the
# type (kind, w): every step wraps there. names: the variables of that type.

def ints(rng, kind, w, names, depth):
    r = rng.random()
    if depth == 0 or r < 0.25:
        if names and rng.random() < 0.8:
            n = rng.choice(names)
            return n, lambda e: e[n]
        v = rng.randrange(0, 1 << (w - 1))
        t = rng.choice([str(v), hex(v), bin(v), f"0o{v:o}"])
        return f"{kind}[{w}]({t})", lambda e: v
    a, fa = ints(rng, kind, w, names, depth - 1)
    if r < 0.33:
        op = rng.choice("-~")
        return f"{op}({a})", lambda e: keep(-fa(e) if op == "-" else ~fa(e), kind, w)
    if r < 0.42:
        n = rng.randint(0, w + 1)
        op = rng.choice(["<<", ">>"])
        return f"({a} {op} {n})", lambda e: keep(fa(e) << n if op == "<<" else fa(e) >> n, kind, w)
    if r < 0.48:
        n = rng.randint(0, 5)
        return f"({a}) ** {n}", lambda e: keep(fa(e) ** n, kind, w)
    if r < 0.58:
        c, fc = truth(rng, kind, w, names, depth - 1)
        return f"({a} + {kind}[{w}]({c}))", lambda e: keep(fa(e) + int(fc(e)), kind, w)
    if r < 0.7:
        d = rng.randint(1, 7)       # a divisor that is never 0; a written number takes a's type
        op = rng.choice("/%")
        return f"({a} {op} {d})", lambda e: keep(c_div(fa(e), d) if op == "/" else fa(e) - d * c_div(fa(e), d), kind, w)
    b, fb = ints(rng, kind, w, names, depth - 1)
    op = rng.choice("+-*&|^")
    do = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y, "&": lambda x, y: x & y,
          "|": lambda x, y: x | y, "^": lambda x, y: x ^ y}[op]
    # operators of one level run left to right, and each level binds as the table says: some
    # are written without parentheses, for Python (which orders these six alike) to agree
    if op in "+-" and rng.random() < 0.5:
        c, fc = ints(rng, kind, w, names, 0)
        return f"({a} {op} {b} * {c})", lambda e: keep(do(fa(e), fb(e) * fc(e)), kind, w)
    return f"({a} {op} {b})", lambda e: keep(do(fa(e), fb(e)), kind, w)


def truth(rng, kind, w, names, depth):
    r = rng.random()
    a, fa = ints(rng, kind, w, names, max(depth - 1, 0))
    if r < 0.15:
        return f"!({a} == 0)", lambda e: fa(e) != 0
    if depth > 0 and r < 0.35:
        (x, fx), (y, fy) = truth(rng, kind, w, names, depth - 1), truth(rng, kind, w, names, depth - 1)
        if rng.random() < 0.5:
            return f"({x} && {y})", lambda e: fx(e) and fy(e)
        return f"({x} || {y})", lambda e: fx(e) or fy(e)
    if r < 0.5:
        k = rng.randint(2, 9)       # decimals: a float cast makes / real
        return f"(float({a}) / {k} < {k / 4})", lambda e: fa(e) / k < k / 4
    b, fb = ints(rng, kind, w, names, max(depth - 1, 0))
    op = rng.choice(["==", "!=", "<", "<=", ">", ">="])
    return f"({a} {op} {b})", lambda e: eval(f"x {op} y", {"x": fa(e), "y": fb(e)})


def expression_program(rng):
    """A program of one shot that leaves an expression's value in a register."""
    kind, w = rng.choice(["int", "uint"]), rng.choice([3, 5, 8, 16, 32, 60])
    names = {f"v{i}": keep(rng.getrandbits(w), kind, w) for i in range(3)}
    text, f = ints(rng, kind, w, list(names), rng.randint(1, 4))
    lines = ["OPENQASM 3.0;", "qubit q;", f"bit[{w}] c;"]
    lines += [f"{rng.choice(['', 'const '])}{kind}[{w}] {n} = {v};" for n, v in names.items()]
    lines.append(f"c = bit[{w}]({text});")
    return "\n".join(lines), format(f(names) & ((1 << w) - 1), f"0{w}b")


# ------------------------------------------------------------ whole programs

class Stop(Exception):
    pass


class Machine:
    """What a program does to its qubits: gates in a list (known programs), or a state and
    the results of measurements given beforehand (path), a new one being branched on."""

    def __init__(self, n, path=None):
        self.n, self.ops, self.path, self.chance, self.used = n, [], path, 1.0, 0
        self.state = np.zeros(2 ** n, dtype=complex)
        self.state[0] = 1

    def gate(self, name, qs, a):
        self.ops.append((name, qs, a))
        self.state = cq.apply_gate(self.state, self.n, name, qs, a)

    def measure(self, q, misread=0.0):
        """The recorded bit; with misread the wrong one is recorded with that chance."""
        ones = np.array([(i >> q) & 1 for i in range(2 ** self.n)])
        p1 = float(np.sum(np.abs(self.state[ones == 1]) ** 2))
        r = self.pick([1 - p1, p1])
        self.state = np.where(ones == r, self.state, 0) / math.sqrt([1 - p1, p1][r])
        return r ^ self.pick([1 - misread, misread]) if misread else r

    def pick(self, chances):
        if self.used == len(self.path):
            self.path.append(next(i for i, p in enumerate(chances) if p > 1e-12))
        r = self.path[self.used]
        self.used += 1
        self.chance *= chances[r]
        self.last = getattr(self, "last", [])
        self.last.append([p > 1e-12 for p in chances])
        return r


ONE_G = ["x", "h", "s", "t", "sx", "rx", "ry", "rz", "p"]
TWO_G = ["cx", "cz", "crx", "swap"]


def block(rng, n, names, depth, live):
    """Statements: (lines, function(variables, machine) -> "" / "break" / "continue").
    names: the uint[8] variables in reach; live: (measured programs) the bits' count."""
    lines, does = [], []
    names = list(names)
    for _ in range(rng.randint(1, 4)):
        t, f = statement(rng, n, names, depth, live)
        lines += t
        does.append(f)

    def run(e, m):
        for f in does:
            how = f(e, m)
            if how:
                return how
        return ""
    return lines, run


def index(rng, n, names):
    """An index that is always inside 0 .. n - 1."""
    if names and rng.random() < 0.7:
        a, fa = ints(rng, "uint", 8, names, 1)
        return f"({a}) % {n}", lambda e: fa(e) % n
    k = rng.randrange(n)
    return (str(k), lambda e: k) if rng.random() < 0.7 else (str(k - n), lambda e: k)    # q[-1] is the last


def angle(rng, names):
    if names and rng.random() < 0.6:
        v = rng.choice(names)
        k = rng.randint(3, 9)
        return rng.choice([(f"pi * {v} / {k}", lambda e: math.pi * e[v] / k),
                           (f"sin({v}) + 2 ** -{k}", lambda e: math.sin(e[v]) + 2.0 ** -k),
                           (f"{v} / {k} * 0.5", lambda e: (e[v] // k) * 0.5),            # whole division first
                           (f"-{v} * tau / 2 ** {k}", lambda e: ((-e[v]) & 255) * (2 * math.pi) / 2 ** k)])      # -v wraps: uint[8]
    return rng.choice([("pi / 3", lambda e: math.pi / 3), ("1 / 2", lambda e: 0.0), ("3 / 2.0", lambda e: 1.5),
                       ("2 ** 0.5", lambda e: math.sqrt(2)), ("euler - 1", lambda e: math.e - 1)])


def statement(rng, n, names, depth, live):
    pad = lambda ls: ["  " + x for x in ls]
    r = rng.random()
    if r < 0.4 or depth == 0:
        two = n > 1 and rng.random() < 0.4
        g = rng.choice(TWO_G if two else ONE_G)
        i, fi = index(rng, n, names)
        params = [angle(rng, names)] if g in ("rx", "ry", "rz", "p", "crx") else []
        head = g + (f"({params[0][0]})" if params else "")
        if two:
            # the second qubit is the next one round, so the two always differ
            text = f"{head} q[{i}], q[(({i}) + {n} + 1) % {n}];"
            return [text], lambda e, m: m.gate(g, [fi(e), (fi(e) + 1) % n], [f(e) for _, f in params])
        return [f"{head} q[{i}];"], lambda e, m: m.gate(g, [fi(e)], [f(e) for _, f in params])
    if live and r < 0.55:
        b = rng.randrange(live)
        i, fi = index(rng, n, names)

        def measure(e, m):
            e["c"][b] = m.measure(fi(e), m.misread)
        return [rng.choice([f"c[{b}] = measure q[{i}];", f"measure q[{i}] -> c[{b}];"])], measure
    if live and r < 0.6:
        i, fi = index(rng, n, names)

        def reset(e, m):
            if m.measure(fi(e)):
                m.gate("x", [fi(e)], [])
        return [f"reset q[{i}];"], reset
    if live and r < 0.66:
        b = rng.randrange(live)
        c, fc = condition(rng, names, live)
        return [f"c[{b}] = bit({c});"], lambda e, m: e["c"].__setitem__(b, int(fc(e)))
    if r < 0.76 and names:
        v = rng.choice([x for x in names if x[0] == "v"] or [None])
        if v:
            a, fa = ints(rng, "uint", 8, names, 1)
            op = rng.choice(["", "+", "-", "*", "^", "|", "&"])
            do = lambda x, y: y if op == "" else eval(f"x {op} y", {"x": x, "y": y})
            if live and rng.random() < 0.4:
                # a sum of measured bits
                return [f"{v} += c;"], lambda e, m: e.__setitem__(v, (e[v] + bits_of(e)) & 255)
            return [f"{v} {op}= {a};"], lambda e, m: e.__setitem__(v, do(e[v], fa(e)) & 255)
    if r < 0.88:
        c, fc = condition(rng, names, live)
        yes, fy = block(rng, n, names, depth - 1, live)
        if rng.random() < 0.6:
            no, fn = block(rng, n, names, depth - 1, live)
            return [f"if ({c}) {{"] + pad(yes) + ["} else {"] + pad(no) + ["}"], lambda e, m: fy(e, m) if fc(e) else fn(e, m)
        return [f"if ({c}) {{"] + pad(yes) + ["}"], lambda e, m: fy(e, m) if fc(e) else ""
    # a loop, over a range or a set; sometimes ended early
    i = f"i{depth}"
    k = rng.random()
    if k < 0.6:
        a, b, st = rng.randint(0, 3), rng.randint(0, 5), rng.choice([1, 1, 2, -1])
        over = list(range(a, b + (1 if st > 0 else -1), st))
        what = f"[{a}:{b}]" if st == 1 else f"[{a}:{st}:{b}]"
    else:
        over = [rng.randint(0, 9) for _ in range(rng.randint(1, 3))]
        what = "{" + ", ".join(map(str, over)) + "}"
    body, fb = block(rng, n, names + [i], depth - 1, live)
    early, fe = [], None
    if rng.random() < 0.5:
        c, fc = condition(rng, names + [i], live)
        how = rng.choice(["break", "continue"])
        early, fe = [f"if ({c}) {how};"], lambda e: how if fc(e) else ""

    def loop(e, m):
        outer = e.get(i)
        for v in over:
            e[i] = v
            how = (fe(e) if fe else "") or fb(e, m)
            if how == "break":
                break
        e.pop(i, None)
        if outer is not None:
            e[i] = outer
        return ""
    return [f"for uint[8] {i} in {what} {{"] + pad(early + body) + ["}"], loop


def bits_of(e):
    return sum(b << i for i, b in enumerate(e["c"]))


def condition(rng, names, live):
    if live and (not names or rng.random() < 0.7):
        k, b = rng.randrange(1 << live), rng.randrange(live)
        s = format(k, f"0{live}b")
        return rng.choice([(f"c == {k}", lambda e: bits_of(e) == k), (f'c != "{s}"', lambda e: bits_of(e) != k),
                           (f"c[{b}]", lambda e: e["c"][b] == 1), (f"!c[{b}]", lambda e: e["c"][b] == 0),
                           (f"c[{b}] == 0", lambda e: e["c"][b] == 0), (f"uint[4](c) > {k // 2}", lambda e: bits_of(e) > k // 2),
                           (f"(c ^ {k}) >= {k}", lambda e: (bits_of(e) ^ k) >= k)])
    return truth(rng, "uint", 8, names, 1)


def program(rng, live):
    n = rng.randint(1, 3)
    names = {f"v{i}": rng.randrange(20) for i in range(rng.randint(1, 2))}
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"const int n = {n};", "qubit[n] q;", f"bit[{live or n}] c;"]
    # a gate with a loop and a parameter of its own
    k = rng.randint(1, 3)
    lines.append(f"gate twist(a) x {{ for int j in [1:{k}] {{ rx(a / j) x; t x; }} h x; }}")
    lines += [f"uint[8] {v} = {x};" for v, x in names.items()]
    lines.append("h q;")
    body, f = block(rng, n, list(names), 3, live)
    lines += body
    q = rng.randrange(n)
    lines.append(f"twist(pi / 5) q[{q}];")
    rounds = 0
    if live:
        # repeat until a measured qubit reads 1, at most a few times, counting the rounds
        rounds = rng.randint(1, 3)
        lines += ["uint[8] tries = 0;", f"while (c[0] == 0 && tries < {rounds}) {{", f"  h q[{q}];",
                  f"  c[0] = measure q[{q}];", "  tries += 1;", "}", f"if (tries == {rounds}) x q[{q}]; else {{ z q[{q}]; }}"]
        lines += [f"c[{b}] = measure q[{b % n}];" for b in range(1, live)]
    else:
        lines += [f"uint[8] w = {rounds};", "while (true) {", "  w += 1;", f"  if (w > {k + 1}) {{ break; }}",
                  f"  if (w % 2 == 0) continue;", f"  ry(w * 0.25) q[{q}];", "}", "c = measure q;"]

    def run(m, misread=0.0):
        m.misread = misread
        e = dict(names, c=[0] * (live or n))
        for i in range(n):
            m.gate("h", [i], [])
        f(e, m)
        for j in range(1, k + 1):
            m.gate("rx", [q], [math.pi / 5 / j])
            m.gate("t", [q], [])
        m.gate("h", [q], [])
        if not live:
            for w in range(1, k + 2):
                if w % 2:
                    m.gate("ry", [q], [w * 0.25])
            return e
        tries = 0
        while e["c"][0] == 0 and tries < rounds:
            m.gate("h", [q], [])
            e["c"][0] = m.measure(q, misread)
            tries += 1
        m.gate("x" if tries == rounds else "z", [q], [])
        for b in range(1, live):
            e["c"][b] = m.measure(b % n, misread)
        return e
    return n, "\n".join(lines) + "\n", run


def chances(n, run, misread, most=2000):
    """Every outcome's exact chance, following each result of each measurement; None when
    there are too many to follow."""
    out, path = {}, []
    for _ in range(most):
        m = Machine(n, path)
        e = run(m, misread)
        key = "".join(str(b) for b in reversed(e["c"]))
        out[key] = out.get(key, 0.0) + m.chance
        # the next path: the last choice that has another result left
        while path:
            left = [i for i in range(path[-1] + 1, 2) if m.last[len(path) - 1][i]]
            if left:
                path[-1] = left[0]
                break
            path.pop()
        if not path:
            return out
    return None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 60
    rng = random.Random(seed)
    sums = [expression_program(rng) for _ in range(4 * count)]
    known = [program(rng, 0) for _ in range(count)]
    live = []
    while len(live) < max(6, count // 4):
        n, src, run = program(rng, rng.randint(1, 3))
        misread = rng.choice([0.0, 0.0, 0.1])
        want = chances(n, run, misread)
        if want is not None:
            live.append((n, src, want, misread))
    # (the programs in a file of their own: thousands of lines of text in the Nunn program
    # would take nunnc longer to compile than to run)
    # The interpreter takes seconds for what compiled code does in milliseconds: 10 shots
    # there, the thousand only in compiled code (many.nn).
    prog = """import quantum as q
let all = from_json(read("programs.json"))
for src in all["sums"] {
    let e = q.from_qasm(src)
    print(e.error, q.counts(e, 1, 1), q.run_error())
}
// the same gates on the same qubits with exactly the same numbers (a parameter's text may
// change: ** is ^ in OpenQASM 2)
fn same(a, b) -> bool {
    if a.error != b.error or a.qubits != b.qubits or a.clbits != b.clbits or len(a.gates) != len(b.gates) { return false }
    var i = 0
    while i < len(a.gates) {
        for k in [0, 1, 2, 3] {
            if a.gates[i][k] != b.gates[i][k] { return false }
        }
        i = i + 1
    }
    return true
}
for src in all["known"] {
    let c = q.from_qasm(src)
    print(len(c.program), c.error)
    var out = []
    let s = q.state(c)
    for x in s[0] { push(out, text(bits(x))) }
    for x in s[1] { push(out, text(bits(x))) }
    print(join(out, " "))
    print(same(q.from_qasm(q.to_qasm(c)), c), same(q.from_qasm(q.to_qasm3(c)), c))
}
for l in all["live"] {
    let d = q.from_qasm(l[0])
    print(d.error)
    print(q.device_counts(d, 10, 7, 0.0, l[1]))
    print(q.run_error() == "" and (len(d.program) == 0 or q.to_qasm3(d) == l[0]))
}
"""
    many = """import quantum as q
for l in from_json(read("programs.json"))["live"] { print(q.device_counts(q.from_qasm(l[0]), 1000, 3, 0.0, l[1])) }
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("quantum.nn", "qasm3.nn"):
            (tmp / f).write_text((ROOT / "quantum" / f).read_text(encoding="utf-8"), encoding="utf-8")
        p = tmp / "qasm3_check.nn"
        p.write_text(prog, encoding="utf-8")
        (tmp / "programs.json").write_text(json.dumps({"sums": [s for s, _ in sums], "known": [s for _, s, _ in known],
                                                       "live": [[s, float(r)] for _, s, _, r in live]}), encoding="utf-8")
        p2 = tmp / "qasm3_many.nn"
        p2.write_text(many, encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(p)],
                "nunnc run": [str(NUNNC), "run", str(p)]}
        if "--native" in sys.argv:
            subprocess.run([str(NUNNC), "build", str(p), "-o", str(tmp / "check")], check=True, capture_output=True)
            runs["native"] = [str(tmp / "check")]
            subprocess.run([str(NUNNC), "build", str(p2), "-o", str(tmp / "many")], check=True, capture_output=True)
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        shots = subprocess.run([str(tmp / "many")] if "--native" in sys.argv else [str(NUNNC), "run", str(p2)],
                               capture_output=True, text=True, timeout=1800)
        shots = (shots.stdout + shots.stderr).splitlines()
    bad = 0
    for k, o in outs.items():
        if o != outs["interpreter"]:
            print(f"DIFFER: {k} prints something else than the interpreter")
            bad += 1
    got = outs["interpreter"].splitlines()
    if len(got) != len(sums) + 3 * len(known) + 3 * len(live):
        sys.exit("the Nunn program failed:\n" + outs["interpreter"][-3000:])
    for k, (src, want) in enumerate(sums):
        if got[k] != f' {{"{want}": 1}} ':
            bad += 1
            print(f"DIFF expression {k}: {got[k]!r}, want {want}:\n{src}")
    at, worst = len(sums), 0.0
    for k, (n, src, run) in enumerate(known):
        kind, amps, back = got[at:at + 3]
        at += 3
        m = Machine(n)
        run(m)
        vals = [struct.unpack("<d", struct.pack("<q", int(b)))[0] for b in amps.split()]
        e = float(np.abs(np.array(vals[:2 ** n]) + 1j * np.array(vals[2 ** n:]) - m.state).max()) if len(vals) == 2 ** (n + 1) else 9.0
        worst = max(worst, e)
        if kind != "0 " or e > 1e-9 or back != "true true":
            bad += 1
            print(f"DIFF program {k} ({kind!r}, amplitudes within {e:.1e}, read back {back}):\n{src}")
    kept = 0
    for k, (n, src, want, misread) in enumerate(live):
        err, _, fine = got[at:at + 3]
        at += 3
        counts = shots[k] if k < len(shots) else ""
        have = json.loads(counts) if counts.startswith("{") else {}
        far = [(key, have.get(key, 0), round(1000 * want.get(key, 0.0), 1)) for key in set(want) | set(have)
               if abs(have.get(key, 0) - 1000 * want.get(key, 0.0)) > 5 * math.sqrt(1000 * want.get(key, 0.0) * max(0.0, 1 - want.get(key, 0.0))) + 1]
        if err or fine != "true" or sum(have.values()) != 1000 or far:
            bad += 1
            print(f"DIFF measured program {k} (error {err!r}, {fine}, readout {misread}, far from the exact chances: {far}):\n{src}")
    print(f"{len(sums)} expressions, {len(known)} programs worked out to circuits (amplitudes within {worst:.1e} of numpy) and "
          f"{len(live)} that depend on their measurements, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
