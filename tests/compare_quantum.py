#!/usr/bin/env python3
"""The quantum simulator written in Nunn (quantum/quantum.nn) against numpy.

Random OpenQASM 2.0 circuits (1 to 5 qubits, every gate the simulator knows, parameters
written as expressions such as -3*pi/4, and gates the program defines, in terms of
each other too, with parameters such as sin(alpha)/2) are read by from_qasm() and
simulated; each
amplitude must be numpy's (the circuit's unitary built with Kronecker products, Qiskit's
qubit order) to 1e-9. to_qasm() must read back to the same circuit, and the interpreter,
`nunnc run` and (with --native) a native build must print exactly the same, counts of
measured shots included.

Dynamic circuits (measurements in the middle, resets, and `if(c==n)` gates, also on
parts of the classical bits) are checked by their counts: numpy works out the exact
chance of every outcome by following both results of each measurement, and each count
of 1000 shots must be within five standard deviations of it (outcomes numpy says never
happen must never appear). Noisy circuits (noisy_counts: an X, Y or Z error with chance p
on each qubit after each gate, and with device_counts each measured bit read wrongly
with chance r) are checked the same way against numpy's density matrix with the
depolarizing channel after each gate, and the readout flips applied to its outcomes.

The classical code of OpenQASM 3 (quantum/qasm3.nn) is checked in compare_qasm3.py.

    python3 tests/compare_quantum.py [seed] [count] [--native]
"""
import json, math, pathlib, random, re, struct, subprocess, sys, tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"

ONE = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p", "u1", "u2", "u3", "u"]
TWO = ["cx", "cy", "cz", "ch", "swap", "crx", "cry", "crz", "cp", "cu1", "cu3"]
THREE = ["ccx", "cswap"]
NPARAM = {"rx": 1, "ry": 1, "rz": 1, "p": 1, "u1": 1, "u2": 2, "u3": 3, "u": 3, "crx": 1, "cry": 1, "crz": 1,
          "cp": 1, "cu1": 1, "cu3": 3}

def u3(t, p, l):
    return np.array([[math.cos(t / 2), -np.exp(1j * l) * math.sin(t / 2)],
                     [np.exp(1j * p) * math.sin(t / 2), np.exp(1j * (p + l)) * math.cos(t / 2)]])

def mat(name, a):
    r = 1 / math.sqrt(2)
    m = {"id": [[1, 0], [0, 1]], "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]], "z": [[1, 0], [0, -1]],
         "h": [[r, r], [r, -r]], "s": [[1, 0], [0, 1j]], "sdg": [[1, 0], [0, -1j]],
         "t": [[1, 0], [0, np.exp(1j * math.pi / 4)]], "tdg": [[1, 0], [0, np.exp(-1j * math.pi / 4)]],
         "sx": [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]],
         "sxdg": [[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]}
    if name in m:
        return np.array(m[name], dtype=complex)
    if name == "rx":
        return np.array([[math.cos(a[0] / 2), -1j * math.sin(a[0] / 2)], [-1j * math.sin(a[0] / 2), math.cos(a[0] / 2)]])
    if name == "ry":
        return np.array([[math.cos(a[0] / 2), -math.sin(a[0] / 2)], [math.sin(a[0] / 2), math.cos(a[0] / 2)]])
    if name == "rz":
        return np.diag([np.exp(-1j * a[0] / 2), np.exp(1j * a[0] / 2)])
    if name in ("p", "u1"):
        return np.diag([1, np.exp(1j * a[0])])
    if name == "u2":
        return u3(math.pi / 2, a[0], a[1])
    return u3(*a)

def apply_gate(state, n, name, qs, a):
    """numpy reference: build the whole unitary from projectors and Kronecker products."""
    I2, P0, P1 = np.eye(2), np.diag([1, 0]), np.diag([0, 1])
    def kron(ms):   # ms[k] acts on qubit k; qubit 0 is the lowest bit, so it goes last
        out = np.array([[1]], dtype=complex)
        for k in reversed(range(n)):
            out = np.kron(out, ms.get(k, I2))
        return out
    if name in ONE:
        U = kron({qs[0]: mat(name, a)})
    elif name in ("swap", "cswap"):
        ctrl = qs[:-2]
        x, y = qs[-2], qs[-1]
        sw = sum(kron({x: A, y: B}) for A, B in [(P0, P0), (P1, P1)]) + \
             kron({x: np.array([[0, 1], [0, 0]]), y: np.array([[0, 0], [1, 0]])}) + \
             kron({x: np.array([[0, 0], [1, 0]]), y: np.array([[0, 1], [0, 0]])})
        if ctrl:
            on = kron({ctrl[0]: P1})
            U = on @ sw + kron({ctrl[0]: P0})
        else:
            U = sw
    else:
        ctrl, t = qs[:-1], qs[-1]
        base = "x" if name == "ccx" else {"cu1": "p"}.get(name, name[1:])
        on = {c: P1 for c in ctrl}
        # U on the target where every control is 1, the identity elsewhere
        U = kron({**on, t: mat(base, a)}) + (np.eye(2 ** n) - kron(on))
    return U @ state

PARAM_TEXTS = ["pi/2", "-pi/4", "3*pi/4", "0.25", "-1.5", "2*pi/7", "pi", "(1+pi)/3", "1e-3", "-0.5*pi", "2^-1"]

def param_value(t):
    return eval(t.replace("pi", "math.pi").replace("^", "**"), {"math": math})

FORMALS = ["alpha", "beta", "gamma"]
QARGS = ["qa", "qb", "qc"]
FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "ln": math.log, "sqrt": math.sqrt,
         "pi": math.pi}

def body_param(rng, formals):
    if not formals or rng.random() < 0.3:
        return rng.choice(PARAM_TEXTS + ["sin(pi/5)", "sqrt(2)", "ln(3)/2", "exp(-1)"])
    a, b = rng.choice(formals), rng.choice(formals)
    return rng.choice([a, f"-{a}", f"{a}/2", f"{a}+{b}", f"2*{a}-pi/4", f"sin({a})", f"cos({a})*{b}",
                       f"({a}-{b})^2", f"-{a}/3+0.5"])

def eval_param(t, env):
    return eval(t.replace("^", "**"), {"__builtins__": {}}, {**FUNCS, **env})

def random_gate(rng, k, defs):
    """gate g<k>(params) qargs { body }: its text and (params, qubit count, body)."""
    nq = rng.randint(1, 3)
    formals = FORMALS[:rng.randint(0, 2)]
    body = []
    for _ in range(rng.randint(1, 5)):
        usable = [d for d, (fp, fq, _) in defs.items() if fq <= nq]
        choices = ONE + (TWO if nq >= 2 else []) + (THREE if nq >= 3 else []) + usable * 3
        name = rng.choice(choices)
        if name in defs:
            npar, nqs = len(defs[name][0]), defs[name][1]
        else:
            npar, nqs = NPARAM.get(name, 0), 1 if name in ONE else 2 if name in TWO else 3
        body.append((name, rng.sample(range(nq), nqs), [body_param(rng, formals) for _ in range(npar)]))
    lines = []
    for name, qs, ps in body:
        head = name + (f"({', '.join(ps)})" if ps else "")
        lines.append(f"{head} {', '.join(QARGS[x] for x in qs)};")
    head = f"g{k}" + (f"({', '.join(formals)})" if formals else "")
    text = f"gate {head} {', '.join(QARGS[:nq])} {{ " + " ".join(lines) + " }"
    return text, (formals, nq, body)

def expand(defs, name, values, qubits):
    """The built-in gates a defined gate stands for, as numpy will apply them."""
    formals, _, body = defs[name]
    env = dict(zip(formals, values))
    out = []
    for bname, qs, ps in body:
        vals = [eval_param(p, env) for p in ps]
        actual = [qubits[x] for x in qs]
        if bname in defs:
            out += expand(defs, bname, vals, actual)
        else:
            out.append((bname, actual, vals))
    return out

def random_circuit(rng):
    n = rng.randint(1, 5)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    defs = {}
    if rng.random() < 0.5:
        for k in range(rng.randint(1, 3)):
            text, d = random_gate(rng, k, defs)
            if d[1] <= n:
                defs[f"g{k}"] = d
                lines.append(text)
    ops = []
    for _ in range(rng.randint(1, 25)):
        choices = ONE + (TWO if n >= 2 else []) + (THREE if n >= 3 else []) + list(defs) * 4
        name = rng.choice(choices)
        if name in defs:
            k, npar = defs[name][1], len(defs[name][0])
        else:
            k, npar = (1 if name in ONE else 2 if name in TWO else 3), NPARAM.get(name, 0)
        qs = rng.sample(range(n), k)
        ps = [rng.choice(PARAM_TEXTS) for _ in range(npar)]
        head = name + (f"({','.join(ps)})" if ps else "")
        lines.append(f"{head} {','.join(f'q[{x}]' for x in qs)};")
        if name in defs:
            ops += expand(defs, name, [param_value(p) for p in ps], qs)
        else:
            ops.append((name, qs, [param_value(p) for p in ps]))
    if rng.random() < 0.3 and n >= 1:   # a whole-register gate
        lines.append("h q;")
        ops += [("h", [x], []) for x in range(n)]
    lines.append("measure q -> c;")
    return n, "\n".join(lines) + "\n", ops

def random_dynamic(rng):
    """A circuit with measurements in the middle, resets and if-statements: its text and
    its operations (name, qubits, params, bit, condition: (first, size, value) or None,
    statement number)."""
    n = rng.randint(1, 3)
    sizes = rng.choice([[n], [1] * n, [n, 1]] if n > 1 else [[1], [2]])
    regs, first = [], 0
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for k, size in enumerate(sizes):
        regs.append((f"r{k}", first, size))
        lines.append(f"creg r{k}[{size}];")
        first += size
    nbits = first
    ops = []
    for stmt in range(rng.randint(3, 14)):
        cond = None
        head = ""
        if stmt > 0 and rng.random() < 0.35:
            name, f, size = rng.choice(regs)
            value = rng.randint(0, 2 ** size - 1)
            cond = (f, size, value)
            head = f"if({name}=={value}) "
        kind = rng.random()
        if kind < 0.3:
            q, b = rng.randrange(n), rng.randrange(nbits)
            name, f, size = next(r for r in regs if r[1] <= b < r[1] + r[2])
            lines.append(f"{head}measure q[{q}] -> {name}[{b - f}];")
            ops.append(("measure", [q], [], b, cond, stmt))
        elif kind < 0.4:
            q = rng.randrange(n)
            lines.append(f"{head}reset q[{q}];")
            ops.append(("reset", [q], [], None, cond, stmt))
        else:
            choices = ONE + (TWO if n >= 2 else [])
            g = rng.choice(choices)
            k = 1 if g in ONE else 2
            qs = rng.sample(range(n), k)
            ps = [rng.choice(PARAM_TEXTS) for _ in range(NPARAM.get(g, 0))]
            lines.append(f"{head}{g}{'(' + ','.join(ps) + ')' if ps else ''} {','.join(f'q[{x}]' for x in qs)};")
            ops.append((g, qs, [param_value(t) for t in ps], None, cond, stmt))
    # every bit read at the end from some qubit, so the outcomes say something
    for b in range(nbits):
        q = b % n
        name, f, size = next(r for r in regs if r[1] <= b < r[1] + r[2])
        lines.append(f"measure q[{q}] -> {name}[{b - f}];")
        ops.append(("measure", [q], [], b, None, 1000 + b))
    return n, nbits, "\n".join(lines) + "\n", ops

def outcome_chances(n, nbits, ops):
    """Every outcome's exact chance, following both results of each measurement."""
    start = np.zeros(2 ** n, dtype=complex)
    start[0] = 1
    branches = [(1.0, start, [0] * nbits)]
    for name, qs, a, bit, cond, stmt in ops:
        out = []
        for p, st, bits in branches:
            if cond is not None:
                f, size, value = cond
                if sum(bits[f + i] << i for i in range(size)) != value:
                    out.append((p, st, bits))
                    continue
            if name in ("measure", "reset"):
                q = qs[0]
                ones = np.array([(i >> q) & 1 for i in range(2 ** n)])
                p1 = float(np.sum(np.abs(st[ones == 1]) ** 2))
                for r, pr in ((0, 1 - p1), (1, p1)):
                    if pr <= 1e-12:
                        continue
                    ns = np.where(ones == r, st, 0) / np.sqrt(pr)
                    nb = list(bits)
                    if name == "measure":
                        nb[bit] = r
                    elif r == 1:
                        ns = apply_gate(ns, n, "x", [q], [])
                    out.append((p * pr, ns, nb))
            else:
                out.append((p, apply_gate(st, n, name, qs, a), bits))
        branches = out
    chances = {}
    for p, _, bits in branches:
        key = "".join(str(b) for b in reversed(bits))
        chances[key] = chances.get(key, 0.0) + p
    return chances

def random_noisy(rng):
    """A circuit of gates measured at the end, and a noise level."""
    n = rng.randint(1, 3)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    ops = []
    for _ in range(rng.randint(1, 8)):
        g = rng.choice(ONE + (TWO if n >= 2 else []))
        qs = rng.sample(range(n), 1 if g in ONE else 2)
        ps = [rng.choice(PARAM_TEXTS) for _ in range(NPARAM.get(g, 0))]
        lines.append(f"{g}{'(' + ','.join(ps) + ')' if ps else ''} {','.join(f'q[{x}]' for x in qs)};")
        ops.append((g, qs, [param_value(t) for t in ps]))
    lines.append("measure q -> c;")
    return n, "\n".join(lines) + "\n", ops, rng.choice([0.02, 0.1, 0.3]), rng.choice([0.0, 0.05, 0.2])

def noisy_chances(n, ops, noise, readout=0.0):
    """The outcome chances from the density matrix, with the depolarizing channel on each
    qubit a gate acted on, after the gate; then each measured bit read wrongly with chance
    `readout`, or, when it is a pair (p01, p10), a 0 read as 1 with chance p01 and a 1 read
    as 0 with chance p10."""
    p01, p10 = readout if isinstance(readout, tuple) else (readout, readout)
    dim = 2 ** n
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 1
    def unitary(name, qs, a):
        return np.column_stack([apply_gate(np.eye(dim, dtype=complex)[:, i], n, name, qs, a) for i in range(dim)])
    for name, qs, a in ops:
        U = unitary(name, qs, a)
        rho = U @ rho @ U.conj().T
        for q in qs:
            errs = [unitary(e, [q], []) for e in "xyz"]
            rho = (1 - noise) * rho + noise / 3 * sum(E @ rho @ E.conj().T for E in errs)
    probs = np.real(np.diag(rho))
    for b in range(n):
        probs = np.array([(1 - p10) * probs[i] + p01 * probs[i ^ (1 << b)] if i >> b & 1 else
                          (1 - p01) * probs[i] + p10 * probs[i ^ (1 << b)] for i in range(dim)])
    return {format(i, f"0{n}b"): float(p) for i, p in enumerate(probs) if p > 1e-12}

def to_v3(src):
    """The same program in OpenQASM 3, written independently of quantum.nn's to_qasm3."""
    out = []
    for line in src.splitlines():
        t = line.strip()
        t = re.sub(r"^OPENQASM 2\.0;", "OPENQASM 3.0;", t)
        t = t.replace('include "qelib1.inc";', 'include "stdgates.inc";')
        t = re.sub(r"^qreg (\w+)\[(\d+)\];", r"qubit[\2] \1;", t)
        t = re.sub(r"^creg (\w+)\[(\d+)\];", r"bit[\2] \1;", t)
        t = re.sub(r"^if\((\w+)==(\d+)\) ", r"if (\1 == \2) ", t)
        t = re.sub(r"measure ([^;]+?) -> ([^;]+);", r"\2 = measure \1;", t)
        t = t.replace("^", "**").replace("ln(", "log(")     # ^ is exclusive or in OpenQASM 3
        out.append(t)
    return "\n".join(out) + "\n"

def lit(s):
    return json.dumps(s)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 60
    rng = random.Random(seed)
    circuits = [random_circuit(rng) for _ in range(count)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("quantum.nn", "qasm3.nn"):
            (tmp / f).write_text((ROOT / "quantum" / f).read_text(encoding="utf-8"), encoding="utf-8")
        prog = ["import quantum as q", "var out = []"]
        for k, (n, src, _) in enumerate(circuits):
            prog += [f"let c{k} = q.from_qasm({lit(src)})",
                     f'print(c{k}.error)',
                     "out = []",
                     f"let s{k} = q.state(c{k})",
                     f"for x in s{k}[0] {{ push(out, text(bits(x))) }}",
                     f"for x in s{k}[1] {{ push(out, text(bits(x))) }}",
                     'print(join(out, " "))',
                     f"print(q.to_qasm(q.from_qasm(q.to_qasm(c{k}))) == q.to_qasm(c{k}) and "
                     f"q.to_qasm(q.from_qasm(q.to_qasm3(c{k}))) == q.to_qasm(c{k}) and "
                     f"q.to_qasm(q.from_qasm({lit(to_v3(src))})) == q.to_qasm(c{k}))",
                     f"print(q.counts(c{k}, 64, {k}))"]
        rng2 = random.Random(seed + 1000)
        dynamic = [random_dynamic(rng2) for _ in range(max(6, count // 10))]
        for k, (n, nbits, src, _) in enumerate(dynamic):
            prog += [f"let d{k} = q.from_qasm({lit(src)})",
                     f'print(d{k}.error)',
                     f"print(q.to_qasm(q.from_qasm(q.to_qasm(d{k}))) == q.to_qasm(d{k}) and "
                     f"q.to_qasm(q.from_qasm(q.to_qasm3(d{k}))) == q.to_qasm(d{k}) and "
                     f"q.to_qasm(q.from_qasm({lit(to_v3(src))})) == q.to_qasm(d{k}))",
                     f"print(q.counts(d{k}, 1000, {k}))",
                     f"print(q.counts(q.from_qasm(q.to_qasm(d{k})), 200, {k}) == q.counts(d{k}, 200, {k}))"]
        rng3 = random.Random(seed + 2000)
        noisy = [random_noisy(rng3) for _ in range(max(6, count // 10))]
        # every other circuit with readout errors gets different chances for 0 -> 1 and
        # 1 -> 0 (readout_counts)
        noisy = [(n, src, ops, noise, (r / 4, r * 1.5) if r and k % 2 else r)
                 for k, (n, src, ops, noise, r) in enumerate(noisy)]
        for k, (n, src, _, noise, readout) in enumerate(noisy):
            if readout == 0.0:
                prog += [f"print(q.noisy_counts(q.from_qasm({lit(src)}), 1000, {k}, {noise}))"]
            elif isinstance(readout, tuple):
                prog += [f"print(q.readout_counts(q.from_qasm({lit(src)}), 1000, {k}, {noise}, {readout[0]}, {readout[1]}))"]
            else:
                prog += [f"print(q.device_counts(q.from_qasm({lit(src)}), 1000, {k}, {noise}, {readout}))"]
        p = tmp / "quantum_check.nn"
        p.write_text("\n".join(prog) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(p)],
                "nunnc run": [str(NUNNC), "run", str(p)]}
        if "--native" in sys.argv:
            exe = tmp / "quantum_check"
            subprocess.run([str(NUNNC), "build", str(p), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1200) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
    bad = 0
    for k, o in outs.items():
        if o != outs["interpreter"]:
            print(f"DIFFER: {k} prints something else than the interpreter")
            bad += 1
    got = outs["interpreter"].splitlines()
    if len(got) != 4 * len(circuits) + 4 * len(dynamic) + len(noisy):
        print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
        sys.exit(1)
    worst = 0.0
    for k, (n, src, ops) in enumerate(circuits):
        err, amps, roundtrip, counts = got[4 * k:4 * k + 4]
        want = np.zeros(2 ** n, dtype=complex)
        want[0] = 1
        for name, qs, a in ops:
            want = apply_gate(want, n, name, qs, a)
        vals = [struct.unpack("<d", struct.pack("<q", int(b)))[0] for b in amps.split()]
        mine = np.array(vals[:2 ** n]) + 1j * np.array(vals[2 ** n:])
        e = float(np.abs(mine - want).max())
        worst = max(worst, e)
        total = sum(json.loads(counts).values()) if counts.startswith("{") else -1
        ok = err == "" and e < 1e-9 and roundtrip == "true" and total == 64
        if not ok:
            bad += 1
            print(f"DIFF circuit {k} (error {err!r}, amplitudes within {e:.1e}, round trip {roundtrip}, "
                  f"{total} shots):\n{src}")
    at = 4 * len(circuits)
    for k, (n, nbits, src, ops) in enumerate(dynamic):
        err, roundtrip, counts, same = got[at:at + 4]
        at += 4
        want = outcome_chances(n, nbits, ops)
        have = json.loads(counts) if counts.startswith("{") else {}
        far = []
        for key in set(want) | set(have):
            pr, c = want.get(key, 0.0), have.get(key, 0)
            if abs(c - 1000 * pr) > 5 * math.sqrt(1000 * pr * (1 - pr)) + 1:
                far.append((key, c, round(1000 * pr, 1)))
        ok = err == "" and roundtrip == "true" and same == "true" and sum(have.values()) == 1000 and not far
        if not ok:
            bad += 1
            print(f"DIFF dynamic circuit {k} (error {err!r}, round trip {roundtrip}, same counts after it {same}, "
                  f"counts far from numpy's chances: {far}):\n{src}")
    for k, (n, src, ops, noise, readout) in enumerate(noisy):
        counts = got[at]
        at += 1
        want = noisy_chances(n, ops, noise, readout)
        have = json.loads(counts) if counts.startswith("{") else {}
        far = []
        for key in set(want) | set(have):
            pr, c = want.get(key, 0.0), have.get(key, 0)
            if abs(c - 1000 * pr) > 5 * math.sqrt(1000 * pr * (1 - pr)) + 1:
                far.append((key, c, round(1000 * pr, 1)))
        if sum(have.values()) != 1000 or far:
            bad += 1
            print(f"DIFF noisy circuit {k} (noise {noise}, readout {readout}, counts far from numpy's chances: {far}):\n{src}")
    print(f"{len(circuits)} random circuits, {len(runs)} ways of running Nunn: amplitudes within {worst:.1e} "
          f"of numpy; {len(dynamic)} dynamic circuits (mid-circuit measurements, resets, if) and "
          f"{len(noisy)} noisy ones (gate and readout errors) with counts matching numpy's chances; {bad} differ")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
