#!/usr/bin/env python3
"""The quantum simulator written in Nunn (quantum/quantum.nn) against numpy.

Random OpenQASM 2.0 circuits (1 to 5 qubits, every gate the simulator knows, parameters
written as expressions such as -3*pi/4) are read by from_qasm() and simulated; each
amplitude must be numpy's (the circuit's unitary built with Kronecker products, Qiskit's
qubit order) to 1e-9. to_qasm() must read back to the same circuit, and the interpreter,
`nunnc run` and (with --native) a native build must print exactly the same, counts of
measured shots included.

    python3 tests/compare_quantum.py [seed] [count] [--native]
"""
import json, math, pathlib, random, struct, subprocess, sys, tempfile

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

def random_circuit(rng):
    n = rng.randint(1, 5)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    ops = []
    for _ in range(rng.randint(1, 25)):
        choices = ONE + (TWO if n >= 2 else []) + (THREE if n >= 3 else [])
        name = rng.choice(choices)
        k = 1 if name in ONE else 2 if name in TWO else 3
        qs = rng.sample(range(n), k)
        ps = [rng.choice(PARAM_TEXTS) for _ in range(NPARAM.get(name, 0))]
        head = name + (f"({','.join(ps)})" if ps else "")
        lines.append(f"{head} {','.join(f'q[{x}]' for x in qs)};")
        ops.append((name, qs, [param_value(p) for p in ps]))
    if rng.random() < 0.3 and n >= 1:   # a whole-register gate
        lines.append("h q;")
        ops += [("h", [x], []) for x in range(n)]
    lines.append("measure q -> c;")
    return n, "\n".join(lines) + "\n", ops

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
        (tmp / "quantum.nn").write_text((ROOT / "quantum" / "quantum.nn").read_text(encoding="utf-8"), encoding="utf-8")
        prog = ["import quantum as q", "var out = []"]
        for k, (n, src, _) in enumerate(circuits):
            prog += [f"let c{k} = q.from_qasm({lit(src)})",
                     f'print(c{k}.error)',
                     "out = []",
                     f"let s{k} = q.state(c{k})",
                     f"for x in s{k}[0] {{ push(out, text(bits(x))) }}",
                     f"for x in s{k}[1] {{ push(out, text(bits(x))) }}",
                     'print(join(out, " "))',
                     f"print(q.to_qasm(q.from_qasm(q.to_qasm(c{k}))) == q.to_qasm(c{k}))",
                     f"print(q.counts(c{k}, 64, {k}))"]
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
    if len(got) != 4 * len(circuits):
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
    print(f"{len(circuits)} random circuits, {len(runs)} ways of running Nunn: amplitudes within {worst:.1e} "
          f"of numpy, {bad} differ")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
