#!/usr/bin/env python3
"""aios/ai/onnx.nn (running ONNX graphs, decision 103) against numpy.

Random graphs of dense layers (Gemm or MatMul + Add, the activations, Softmax, Reshape,
Flatten, Transpose, Identity, Constant, element-wise ops with initializers), encoded with
Google's protobuf library as compare_onnx.py does, run by a numpy reference that follows
each op's ONNX definition, and by Nunn in the interpreter and `nunnc run`: outputs within
1e-5 (relative to their largest value). Graphs Nunn must refuse (an op it does not run,
an input nothing makes) give a reason, never a crash.

    python3 tests/compare_onnx_run.py [seed] [count]
"""
import json, pathlib, random, shutil, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_onnx as co

ROOT = co.ROOT
NUNNC = co.NUNNC


def tensor(C, name, arr):
    t = C["TensorProto"](name=name, dims=list(arr.shape), data_type=1 if arr.dtype == np.float32 else 7)
    t.raw_data = arr.astype("<f4" if arr.dtype == np.float32 else "<i8").tobytes()
    return t


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make(rng, path):
    """A random graph; gives (input, numpy output) or (input, None) for one Nunn must refuse."""
    C = co.classes(rng.random() < 0.5)
    nr = np.random.default_rng(rng.randint(0, 10 ** 9))
    m = C["ModelProto"](ir_version=8)
    m.opset_import.add(domain="", version=13)
    g = m.graph
    b, d = rng.randint(1, 3), rng.randint(2, 6)
    x = nr.standard_normal((b, d)).astype("float32")
    vi = g.input.add(name="x")
    vi.type.tensor_type.elem_type = 1
    cur, val, k = "x", x, 0

    def node(op, ins, **attrs):
        nonlocal k
        k += 1
        n = g.node.add(op_type=op, name=f"n{k}", input=ins, output=[f"t{k}"])
        for name, v in attrs.items():
            a = n.attribute.add(name=name)
            if isinstance(v, float):
                a.f, a.type = v, 1
            elif isinstance(v, int):
                a.i, a.type = v, 2
            elif isinstance(v, list):
                a.ints.extend(v)
                a.type = 7
            else:
                a.t.CopyFrom(v)
                a.type = 4
        return f"t{k}"

    def init(arr):
        name = f"w{len(g.initializer)}"
        g.initializer.append(tensor(C, name, arr))
        return name

    refuse = rng.random() < 0.1
    for _ in range(rng.randint(1, 4)):
        out = rng.randint(2, 6)
        w = (nr.standard_normal((d, out)) / np.sqrt(d)).astype("float32")
        bias = nr.standard_normal(out).astype("float32")
        r = rng.random()
        if r < 0.4:
            alpha, beta, ta, tb = rng.choice([1.0, 0.5]), rng.choice([1.0, 2.0]), 0, rng.randint(0, 1)
            wt = w.T.copy() if tb else w
            cur = node("Gemm", [cur, init(wt), init(bias)], alpha=alpha, beta=beta, transA=ta, transB=tb)
            val = (val @ w) * np.float32(alpha) + bias * np.float32(beta)
        elif r < 0.7:
            cur = node("Add", [node("MatMul", [cur, init(w)]), init(bias)])
            val = val @ w + bias
        else:
            cur = node("Mul", [node("MatMul", [cur, init(w)]), init(bias)])
            val = (val @ w) * bias
        d = out
        act = rng.choice(["Relu", "Sigmoid", "Tanh", "Identity", "Neg", "Exp", None])
        if act:
            cur = node(act, [cur])
            val = {"Relu": lambda v: np.maximum(v, 0), "Sigmoid": sigmoid, "Tanh": np.tanh, "Identity": lambda v: v,
                   "Neg": lambda v: -v, "Exp": np.exp}[act](val)
        if rng.random() < 0.3:   # a detour through other shapes
            which = rng.choice(["Reshape", "Flatten", "Transpose2"])
            if which == "Reshape":
                cur = node("Reshape", [cur, init(np.array([0, -1], dtype="int64"))])
            elif which == "Flatten":
                cur = node("Flatten", [cur], axis=1)
            else:
                cur = node("Transpose", [node("Transpose", [cur], perm=[1, 0])], perm=[1, 0])
        if rng.random() < 0.2:   # a Constant times the value
            c = nr.standard_normal(d).astype("float32")
            cur = node("Mul", [cur, node("Constant", [], value=tensor(C, "c", c))])
            val = val * c
        if rng.random() < 0.2:
            s = (nr.random(d) + 0.5).astype("float32")
            cur = node(rng.choice(["Div", "Sub"]), [cur, init(s)])
            val = val / s if g.node[-1].op_type == "Div" else val - s
    if rng.random() < 0.5:
        cur = node("Softmax", [cur], axis=-1)
        e = np.exp(val - val.max(-1, keepdims=True))
        val = e / e.sum(-1, keepdims=True)
    if refuse:
        kind = rng.choice(["op", "missing"])
        if kind == "op":
            cur = node("LayerNormalization", [cur])
        else:
            cur = node("Add", [cur, "nobody_made_this"])
        val = None
    g.output.add(name=cur)
    path.write_bytes(m.SerializeToString())
    return x, val


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 40
    rng = random.Random(seed)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        shutil.copy(ROOT / "aios" / "ai" / "onnx.nn", tmp / "onnx.nn")
        lines = ["import onnx"]
        wants = []
        for k in range(count):
            x, want = make(rng, tmp / f"g{k}.onnx")
            wants.append(want)
            xs = json.dumps(x.reshape(-1).tolist())
            lines += [f'let x{k} = reshape(tensor({xs}, "f32"), {list(x.shape)})',
                      f'let r{k} = onnx.run(read("g{k}.onnx"), {{"x": x{k}}})',
                      f'if r{k}[1] != "" {{ print("refused:", r{k}[1]) }} else {{',
                      f'    for name in keys(r{k}[0]) {{ print(r{k}[0][name].shape, reshape(r{k}[0][name], [r{k}[0][name].size])) }}',
                      '}']
        (tmp / "run.nn").write_text("\n".join(lines) + "\n", encoding="utf-8")
        outs = {}
        for way, cmd in (("interpreter", [sys.executable, str(ROOT / "interpreter" / "nunn.py")]),
                         ("nunnc run", [str(NUNNC), "run"])):
            r = subprocess.run(cmd + ["run.nn"], cwd=tmp, capture_output=True, text=True, timeout=1200)
            outs[way] = r.stdout + r.stderr
        if outs["interpreter"] != outs["nunnc run"]:
            bad += 1
            print("DIFF: nunnc run prints otherwise than the interpreter")
        got = outs["interpreter"].splitlines()
        if len(got) != count:
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        worst, refused = 0.0, 0
        for k, (line, want) in enumerate(zip(got, wants)):
            if want is None:
                refused += 1
                if not line.startswith("refused: "):
                    bad += 1
                    print(f"DIFF g{k}: Nunn ran a graph it should refuse: {line[:200]}")
                continue
            if line.startswith("refused"):
                bad += 1
                print(f"DIFF g{k}: {line}")
                continue
            shape_text, flat = line.split("] [", 1)
            vals = np.array([float(v) for v in flat.rstrip("]").split(", ")])
            w = want.reshape(-1).astype("float64")
            ok_at = np.isfinite(w)
            # values that overflowed (a stack of Exp) must overflow the same way: inf as
            # inf of the same sign, nan as nan
            finite = np.array_equal(np.isfinite(vals), ok_at) and \
                all((np.isnan(a) and np.isnan(c)) or a == c for a, c in zip(vals[~ok_at], w[~ok_at]))
            err = float(np.abs(vals[ok_at] - w[ok_at]).max(initial=0) / max(np.abs(w[ok_at]).max(initial=0), 1e-30))
            worst = max(worst, err)
            if json.loads(shape_text + "]") != list(want.shape) or not finite or not err <= 1e-5:
                bad += 1
                print(f"DIFF g{k}: shape {shape_text}] vs {list(want.shape)}, error {err:.1e}")
        print(f"{count} ONNX graphs ({refused} to refuse), interpreter = nunnc run, within {worst:.1e} of numpy: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
