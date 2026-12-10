#!/usr/bin/env python3
"""aios/ai/onnx.nn (running ONNX graphs, decision 103) against numpy.

Random graphs of dense layers (Gemm or MatMul + Add, the activations, Softmax, Reshape,
Flatten, Transpose, Identity, Constant, element-wise ops with initializers), and of
convolutional layers over images [N, C, H, W] (Conv with groups, strides, pads,
dilations and auto_pad; BatchNormalization; MaxPool, AveragePool, the global pools;
Concat; Squeeze, Unsqueeze; Clip, LeakyRelu, HardSigmoid, HardSwish), and of the ops
that move values (Transpose of any rank, Gather, Slice, Pad, Resize, ArgMax), and of
quantized and transformer layers (QuantizeLinear and DequantizeLinear per tensor and per
axis, LayerNormalization, MatMul over batches, Softmax on any axis, the reductions, Pow,
Gelu, Shape, Cast), encoded with
Google's protobuf library as compare_onnx.py does, run by a numpy reference that follows
each op's ONNX definition, and by Nunn in the interpreter and `nunnc run`: outputs within
1e-5 (relative to their largest value). Graphs Nunn must refuse (an op it does not run,
an input nothing makes) give a reason, never a crash.

    python3 tests/compare_onnx_run.py [seed] [count]
"""
import json, math, pathlib, random, shutil, subprocess, sys, tempfile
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
            cur = node(rng.choice(["NonMaxSuppression", "LayerNormalization"]), [cur])   # unknown, or missing an input
        else:
            cur = node("Add", [cur, "nobody_made_this"])
        val = None
    g.output.add(name=cur)
    path.write_bytes(m.SerializeToString())
    return x, val


def conv_ref(x, w, b, st, pads, dil, group):
    """ONNX Conv on one batch, in float64 straight from its definition."""
    N, C, H, W = x.shape
    M, cg, kh, kw = w.shape
    xp = np.pad(x.astype("float64"), ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    ho = (xp.shape[2] - dil[0] * (kh - 1) - 1) // st[0] + 1
    wo = (xp.shape[3] - dil[1] * (kw - 1) - 1) // st[1] + 1
    out = np.zeros((N, M, ho, wo))
    mg = M // group
    for m in range(M):
        g = m // mg
        for i in range(ho):
            for j in range(wo):
                win = xp[:, g * cg:(g + 1) * cg, i * st[0]:i * st[0] + dil[0] * (kh - 1) + 1:dil[0],
                         j * st[1]:j * st[1] + dil[1] * (kw - 1) + 1:dil[1]]
                out[:, m, i, j] = (win * w[m]).sum((1, 2, 3))
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out


def pool_ref(x, kind, k, st, pads, include_pad=False):
    N, C, H, W = x.shape
    fill = -np.inf if kind == "max" else 0.0
    xp = np.pad(x.astype("float64"), ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])), constant_values=fill)
    inside = np.pad(np.ones((H, W)), ((pads[0], pads[2]), (pads[1], pads[3])))
    ho = (xp.shape[2] - k[0]) // st[0] + 1
    wo = (xp.shape[3] - k[1]) // st[1] + 1
    out = np.zeros((N, C, ho, wo))
    for i in range(ho):
        for j in range(wo):
            win = xp[:, :, i * st[0]:i * st[0] + k[0], j * st[1]:j * st[1] + k[1]]
            if kind == "max":
                out[:, :, i, j] = win.max((2, 3))
            else:
                n = k[0] * k[1] if include_pad else inside[i * st[0]:i * st[0] + k[0], j * st[1]:j * st[1] + k[1]].sum()
                out[:, :, i, j] = win.sum((2, 3)) / n
    return out


def make_conv(rng, path):
    """A random convolutional graph over x [N, C, H, W]; (input, numpy output or None)."""
    C_ = co.classes(rng.random() < 0.5)
    nr = np.random.default_rng(rng.randint(0, 10 ** 9))
    m = C_["ModelProto"](ir_version=8)
    m.opset_import.add(domain="", version=13)
    g = m.graph
    x = nr.standard_normal((rng.randint(1, 2), rng.randint(1, 3), rng.randint(5, 9), rng.randint(5, 9))).astype("float32")
    vi = g.input.add(name="x")
    vi.type.tensor_type.elem_type = 1
    cur, val, k = "x", x.astype("float64"), [0]

    def node(op, ins, **attrs):
        k[0] += 1
        n = g.node.add(op_type=op, name=f"n{k[0]}", input=ins, output=[f"t{k[0]}"])
        for name, v in attrs.items():
            a = n.attribute.add(name=name)
            if isinstance(v, float):
                a.f, a.type = v, 1
            elif isinstance(v, int):
                a.i, a.type = v, 2
            elif isinstance(v, str):
                a.s, a.type = v.encode(), 3
            else:
                a.ints.extend(v)
                a.type = 7
        return f"t{k[0]}"

    def init(arr):
        name = f"w{len(g.initializer)}"
        g.initializer.append(tensor(C_, name, arr))
        return name

    def conv(cur, val, out_ch=None):
        C, H, W = val.shape[1:]
        depthwise = out_ch is None and rng.random() < 0.3
        group = C if depthwise else 1
        M = C * rng.randint(1, 2) if depthwise else (out_ch or rng.randint(1, 4))
        kh, kw = rng.randint(1, 3), rng.randint(1, 3)
        st = [rng.randint(1, 2), rng.randint(1, 2)]
        dil = [rng.randint(1, 2), rng.randint(1, 2)] if rng.random() < 0.3 else [1, 1]
        w = (nr.standard_normal((M, C // group, kh, kw)) / np.sqrt(C * kh * kw / group)).astype("float32")
        b = nr.standard_normal(M).astype("float32") if rng.random() < 0.7 else None
        attrs = dict(kernel_shape=[kh, kw], strides=st, dilations=dil, group=group)
        if rng.random() < 0.25:
            attrs["auto_pad"] = rng.choice(["SAME_UPPER", "SAME_LOWER"])
            pads = [0, 0, 0, 0]
            for i, size in enumerate((H, W)):
                out = -(-size // st[i])
                total = max(0, (out - 1) * st[i] + dil[i] * ((kh, kw)[i] - 1) + 1 - size)
                small = total // 2 if attrs["auto_pad"] == "SAME_UPPER" else total - total // 2
                pads[i], pads[i + 2] = small, total - small
        else:
            pads = [rng.randint(0, 1) for _ in range(4)]
            attrs["pads"] = pads
        if H + pads[0] + pads[2] < dil[0] * (kh - 1) + 1 or W + pads[1] + pads[3] < dil[1] * (kw - 1) + 1:
            return cur, val
        ins = [cur, init(w)] + ([init(b)] if b is not None else [])
        return node("Conv", ins, **attrs), conv_ref(val, w, b, st, pads, dil, group)

    refuse = rng.random() < 0.1
    for _ in range(rng.randint(1, 3)):
        cur, val = conv(cur, val)
        C = val.shape[1]
        if rng.random() < 0.4:
            sc, bb = (nr.random(C) + 0.5).astype("float32"), nr.standard_normal(C).astype("float32")
            mu, var = nr.standard_normal(C).astype("float32"), (nr.random(C) + 0.5).astype("float32")
            cur = node("BatchNormalization", [cur, init(sc), init(bb), init(mu), init(var)], epsilon=1e-5)
            r = lambda v: v.astype("float64").reshape(1, -1, 1, 1)
            val = (val - r(mu)) / np.sqrt(r(var) + 1e-5) * r(sc) + r(bb)
        act = rng.choice(["Relu", "LeakyRelu", "HardSigmoid", "HardSwish", "Clip", "Sigmoid", None])
        if act == "LeakyRelu":
            cur, val = node(act, [cur], alpha=0.1), np.where(val > 0, val, 0.1 * val)
        elif act == "HardSigmoid":
            cur, val = node(act, [cur], alpha=0.25, beta=0.5), np.clip(0.25 * val + 0.5, 0, 1)
        elif act == "HardSwish":
            cur, val = node(act, [cur]), val * np.clip(val / 6 + 0.5, 0, 1)
        elif act == "Clip":
            cur, val = node(act, [cur, init(np.array(-0.5, "float32")), init(np.array(0.75, "float32"))]), np.clip(val, -0.5, 0.75)
        elif act:
            cur, val = node(act, [cur]), np.maximum(val, 0) if act == "Relu" else sigmoid(val)
        if rng.random() < 0.35 and min(val.shape[2:]) >= 2:
            kind = rng.choice(["MaxPool", "AveragePool"])
            kk = [rng.randint(1, 2), rng.randint(1, 2)]
            st = [rng.randint(1, 2), rng.randint(1, 2)]
            pads = [rng.randint(0, kk[0] - 1), rng.randint(0, kk[1] - 1), rng.randint(0, kk[0] - 1), rng.randint(0, kk[1] - 1)]
            inc = rng.randint(0, 1)
            attrs = dict(kernel_shape=kk, strides=st, pads=pads)
            if kind == "AveragePool":
                attrs["count_include_pad"] = inc
            cur = node(kind, [cur], **attrs)
            val = pool_ref(val, "max" if kind == "MaxPool" else "avg", kk, st, pads, inc == 1)
        if rng.random() < 0.3:   # a 1x1 branch joined along the channels
            branch, bval = node("Conv", [cur, init((nr.standard_normal((2, C, 1, 1)) / np.sqrt(C)).astype("float32"))],
                                kernel_shape=[1, 1]), None
            w = np.frombuffer(g.initializer[-1].raw_data, "<f4").reshape(2, C, 1, 1)
            bval = conv_ref(val, w, None, [1, 1], [0, 0, 0, 0], [1, 1], 1)
            cur = node("Concat", [cur, branch], axis=rng.choice([1, -3]))
            val = np.concatenate([val, bval], 1)
        if rng.random() < 0.2:   # a detour through a size of 1
            cur = node("Squeeze", [node("Unsqueeze", [cur, init(np.array([2], "int64"))]), init(np.array([2], "int64"))])
    end = rng.choice(["GlobalAveragePool", "GlobalMaxPool", None])
    if end:
        cur = node(end, [cur])
        val = val.mean((2, 3), keepdims=True) if end == "GlobalAveragePool" else val.max((2, 3), keepdims=True)
        if rng.random() < 0.5:
            cur = node("Squeeze", [cur, init(np.array([2, 3], "int64"))])
            val = val.reshape(val.shape[:2])
    if refuse:
        cur = node("MaxPool", [cur], kernel_shape=[1, 1], ceil_mode=1)
        val = None
    g.output.add(name=cur)
    path.write_bytes(m.SerializeToString())
    return x, val


def resize_ref(x, mode, ct, nm, out_hw, scales):
    """ONNX Resize of the last two sizes, point by point from its definition."""
    N, C, H, W = x.shape
    def coord(k, n, out, scale):
        if ct == "asymmetric":
            return k / scale
        if ct == "half_pixel" or (ct == "pytorch_half_pixel" and out > 1):
            return (k + 0.5) / scale - 0.5
        if ct == "align_corners" and out > 1:
            return k * (n - 1) / (out - 1)
        return 0.0
    def near(c, n):
        p = {"round_prefer_floor": math.ceil(c - 0.5), "round_prefer_ceil": math.floor(c + 0.5),
             "floor": math.floor(c), "ceil": math.ceil(c)}[nm]
        return min(max(p, 0), n - 1)
    oh, ow = out_hw
    y = np.zeros((N, C, oh, ow))
    for i in range(oh):
        ci = coord(i, H, oh, scales[0])
        for j in range(ow):
            cj = coord(j, W, ow, scales[1])
            if mode == "nearest":
                y[:, :, i, j] = x[:, :, near(ci, H), near(cj, W)]
            else:
                a, b = min(max(ci, 0.0), H - 1.0), min(max(cj, 0.0), W - 1.0)
                i0, j0 = min(math.floor(a), H - 1), min(math.floor(b), W - 1)
                i1, j1 = min(i0 + 1, H - 1), min(j0 + 1, W - 1)
                fa, fb = a - i0, b - j0
                y[:, :, i, j] = (x[:, :, i0, j0] * (1 - fa) * (1 - fb) + x[:, :, i1, j0] * fa * (1 - fb)
                                 + x[:, :, i0, j1] * (1 - fa) * fb + x[:, :, i1, j1] * fa * fb)
    return y


def make_moves(rng, path):
    """A random graph of the ops that move values; (input, numpy output or None)."""
    C_ = co.classes(rng.random() < 0.5)
    nr = np.random.default_rng(rng.randint(0, 10 ** 9))
    m = C_["ModelProto"](ir_version=8)
    m.opset_import.add(domain="", version=13)
    g = m.graph
    x = nr.standard_normal((rng.randint(1, 2), rng.randint(1, 3), rng.randint(2, 5), rng.randint(2, 5))).astype("float32")
    vi = g.input.add(name="x")
    vi.type.tensor_type.elem_type = 1
    cur, val, k = "x", x.astype("float64"), [0]

    def node(op, ins, **attrs):
        k[0] += 1
        n = g.node.add(op_type=op, name=f"n{k[0]}", input=ins, output=[f"t{k[0]}"])
        for name, v in attrs.items():
            a = n.attribute.add(name=name)
            if isinstance(v, int):
                a.i, a.type = v, 2
            elif isinstance(v, str):
                a.s, a.type = v.encode(), 3
            else:
                a.ints.extend(v)
                a.type = 7
        return f"t{k[0]}"

    def init(arr):
        name = f"w{len(g.initializer)}"
        g.initializer.append(tensor(C_, name, arr))
        return name

    def i64(v):
        return init(np.array(v, dtype="int64"))

    refuse = rng.random() < 0.1
    for _ in range(rng.randint(1, 4)):
        op = rng.choice(["Transpose", "Gather", "Slice", "Pad", "Resize"])
        r = val.ndim
        if op == "Transpose":
            perm = list(range(r))
            rng.shuffle(perm)
            if rng.random() < 0.2:
                cur, val = node(op, [cur]), val.transpose()
            else:
                cur, val = node(op, [cur], perm=perm), val.transpose(perm)
        elif op == "Gather":
            ax = rng.randrange(r)
            n = val.shape[ax]
            if rng.random() < 0.3 and r > 2:
                idx = np.array(rng.randrange(-n, n), dtype="int64")   # a single position: that size goes
            else:
                idx = np.array([rng.randrange(-n, n) for _ in range(rng.randint(1, 4))], dtype="int64")
            cur = node(op, [cur, i64(idx)], axis=ax - r if rng.random() < 0.3 else ax)
            val = np.take(val, idx, ax)
        elif op == "Slice":
            ax = rng.randrange(r)
            n = val.shape[ax]
            step = rng.choice([1, 1, 2, -1, -2])
            st, en = rng.randint(-n - 1, n + 1), rng.randint(-n - 1, n + 1)
            if step < 0:
                st, en = max(st, en), min(st, en)
                if rng.random() < 0.3:
                    en = -n - 5   # past the start: to the first value
            else:
                st, en = min(st, en), max(st, en)
                if rng.random() < 0.3:
                    en = 2 ** 40   # "to the end"
            sl = [slice(None)] * r
            sl[ax] = slice(st, en, step)
            v2 = val[tuple(sl)]
            if 0 in v2.shape:
                continue
            cur = node(op, [cur, i64([st]), i64([en]), i64([ax]), i64([step])])
            val = v2
        elif op == "Pad":
            mode = rng.choice(["constant", "edge", "reflect"])
            pads = [rng.randint(0, 2) if mode != "reflect" else rng.randint(0, d - 1) for d in val.shape * 2]
            pads = [p if i % r >= 2 else 0 for i, p in enumerate(pads)]   # only the image sizes
            if mode == "constant" and rng.random() < 0.3:
                at = rng.choice([2, 3])
                if val.shape[at] > 1:
                    pads[at] = -1   # a negative pad cuts
            ins = [cur, i64(pads)]
            cv = 0.0
            if mode == "constant" and rng.random() < 0.5:
                cv = 1.5
                ins.append(init(np.array(cv, "float32")))
            cur = node(op, ins, mode=mode)
            v = val
            if min(pads) < 0:
                cut = [slice(max(0, -pads[i]), v.shape[i] - max(0, -pads[i + r])) for i in range(r)]
                v = v[tuple(cut)]
            width = [(max(0, pads[i]), max(0, pads[i + r])) for i in range(r)]
            val = np.pad(v, width, mode=mode, constant_values=cv) if mode == "constant" else np.pad(v, width, mode=mode)
        elif r == 4:
            mode = rng.choice(["nearest", "linear"])
            ct = rng.choice(["half_pixel", "pytorch_half_pixel", "asymmetric", "align_corners"])
            nm = rng.choice(["round_prefer_floor", "round_prefer_ceil", "floor", "ceil"])
            H, W = val.shape[2:]
            if rng.random() < 0.5:
                sc = [rng.choice([0.5, 1.0, 1.5, 2.0, 3.0]) for _ in range(2)]
                out = [int(math.floor(H * sc[0])), int(math.floor(W * sc[1]))]
                if min(out) < 1:
                    continue
                ins = [cur, "", init(np.array([1, 1] + sc, "float32"))]
            else:
                out = [rng.randint(1, 7), rng.randint(1, 7)]
                sc = [out[0] / H, out[1] / W]
                ins = [cur, "", "", i64(list(val.shape[:2]) + out)]
            cur = node(op, ins, mode=mode, coordinate_transformation_mode=ct, nearest_mode=nm)
            val = resize_ref(val, mode, ct, nm, out, sc)
    if rng.random() < 0.3:
        ax = rng.randrange(val.ndim)
        keep = rng.randint(0, 1)
        cur = node("ArgMax", [cur], axis=ax, keepdims=keep)
        val = np.argmax(val, ax)
        if keep:
            val = np.expand_dims(val, ax)
    if refuse:
        cur = node("Resize", [cur, "", init(np.array([1.0] * val.ndim, "float32"))], mode="cubic")
        val = None
    g.output.add(name=cur)
    path.write_bytes(m.SerializeToString())
    return x, val


def make_xformer(rng, path):
    """A random graph of quantized and transformer layers over x [B, T, D]."""
    C_ = co.classes(rng.random() < 0.5)
    nr = np.random.default_rng(rng.randint(0, 10 ** 9))
    m = C_["ModelProto"](ir_version=8)
    m.opset_import.add(domain="", version=13)
    g = m.graph
    x = (nr.standard_normal((rng.randint(1, 2), rng.randint(2, 5), rng.randint(3, 6))) * 2).astype("float32")
    vi = g.input.add(name="x")
    vi.type.tensor_type.elem_type = 1
    cur, val, k = "x", x.astype("float64"), [0]

    def node(op, ins, **attrs):
        k[0] += 1
        n = g.node.add(op_type=op, name=f"n{k[0]}", input=ins, output=[f"t{k[0]}"])
        for name, v in attrs.items():
            a = n.attribute.add(name=name)
            if isinstance(v, float):
                a.f, a.type = v, 1
            elif isinstance(v, int):
                a.i, a.type = v, 2
            elif isinstance(v, str):
                a.s, a.type = v.encode(), 3
            else:
                a.ints.extend(v)
                a.type = 7
        return f"t{k[0]}"

    def init(arr, dt=None):
        name = f"w{len(g.initializer)}"
        if dt is None:
            g.initializer.append(tensor(C_, name, arr))
        else:   # 2 uint8, 3 int8
            t = C_["TensorProto"](name=name, dims=list(arr.shape), data_type=dt)
            t.raw_data = arr.astype("u1" if dt == 2 else "i1").tobytes()
            g.initializer.append(t)
        return name

    refuse = rng.random() < 0.1
    if rng.random() < 0.6:   # the input through a quantize-dequantize pair (exact f32 inputs)
        signed = rng.random() < 0.5
        sc = np.float32(rng.choice([0.05, 0.1, 0.03125]))
        zp = rng.randint(-10, 10) if signed else rng.randint(100, 150)
        s_, z_ = init(np.array(sc, "float32")), init(np.array(zp), 3 if signed else 2)
        cur = node("DequantizeLinear", [node("QuantizeLinear", [cur, s_, z_]), s_, z_])
        lo, hi = (-128, 127) if signed else (0, 255)
        q = np.clip(np.rint(x / sc) + zp, lo, hi)
        val = ((q - zp) * sc).astype("float64")
    for _ in range(rng.randint(1, 3)):
        d = val.shape[-1]
        r = rng.random()
        if r < 0.35:   # int8 weights, a scale a column, through DequantizeLinear
            d2 = rng.randint(2, 6)
            w = nr.integers(-127, 128, (d, d2)).astype("int8")
            sc = (nr.random(d2) * 0.05 + 0.01).astype("float32")
            wdq = node("DequantizeLinear", [init(w, 3), init(sc), init(np.zeros(d2), 3)], axis=1)
            cur = node("MatMul", [cur, wdq])
            val = val @ (w.astype("float64") * sc)
        elif r < 0.6:   # attention without projections: softmax(x x^T) x
            ax = rng.choice([-1, 2, 1])
            sc_ = node("MatMul", [cur, node("Transpose", [cur], perm=[0, 2, 1])])
            p = node("Softmax", [sc_], axis=ax)
            cur = node("MatMul", [p, cur])
            s2 = val @ val.transpose(0, 2, 1)
            e = np.exp(s2 - s2.max(ax, keepdims=True))
            val = (e / e.sum(ax, keepdims=True)) @ val
        elif r < 0.8:
            gm, bt = (nr.random(d) + 0.5).astype("float32"), nr.standard_normal(d).astype("float32")
            cur = node("LayerNormalization", [cur, init(gm), init(bt)], axis=-1, epsilon=1e-5)
            mu = val.mean(-1, keepdims=True)
            val = (val - mu) / np.sqrt(((val - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * gm + bt
        else:
            if rng.random() < 0.5:
                cur, val = node("Gelu", [cur], approximate="tanh"), 0.5 * val * (1 + np.tanh(np.sqrt(2 / np.pi) * (val + 0.044715 * val ** 3)))
            else:
                cur, val = node("Pow", [cur, init(np.array(2.0, "float32"))]), val ** 2
    end = rng.choice(["ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "Shape", None])
    if end == "Shape":
        cur, val = node("Cast", [node("Shape", [cur])], to=1), np.array(val.shape, "float64")
    elif end:
        axes = sorted(rng.sample(range(3), rng.randint(1, 2)))
        keep = rng.randint(0, 1)
        if end == "ReduceSum":
            cur = node(end, [cur, init(np.array(axes, "int64"))], keepdims=keep)
        else:
            cur = node(end, [cur], axes=axes, keepdims=keep)
        f = {"ReduceMean": np.mean, "ReduceSum": np.sum, "ReduceMax": np.max, "ReduceMin": np.min}[end]
        val = f(val, tuple(axes), keepdims=bool(keep))
    if refuse:
        cur = node("Gelu", [cur])   # exact Gelu needs erf: refused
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
            x, want = (make, make_conv, make_moves, make_xformer)[k % 4](rng, tmp / f"g{k}.onnx")
            wants.append(want)
            # Nunn's numbers are written without exponents
            xs = "[" + ", ".join(np.format_float_positional(v, trim="0") for v in x.reshape(-1).tolist()) + "]"
            lines += [f'let x{k} = reshape(tensor({xs}, "f32"), {list(x.shape)})',
                      f'let r{k} = onnx.run(read("g{k}.onnx"), {{"x": x{k}}})',
                      f'if r{k}[1] != "" {{ print("refused:", r{k}[1]) }} else {{',
                      f'    for name in keys(r{k}[0]) {{',
                      f'        var vs = []',
                      f'        for v in reshape(r{k}[0][name], [r{k}[0][name].size]) {{ push(vs, text(v)) }}',
                      f'        print(r{k}[0][name].shape, "[" + join(vs, ", ") + "]")',
                      '    }',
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
            if "] [" not in line:
                bad += 1
                print(f"DIFF g{k}: {line[:300]}")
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
