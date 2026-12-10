#!/usr/bin/env python3
"""read("model.onnx") (interpreter/weights.py and the runtime's weights.rs) against an
independent encoder: Google's protobuf library, with the ONNX messages declared here
from onnx.proto's field numbers (the onnx package itself is not needed).

Random models: opsets, metadata, inputs and outputs with typed shapes (sizes and named
sizes), nodes with attributes of every kind read (float, int, string, tensor, graph and
lists of each; with and without the type field older files leave out), initializers of
every tensor type read, stored in raw_data or in the typed fields, with the repeated
numbers packed or not (protobuf accepts both, so must Nunn). The interpreter's reader
must give exactly the values put in; `nunnc run` must print exactly what the
interpreter prints, also for read(path, sha512: h) and for broken files.

    python3 tests/compare_onnx.py [seed] [count]
"""
import pathlib, random, struct, subprocess, sys, tempfile
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "interpreter"))
import weights   # noqa: E402

F = descriptor_pb2.FieldDescriptorProto
I64, I32, FLT, DBL, STR, BYT, MSG, U64 = (F.TYPE_INT64, F.TYPE_INT32, F.TYPE_FLOAT, F.TYPE_DOUBLE, F.TYPE_STRING,
                                         F.TYPE_BYTES, F.TYPE_MESSAGE, F.TYPE_UINT64)
REP = "rep"

# onnx.proto (proto2): message -> [(field, number, type, repeated?, message type, packed?)]
SCHEMA = {
    "ModelProto": [("ir_version", 1, I64), ("opset_import", 8, MSG, REP, "OperatorSetIdProto"),
                   ("producer_name", 2, STR), ("producer_version", 3, STR), ("domain", 4, STR),
                   ("model_version", 5, I64), ("doc_string", 6, STR), ("graph", 7, MSG, None, "GraphProto"),
                   ("metadata_props", 14, MSG, REP, "StringStringEntryProto")],
    "OperatorSetIdProto": [("domain", 1, STR), ("version", 2, I64)],
    "StringStringEntryProto": [("key", 1, STR), ("value", 2, STR)],
    "GraphProto": [("node", 1, MSG, REP, "NodeProto"), ("name", 2, STR), ("initializer", 5, MSG, REP, "TensorProto"),
                   ("doc_string", 10, STR), ("input", 11, MSG, REP, "ValueInfoProto"),
                   ("output", 12, MSG, REP, "ValueInfoProto"), ("value_info", 13, MSG, REP, "ValueInfoProto")],
    "NodeProto": [("input", 1, STR, REP), ("output", 2, STR, REP), ("name", 3, STR), ("op_type", 4, STR),
                  ("domain", 7, STR), ("attribute", 5, MSG, REP, "AttributeProto"), ("doc_string", 6, STR)],
    "AttributeProto": [("name", 1, STR), ("type", 20, I32), ("f", 2, FLT), ("i", 3, I64), ("s", 4, BYT),
                       ("t", 5, MSG, None, "TensorProto"), ("g", 6, MSG, None, "GraphProto"),
                       ("floats", 7, FLT, REP), ("ints", 8, I64, REP), ("strings", 9, BYT, REP),
                       ("tensors", 10, MSG, REP, "TensorProto"), ("graphs", 11, MSG, REP, "GraphProto"),
                       ("doc_string", 13, STR)],
    "ValueInfoProto": [("name", 1, STR), ("type", 2, MSG, None, "TypeProto"), ("doc_string", 3, STR)],
    "TypeProto": [("tensor_type", 1, MSG, None, "TypeTensor"), ("denotation", 6, STR)],
    "TypeTensor": [("elem_type", 1, I32), ("shape", 2, MSG, None, "TensorShapeProto")],
    "TensorShapeProto": [("dim", 1, MSG, REP, "Dimension")],
    "Dimension": [("dim_value", 1, I64), ("dim_param", 2, STR), ("denotation", 3, STR)],
    "TensorProto": [("dims", 1, I64, REP), ("data_type", 2, I32), ("float_data", 4, FLT, REP),
                    ("int32_data", 5, I32, REP), ("int64_data", 7, I64, REP), ("name", 8, STR), ("raw_data", 9, BYT),
                    ("double_data", 10, DBL, REP), ("uint64_data", 11, U64, REP), ("doc_string", 12, STR),
                    ("external_data", 13, MSG, REP, "StringStringEntryProto"), ("data_location", 14, I32)],
}
# onnx.proto packs these; the other repeated numbers it does not
PACKED = {("TensorProto", "float_data"), ("TensorProto", "int32_data"), ("TensorProto", "int64_data"),
          ("TensorProto", "double_data"), ("TensorProto", "uint64_data")}


def classes(flip):
    """The message classes; flip: every repeated number packed the other way."""
    pkg = "onnxt" + ("f" if flip else "")
    fdp = descriptor_pb2.FileDescriptorProto(name=pkg + ".proto", package=pkg, syntax="proto2")
    for mname, fields in SCHEMA.items():
        m = fdp.message_type.add(name=mname)
        for f in fields:
            fname, num, typ = f[:3]
            rep = len(f) > 3 and f[3] == REP
            fd = m.field.add(name=fname, number=num, type=typ, label=F.LABEL_REPEATED if rep else F.LABEL_OPTIONAL)
            if typ == MSG:
                fd.type_name = f".{pkg}.{f[4]}"
            elif rep and typ not in (STR, BYT):
                fd.options.packed = ((mname, fname) in PACKED) != flip
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return {n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{pkg}.{n}")) for n in SCHEMA}


# data_type -> (numpy type of the values made, Nunn dtype read, typed field)
TYPES = {1: ("float32", "float32", "float_data"), 2: ("uint8", "int32", "int32_data"), 3: ("int8", "int8", "int32_data"),
         4: ("uint16", "int32", "int32_data"), 5: ("int16", "int32", "int32_data"), 6: ("int32", "int32", "int32_data"),
         7: ("int64", "int64", "int64_data"), 9: ("bool", "int8", "int32_data"), 10: ("float16", "float16", "int32_data"),
         11: ("float64", "float64", "double_data"), 12: ("uint32", "int64", "uint64_data"),
         13: ("uint64", "int64", "uint64_data"), 16: ("bfloat16", "float32", "int32_data")}
NAMES = {1: "float", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32", 7: "int64", 9: "bool",
         10: "float16", 11: "double", 12: "uint32", 13: "uint64", 16: "bfloat16", 8: "string"}
WORDS = ["conv", "x", "W", "தமிழ்", "lstm.0", "", "a/b:0", "logits"]


def rand_tensor(rng, C, dt=None):
    """A TensorProto and the value Nunn must read from it (a numpy array, or a number)."""
    dt = dt or rng.choice(list(TYPES))
    made, ndt, field = TYPES[dt]
    dims = [rng.randint(0, 3) if rng.random() < 0.1 else rng.randint(1, 4) for _ in range(rng.randint(0, 3))]
    n = int(np.prod(dims)) if dims else 1
    nr = np.random.default_rng(rng.randint(0, 10 ** 9))
    if dt == 16:
        bits16 = nr.integers(0, 1 << 16, n, dtype=np.uint32)
        bits16[(bits16 & 0x7F80) == 0x7F80] &= 0x3FFF   # no NaN or infinity
        want = (bits16 << 16).view("<f4").astype("float32")
        raw = bits16.astype("<u2").tobytes()
        typed = [int(x) for x in bits16]
    elif made in ("float32", "float64", "float16"):
        vals = (nr.standard_normal(n) * 10.0 ** nr.integers(-3, 4, n)).astype(made)
        want = vals
        raw = vals.astype("<" + vals.dtype.str[1:]).tobytes()
        typed = [int(x) for x in vals.view("<u2")] if made == "float16" else [float(x) for x in vals]
    elif made == "bool":
        vals = nr.integers(0, 2, n).astype("bool")
        want = vals.astype("int8")
        raw = vals.astype("u1").tobytes()
        typed = [int(x) for x in vals]
    else:
        info = np.iinfo(made)
        vals = nr.integers(info.min, info.max, n, dtype=made, endpoint=True)
        want = vals.astype(ndt)
        raw = vals.astype("<" + vals.dtype.str[1:]).tobytes()
        typed = [int(x) for x in vals]
    t = C["TensorProto"](dims=dims, data_type=dt, name=rng.choice(WORDS) + str(rng.randint(0, 99)))
    if rng.random() < 0.5:
        t.raw_data = raw
    else:
        getattr(t, field).extend(typed)
    want = want.reshape(dims).astype(ndt)
    return t, (want if dims else want.item())


def rand_graph(rng, C, depth=0):
    g = C["GraphProto"](name=rng.choice(WORDS))
    want = {"name": g.name, "inputs": [], "outputs": [], "nodes": [], "tensors": {}, "types": {}}
    for side in ("input", "output"):
        for _ in range(rng.randint(0, 2)):
            vi = getattr(g, side).add(name=rng.choice(WORDS))
            w = {"name": vi.name, "type": "", "shape": []}
            if rng.random() < 0.8:
                et = rng.choice(list(NAMES))
                vi.type.tensor_type.elem_type = et
                w["type"] = NAMES[et]
                if rng.random() < 0.8:
                    vi.type.tensor_type.shape.SetInParent()
                    for _ in range(rng.randint(0, 3)):
                        d = vi.type.tensor_type.shape.dim.add()
                        r = rng.random()
                        if r < 0.5:
                            d.dim_value = rng.randint(0, 512)
                            w["shape"].append(d.dim_value)
                        elif r < 0.8:
                            d.dim_param = rng.choice(["batch", "N", "seq", "ச"])
                            w["shape"].append(d.dim_param)
                        else:
                            w["shape"].append("?")
            want[side + "s"].append(w)
    for _ in range(rng.randint(0, 3)):
        t, v = rand_tensor(rng, C)
        g.initializer.append(t)
        want["tensors"][t.name] = v
        want["types"][t.name] = NAMES[t.data_type]
    for _ in range(rng.randint(0, 4)):
        nd = g.node.add(op_type=rng.choice(["Conv", "Relu", "MatMul", "LSTM", "Loop", "Gather"]),
                        name=rng.choice(WORDS), domain=rng.choice(["", "", "com.microsoft"]))
        nd.input.extend(rng.choice(WORDS) for _ in range(rng.randint(0, 3)))
        nd.output.extend(rng.choice(WORDS) for _ in range(rng.randint(0, 2)))
        w = {"op": nd.op_type, "name": nd.name, "domain": nd.domain, "inputs": list(nd.input),
             "outputs": list(nd.output), "attributes": {}}
        for _ in range(rng.randint(0, 4)):
            a = nd.attribute.add(name=rng.choice(["kernel_shape", "alpha", "mode", "value", "body", "pads", "x"]))
            kinds = [1, 2, 3, 4, 6, 7, 8, 9] + ([5, 10] if depth < 1 else [])
            k = rng.choice(kinds)
            if k == 1:
                a.f = rng.uniform(-5, 5)
                v = struct.unpack("<f", struct.pack("<f", a.f))[0]
            elif k == 2:
                a.i = rng.randint(-2 ** 63, 2 ** 63 - 1)
                v = a.i
            elif k == 3:
                s = rng.choice(["NOTSET", "தமிழ்", "", "constant"])
                a.s = s.encode()
                v = s
            elif k == 4:
                t, v = rand_tensor(rng, C)
                a.t.CopyFrom(t)
            elif k == 5:
                sub, v = rand_graph(rng, C, depth + 1)
                a.g.CopyFrom(sub)
            elif k == 6:
                a.floats.extend(rng.uniform(-1, 1) for _ in range(rng.randint(1, 4)))
                v = [struct.unpack("<f", struct.pack("<f", x))[0] for x in a.floats]
            elif k == 7:
                a.ints.extend(rng.randint(-9, 2 ** 40) for _ in range(rng.randint(1, 4)))
                v = list(a.ints)
            elif k == 8:
                ss = [rng.choice(["a", "b", "தமிழ்"]) for _ in range(rng.randint(1, 3))]
                a.strings.extend(s.encode() for s in ss)
                v = ss
            elif k == 9:
                pairs = [rand_tensor(rng, C) for _ in range(rng.randint(1, 2))]
                a.tensors.extend(p[0] for p in pairs)
                v = [p[1] for p in pairs]
            else:
                subs = [rand_graph(rng, C, depth + 1) for _ in range(rng.randint(1, 2))]
                a.graphs.extend(p[0] for p in subs)
                v = [p[1] for p in subs]
            # the type field, or (as some older files) none: then the field present says it
            if rng.random() < 0.8 or (k in (6, 7, 8, 9, 10) and len(a.floats) + len(a.ints) + len(a.strings) + len(a.tensors) + len(a.graphs) == 0):
                a.type = k
            w["attributes"][a.name] = v
        want["nodes"].append(w)
    return g, want


def make(rng, path):
    C = classes(rng.random() < 0.5)
    m = C["ModelProto"](ir_version=rng.randint(3, 10), producer_name=rng.choice(["pytorch", "தமிழ்", ""]))
    want = {"ir_version": m.ir_version, "producer": m.producer_name, "opsets": {}, "metadata": {}}
    for dom in rng.sample(["", "ai.onnx.ml", "com.microsoft"], rng.randint(1, 3)):
        m.opset_import.add(domain=dom, version=rng.randint(1, 21))
        want["opsets"][dom] = m.opset_import[-1].version
    for _ in range(rng.randint(0, 2)):
        e = m.metadata_props.add(key=rng.choice(["licence", "author", "x"]), value=rng.choice(["CC-BY-NC", "தமிழ்"]))
        want["metadata"][e.key] = e.value
    g, gw = rand_graph(rng, C)
    m.graph.CopyFrom(g)
    want.update(gw)
    path.write_bytes(m.SerializeToString())
    return want


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or hasattr(a, "a"):
        x = np.asarray(a.a if hasattr(a, "a") else a)
        y = np.asarray(b.a if hasattr(b, "a") else b)
        return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, float) and isinstance(b, float) and struct.pack("<d", a) == struct.pack("<d", b)
    return type(a) is type(b) and a == b


def varint(n):
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def broken(rng, good, path):
    data = good.read_bytes()
    r = rng.random()
    if r < 0.3:
        data = data[:rng.randint(1, max(1, len(data) - 1))]
    elif r < 0.6:
        data = bytearray(data)
        for _ in range(3):
            data[rng.randrange(len(data))] = rng.randrange(256)
        data = bytes(data)
    elif r < 0.7:
        data = b"\x08\x07" + bytes([0x3A, 0x80])   # a graph field longer than the file
    elif r < 0.8:
        # graphs nested 100000 deep (graph -> node -> attribute g -> graph ...): refused, no crash
        inner = b""
        for _ in range(100000):
            attr = b"\x32" + varint(len(inner)) + inner          # AttributeProto.g = 6
            node = b"\x2a" + varint(len(attr)) + attr            # NodeProto.attribute = 5
            inner = b"\x0a" + varint(len(node)) + node           # GraphProto.node = 1
        data = b"\x08\x07\x3a" + varint(len(inner)) + inner
    else:
        data = b"GGUF\x03\x00\x00\x00 not an onnx file"
    path.write_bytes(data)


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    seed = int(args[0]) if args else 1
    count = int(args[1]) if len(args) > 1 else 30
    rng = random.Random(seed)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        prog = []
        for k in range(count):
            p = tmp / f"m{k}.onnx"
            want = make(rng, p)
            got = weights.read_onnx(str(p), p.name)
            if not same(want, got):
                bad += 1
                print(f"DIFF m{k}.onnx: the interpreter's reader gives\n  {got!r}\nwant\n  {want!r}")
            prog += [f'show(read("m{k}.onnx"))']
            if k % 3 == 0:
                prog += [f'print("checked", {k}, read("m{k}.onnx", sha512: file_sha512("m{k}.onnx")) == read("m{k}.onnx"))']
        # every value printed exactly: decimals as their 64 bits, tensors with their dtype
        prog = ['fn exact(v) -> text {',
                '    if type(v) == "f64" { return "f" + text(bits(v)) }',
                '    if type(v) == "list" {',
                '        var out = []',
                '        for x in v { push(out, exact(x)) }',
                '        return "[" + join(out, ", ") + "]"',
                '    }',
                '    if type(v) == "map" {',
                '        var out = []',
                '        for k in keys(v) { push(out, exact(k) + ": " + exact(v[k])) }',
                '        return "{" + join(out, ", ") + "}"',
                '    }',
                '    if type(v) == "tensor" {',
                '        var out = [text(v.shape), v.dtype]',
                '        for x in reshape(v, [v.size]) { push(out, exact(x)) }',
                '        return "<" + join(out, " ") + ">"',
                '    }',
                '    return type(v) + ":" + text(v)',
                '}',
                'fn show(v) { print(exact(v)) }'] + prog
        (tmp / "check.nn").write_text("\n".join(prog) + "\n", encoding="utf-8")
        progs = ["check.nn"]
        for k in range(max(4, count // 3)):
            p = tmp / f"b{k}.onnx"
            broken(rng, tmp / f"m{k}.onnx", p)
            (tmp / f"b{k}.nn").write_text(f'print(read("b{k}.onnx"))\n', encoding="utf-8")
            (tmp / f"c{k}.nn").write_text(f'print(read("b{k}.onnx", sha512: file_sha512("b{k}.onnx")))\n', encoding="utf-8")
            (tmp / f"d{k}.nn").write_text(f'print(read("b{k}.onnx", sha512: file_sha512("m0.onnx")))\n', encoding="utf-8")
            progs += [f"b{k}.nn", f"c{k}.nn", f"d{k}.nn"]
        for prog_name in progs:
            outs = []
            for cmd in ([sys.executable, str(ROOT / "interpreter" / "nunn.py")], [str(NUNNC), "run"]):
                r = subprocess.run(cmd + [prog_name], cwd=tmp, capture_output=True, text=True, timeout=600)
                outs.append(r.stdout + r.stderr)
            if outs[0] != outs[1]:
                bad += 1
                a, b = outs[0].splitlines(), outs[1].splitlines()
                i = next((i for i, (x, y) in enumerate(zip(a + [""], b + [""])) if x != y), 0)
                print(f"DIFF {prog_name}: nunnc run prints otherwise from line {i + 1}:\n  interpreter: {a[i:i + 1]}\n"
                      f"  nunnc run:   {b[i:i + 1]}")
            elif prog_name == "check.nn" and ("Error" in outs[0] or not outs[0].strip()):
                bad += 1
                print("the check program failed:\n" + outs[0][-2000:])
        print(f"{count} ONNX models and {max(4, count // 3)} broken files: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
