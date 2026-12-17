#!/usr/bin/env python3
"""PyTorch .pth checkpoints read without running them (read("x.pth"), decision 133).

torch is not needed: files are written as torch.save writes them (a zip archive of
stored entries: archive/data.pkl, archive/data/<key>, archive/version, archive/byteorder;
data.pkl a protocol-2 pickle of an OrderedDict whose tensors are
torch._utils._rebuild_tensor_v2(storage, offset, size, stride, requires_grad, hooks),
each storage a persistent id ('storage', torch.<Type>Storage, key, 'cpu', numel)),
from stand-in torch modules, so the bytes are pickle's own. Checked in the interpreter and
`nunnc run`: every tensor of every storage type, views into a shared storage (offsets),
parameters, a scalar, numbers kept and other values left out, the _metadata a state_dict
carries (BUILD); and refused, with the same message in both and nothing run: pickles
that name os.system, builtins.eval, subprocess, a compressed entry, a non-contiguous
tensor, a storage too small, a missing storage; and the attacks of the review of 18 Dec
2026 (decision 135: nesting 3 million deep, 4.1 million opcodes, a storage made into 1000
tensors, a string taken from the memo 5000 times, 40000 and 65 sizes, 2^40 x 0 values,
100000 keys, control characters in a name), each the same message in both, within 2 GiB
and two minutes; a tensor under two names is two tensors. Then 300 mutated files:
neither ever stops with anything but its own error message, and both give the same result.

    python3 tests/compare_pth.py
"""
import collections, io, pathlib, pickle, struct, subprocess, sys, tempfile, types, zipfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"

# stand-in torch: classes and functions whose module and name are torch's, so pickle
# writes the same GLOBAL opcodes torch.save does
torch = types.ModuleType("torch")
utils = types.ModuleType("torch._utils")
torch._utils = utils
sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
TYPES = {"FloatStorage": ("<f4", "f32"), "DoubleStorage": ("<f8", "f64"), "HalfStorage": ("<f2", "f16"),
         "BFloat16Storage": ("bf16", "f32"), "LongStorage": ("<i8", "i64"), "IntStorage": ("<i4", "i32"),
         "ShortStorage": ("<i2", "i32"), "CharStorage": ("i1", "i8"), "ByteStorage": ("u1", "i32"),
         "BoolStorage": ("u1", "i32")}
for t in TYPES:
    setattr(torch, t, type(t, (), {"__module__": "torch"}))


def _rebuild_tensor_v2(*a):
    pass


def _rebuild_parameter(*a):
    pass


_rebuild_tensor_v2.__module__ = _rebuild_parameter.__module__ = "torch._utils"
utils._rebuild_tensor_v2, utils._rebuild_parameter = _rebuild_tensor_v2, _rebuild_parameter


class Storage:
    def __init__(self, kind, key, values):
        self.kind, self.key, self.values = kind, key, values


class T:
    """A tensor to save: a view of `storage` from `offset`, of `shape` (strides given or in order)."""
    def __init__(self, storage, offset, shape, stride=None, param=False):
        self.storage, self.offset, self.shape, self.param = storage, offset, tuple(shape), param
        if stride is None:
            stride, acc = [], 1
            for s in reversed(shape):
                stride.append(acc)
                acc *= s
            stride = tuple(reversed(stride))
        self.stride = tuple(stride)

    def __reduce__(self):
        r = (_rebuild_tensor_v2, (self.storage, self.offset, self.shape, self.stride, False, collections.OrderedDict()))
        if self.param:
            return (_rebuild_parameter, (Rebuilt(r), True, collections.OrderedDict()))
        return r


class Rebuilt:
    def __init__(self, r):
        self.r = r

    def __reduce__(self):
        return self.r


class StateDict(collections.OrderedDict):
    """OrderedDict with _metadata, pickled as torch.save pickles a state_dict."""
    def __reduce__(self):
        return (collections.OrderedDict, (), {"_metadata": collections.OrderedDict([("", {"version": 1})])}, None,
                iter(self.items()))


def raw_of(st):
    fmt = TYPES[st.kind][0]
    if fmt == "bf16":
        a = np.asarray(st.values, "<f4").view("<u4") >> 16
        return a.astype("<u2").tobytes()
    return np.asarray(st.values).astype(fmt).tobytes()


def save(path, sd, compress=False, extra_pickle=None):
    buf = io.BytesIO()

    class P(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, Storage):
                return ("storage", getattr(torch, obj.kind), obj.key, "cpu", len(obj.values))
            return None
    if extra_pickle is not None:
        buf.write(extra_pickle)
    else:
        P(buf, protocol=2).dump(sd)
    storages = {}

    def walk(v):
        if isinstance(v, T):
            storages[v.storage.key] = v.storage
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
    walk(sd)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        z.writestr("archive/byteorder", "little")
        for k, st in storages.items():
            z.writestr(f"archive/data/{k}", raw_of(st))
        z.writestr("archive/version", "3\n")


def expected(v):
    """What read() gives for a value: a tensor's values, dtype and shape as text."""
    if isinstance(v, T):
        fmt, dt = TYPES[v.storage.kind]
        n = int(np.prod(v.shape)) if v.shape else 1
        vals = np.asarray(v.storage.values[v.offset:v.offset + n])
        if fmt == "bf16":
            vals = (np.asarray(vals, "<f4").view("<u4") >> 16 << 16).view("<f4")
        elif fmt == "<f2":
            vals = vals.astype("<f2").astype("float64")
        elif fmt in ("<f4", "<f8"):
            vals = vals.astype(fmt)
        else:
            vals = vals.astype(fmt).astype("int64")
        return dt, list(v.shape), [float(x) for x in np.asarray(vals).ravel()]
    return v


def nunn_lines(path, runs, tmp):
    prog = tmp / "r.nn"
    prog.write_text('fn count(t: Tensor) -> int {\n    var n = 1\n    for d in t.shape { n = n * d }\n    return n\n}\n'
                    f'let m = read("{path}")\nfor k in keys(m) {{\n    let v = m[k]\n    if type(v) == "tensor" {{\n'
                    '        var out = []\n        for x in reshape(v, [count(v)]) { push(out, text(bits(float(x)))) }\n'
                    '        print(k, v.dtype, v.shape, join(out, " "))\n    } else {\n        print(k, v)\n    }\n}\n',
                    encoding="utf-8")
    return [subprocess.run(c + [str(prog)], capture_output=True, text=True, timeout=120) for c in runs]


def main():
    runs = [[sys.executable, str(ROOT / "interpreter" / "nunn.py")], [str(NUNNC), "run"]]
    rng = np.random.default_rng(3)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        shared = Storage("FloatStorage", "0", list(rng.standard_normal(24)))
        sd = StateDict()
        sd["embed.weight"] = T(shared, 0, (4, 3))
        sd["head.weight"] = T(shared, 12, (3, 4), param=True)
        for i, kind in enumerate(TYPES):
            vals = list(rng.integers(0, 2, 6)) if kind == "BoolStorage" else (
                list(rng.integers(0, 200, 6)) if kind == "ByteStorage" else (
                    list(rng.integers(-100, 100, 6)) if "Float" not in kind and "Double" not in kind and "Half" not in kind
                    else list(rng.standard_normal(6))))
            sd[f"t.{kind}"] = T(Storage(kind, str(i + 1), vals), 0, (2, 3))
        sd["scalar"] = T(Storage("FloatStorage", "20", [2.5]), 0, ())
        sd["step"] = 7
        sd["lr"] = 0.125
        sd["note"] = "left out"
        good = tmp / "good.pth"
        save(good, sd)
        outs = nunn_lines(good, runs, tmp)
        want = []
        for k, v in sd.items():
            e = expected(v)
            if isinstance(v, T) and v.shape:
                dt, shape, vals = e
                want.append(f"{k} {dt} {shape} " + " ".join(str(struct.unpack('<q', struct.pack('<d', x))[0]) for x in vals))
            elif isinstance(v, T):
                want.append(f"{k} {e[2][0]}")
            elif isinstance(v, (int, float)):
                want.append(f"{k} {v}")
        for name, o in zip(("interpreter", "nunnc run"), outs):
            got = o.stdout.splitlines()
            ok = got == want
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}: {len(want)} entries of a torch.save-style checkpoint read exactly"
                  + ("" if ok else f"\n  got: {got[:4]}\n  want: {want[:4]}\n{o.stderr[-600:]}"))

        # refused, nothing run
        marker = tmp / "PWNED"

        class Evil:
            def __init__(self, f, a):
                self.f, self.a = f, a

            def __reduce__(self):
                return (self.f, self.a)
        import os, builtins
        cases = {
            "os.system": pickle.dumps(collections.OrderedDict([("x", Evil(os.system, (f"touch {marker}",)))]), protocol=2),
            "builtins.eval": pickle.dumps(collections.OrderedDict([("x", Evil(builtins.eval, ("1",)))]), protocol=2),
            "subprocess": pickle.dumps(collections.OrderedDict([("x", Evil(subprocess.call, (["true"],)))]), protocol=2),
            "a protocol-4 os.system": pickle.dumps({"x": Evil(os.system, (f"touch {marker}",))}, protocol=4),
        }
        for label, data in cases.items():
            f = tmp / "evil.pth"
            save(f, {}, extra_pickle=data)
            outs = nunn_lines(f, runs, tmp)
            texts = [o.stdout + o.stderr for o in outs]
            ok = all("would run code" in t for t in texts) and texts[0] == texts[1] and not marker.exists()
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} a pickle naming {label} is refused, nothing run" + ("" if ok else f": {texts}"))
        others = {"a compressed entry": lambda f: save(f, sd, compress=True),
                  "a tensor not in order": lambda f: save(f, {"w": T(shared, 0, (3, 4), stride=(1, 3))}),
                  "a storage too small": lambda f: save(f, {"w": T(Storage("FloatStorage", "0", [1.0, 2.0]), 1, (2, 2))}),
                  "a missing storage": None}
        for label, make in others.items():
            f = tmp / "odd.pth"
            if make is None:
                save(f, {"w": T(Storage("FloatStorage", "9", [1.0]), 0, (1,))})
                with zipfile.ZipFile(f) as z:
                    items = [(i, z.read(i)) for i in z.namelist() if not i.endswith("data/9")]
                with zipfile.ZipFile(f, "w") as z:
                    for i, b in items:
                        z.writestr(i, b)
            else:
                make(f)
            outs = nunn_lines(f, runs, tmp)
            texts = [o.stdout + o.stderr for o in outs]
            ok = all("Error" in t and "Traceback" not in t and "panicked" not in t for t in texts) and texts[0] == texts[1]
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {label} is refused: {texts[0].splitlines()[0][:110] if texts[0] else ''}"
                  + ("" if ok else f"\n  {texts}"))

        # attacks found by the review of 18 Dec 2026 (decision 135): each must end with the
        # same message in both, quickly, within 2 GiB, without a crash
        import resource

        def limited():
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))

        def stored_zip(f, pkl, storages=()):
            with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
                z.writestr("archive/data.pkl", pkl)
                z.writestr("archive/byteorder", "little")
                for k, raw in storages:
                    z.writestr(f"archive/data/{k}", raw)

        def unicode(t):
            b = t.encode()
            return b"X" + struct.pack("<I", len(b)) + b

        def tensor_call(key, n, shape):
            # _rebuild_tensor_v2(storage key, offset 0, shape, strides in order, False, OrderedDict())
            pid = (b"(" + unicode("storage") + b"ctorch\nFloatStorage\n" + unicode(key) + unicode("cpu")
                   + b"J" + struct.pack("<i", n) + b"tQ")
            strides, acc = [], 1
            for d in reversed(shape):
                strides.append(acc)
                acc *= d
            strides.reverse()
            tup = lambda xs: b"(" + b"".join(b"J" + struct.pack("<i", x) for x in xs) + b"t"
            return (b"ctorch._utils\n_rebuild_tensor_v2\n(" + pid + b"K\x00" + tup(shape) + tup(strides)
                    + b"\x89ccollections\nOrderedDict\n)Rt" + b"R")
        mb4 = np.zeros(1 << 20, "<f4").tobytes()
        attacks = {
            "a tuple nested 3 million deep": (b"\x80\x02N" + b"\x85" * 3_000_000 + b".", ()),
            "4.1 million opcodes": (b"\x80\x02" * 4_100_000 + b"}.", ()),
            "one 4 MB storage made into 1000 tensors": (
                b"\x80\x02}q\x00" + unicode("w") + tensor_call("0", 1 << 20, [1 << 20]) + b"q\x01s"
                + b"".join(unicode(f"w{k}") + b"h\x01s" for k in range(1000)) + b".", [("0", mb4)]),
            "a 1 MB string taken from the memo 5000 times": (
                b"\x80\x02" + unicode("x" * (1 << 20)) + b"q\x00" + b"h\x00" * 5000 + b".", ()),
            "a tensor of 40000 sizes": (
                b"\x80\x02}" + unicode("w") + b"ctorch._utils\n_rebuild_tensor_v2\n((" + unicode("storage")
                + b"ctorch\nFloatStorage\n" + unicode("0") + unicode("cpu") + b"K\x01tQK\x00(" + b"J\xff\xff\xff\x7f" * 40000
                + b"t(" + b"K\x00" * 40000 + b"t\x89ccollections\nOrderedDict\n)RtRs.", [("0", b"\0" * 4)]),
            "a tensor of 65 sizes of 1": (
                b"\x80\x02}" + unicode("w") + tensor_call("0", 1, [1] * 65) + b"s.", [("0", b"\0" * 4)]),
            "a tensor of 2^40 x 0 values": (
                b"\x80\x02}" + unicode("w") + b"ctorch._utils\n_rebuild_tensor_v2\n((" + unicode("storage")
                + b"ctorch\nFloatStorage\n" + unicode("0") + unicode("cpu") + b"K\x01tQK\x00(\x8a\x06\x00\x00\x00\x00\x00\x01K\x00t"
                + b"(K\x00K\x01t\x89ccollections\nOrderedDict\n)RtRs.", [("0", b"\0" * 4)]),
            "100000 different whole-number keys": (
                b"\x80\x02}(" + b"".join(b"J" + struct.pack("<i", k) + b"N" for k in range(100000)) + b"u.", ()),
            "a name with a line break and ESC": (b"\x80\x02cos\x1b[2J\nsys\rError: forged\n.", ()),
        }
        import time as _t
        for label, (pkl, storages) in attacks.items():
            f = tmp / "attack.pth"
            stored_zip(f, pkl, storages)
            prog = tmp / "attack.nn"
            prog.write_text(f'let m = read("{f}")\nprint(len(keys(m)))\n', encoding="utf-8")
            t0 = _t.time()
            outs = [subprocess.run(c + [str(prog)], capture_output=True, text=True, timeout=300, preexec_fn=limited)
                    for c in runs]
            took = _t.time() - t0
            texts = [o.stdout + o.stderr for o in outs]
            crashed = any("Traceback" in t or "panicked" in t or "overflow" in t or o.returncode < 0 or "memory" in t.lower()
                          for t, o in zip(texts, outs))
            one_line = all(t.count("\n") <= 4 for t in texts)
            ok = not crashed and texts[0] == texts[1] and took < 120 and one_line
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {label}: {texts[0].strip().splitlines()[0][:100] if texts[0].strip() else '(nothing)'} "
                  f"({took:.1f} s for both)" + ("" if ok else f"\n  interpreter: {texts[0][-400:]!r}\n  nunnc run: {texts[1][-400:]!r}"))
        # a tensor under two names is two tensors: changing one leaves the other
        sd2 = cp_sd = collections.OrderedDict()
        one = T(Storage("FloatStorage", "0", [1.0, 2.0]), 0, (2,))
        f = tmp / "alias.pth"
        buf = io.BytesIO()

        class P2(pickle.Pickler):
            def persistent_id(self, obj):
                return ("storage", getattr(torch, obj.kind), obj.key, "cpu", len(obj.values)) if isinstance(obj, Storage) else None
        cp_sd["a"] = one
        cp_sd["b"] = one
        P2(buf, protocol=2).dump(cp_sd)
        stored_zip(f, buf.getvalue(), [("0", raw_of(one.storage))])
        prog = tmp / "alias.nn"
        prog.write_text(f'var m = read("{f}")\nvar a = m["a"]\na[0] = 5.0\nm["a"] = a\nprint(m["a"], m["b"])\n', encoding="utf-8")
        outs = [subprocess.run(c + [str(prog)], capture_output=True, text=True, timeout=120) for c in runs]
        ok = outs[0].stdout == outs[1].stdout == "[5, 2] [1, 2]\n"
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a tensor under two names is two tensors: {outs[0].stdout.strip()!r}, {outs[1].stdout.strip()!r}")

        # mutated files: only Nunn's own errors, the same in both
        base = good.read_bytes()
        found = 0
        for n in range(300):
            d = bytearray(base)
            for _ in range(rng.integers(1, 4)):
                at = int(rng.integers(0, len(d)))
                d[at] = int(rng.integers(0, 256))
            f = tmp / "m.pth"
            f.write_bytes(bytes(d))
            outs = nunn_lines(f, runs, tmp)
            texts = [o.stdout + o.stderr for o in outs]
            if any("Traceback" in t or "panicked" in t for t in texts) or texts[0] != texts[1]:
                found += 1
                if found <= 3:
                    print(f"FOUND mutation {n}:\n  interpreter: {texts[0][-300:]!r}\n  nunnc run: {texts[1][-300:]!r}")
        bad += found
        print(f"{'ok  ' if not found else 'FAIL'} 300 mutated files: {found} crashes or differences")
    print("compare_pth: " + ("all agree" if not bad else f"{bad} problems"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
