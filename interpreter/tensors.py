"""
Tensors for Nunn: n-dimensional arrays of numbers with shapes checked on
every operation, storage types from f64 down to 4-bit, and the operations
AI models are built from.

The prototype uses numpy for the arithmetic. The Rust compiler will instead
emit the chip's own vector and matrix instructions (AVX, NEON, RISC-V V,
GPU/NPU kernels).
"""
import math, re

try:
    import numpy as np
    np.seterr(all="ignore")  # a decimal too large for a tensor's type is inf, as in compiled code
except ImportError:  # tensors are optional; the rest of Nunn runs without numpy
    np = None

DTYPES = {"f64": "float64", "f32": "float32", "f16": "float16",
          "i64": "int64", "i32": "int32", "i8": "int8", "int": "int64"}
NAME_OF = {v: k for k, v in DTYPES.items() if k != "int"}

def nested(text, deepest=900):
    """Whether the lists and objects of a JSON text are nested deeper than that."""
    depth = 0
    for m in re.finditer(r'"(?:[^"\\]|\\.)*(?:"|$|\\$)|[\[{]|[\]}]', text, re.S):
        c = m.group()[0]
        depth += (c in "[{") - (c in "]}")
        if depth > deepest:
            return True
    return False

class TensorError(Exception):
    def __init__(self, msg, hint=None):
        self.msg, self.hint = msg, hint
        super().__init__(msg)

def need_numpy():
    if np is None:
        raise TensorError("tensors need the numpy package in this prototype",
                          "install it with: pip install numpy")

def shape_text(shape):
    return "[" + ", ".join(str(d) for d in shape) + "]"

class Tensor:
    """`a` holds the numbers. A quantized tensor also has `bits` and `scale`:
    real value = stored integer × scale. `scale` is one number, or (quantize(t, 8,
    per_row: true)) a float32 array with one scale per row, shaped to broadcast, or
    (ternary weights read with quantize: 2, bits 2) a float32 array [rows, groups, 1]
    with one scale for each group of a row's values."""
    __slots__ = ("a", "bits", "scale")

    def __init__(self, a, bits=None, scale=None):
        self.a, self.bits, self.scale = a, bits, scale

    @property
    def shape(self): return tuple(self.a.shape)
    @property
    def dtype(self):
        if self.bits == 4: return "i4"
        if self.bits == 2: return "i2"
        return NAME_OF.get(str(self.a.dtype), str(self.a.dtype))
    @property
    def nbytes(self):
        if self.bits:
            # packed values + the scale (4 bytes a row when each row has its own)
            extra = 4 * (self.scale.size if self.bits == 2 else self.a.shape[0]) \
                if isinstance(self.scale, np.ndarray) else 8
            return math.ceil(self.a.size * self.bits / 8) + extra
        return self.a.nbytes

    def real(self):
        """The values as ordinary numbers (undoes quantization)."""
        if self.bits == 2:
            return grouped(self.a, self.scale)
        if self.scale is not None:
            return self.a.astype("float32") * self.scale
        return self.a

    def __len__(self): return self.shape[0] if self.shape else 0
    def __eq__(self, o):
        return isinstance(o, Tensor) and o.shape == self.shape and bool(np.array_equal(self.real(), o.real()))
    __hash__ = None

    def copy(self):
        return Tensor(self.a.copy(), self.bits, self.scale)

def wrap(x):
    """numpy result -> Nunn value: 0-d arrays become plain numbers."""
    if isinstance(x, np.ndarray) and x.ndim > 0:
        return Tensor(x)
    v = x.item() if hasattr(x, "item") else x
    return v

def from_value(v, dtype=None):
    need_numpy()
    if isinstance(v, Tensor):
        return Tensor(cast(v.real(), dtype) if dtype else v.real().copy())
    def depth(x):
        return 1 + depth(x[0]) if isinstance(x, list) and x else (1 if isinstance(x, list) else 0)
    def check(x, level):
        if isinstance(x, list):
            lens = {len(y) if isinstance(y, list) else -1 for y in x}
            shapes = set() if len(lens) > 1 else {check(y, level + 1) for y in x}
            if len(lens) > 1 or len(shapes) > 1:
                raise TensorError("rows of a tensor must all be the same length",
                                  "e.g. tensor([[1, 2], [3, 4]])")
            return (len(x), *shapes.pop()) if shapes else (0,)
        elif isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TensorError(f"a tensor can only hold numbers")
        return ()
    if not isinstance(v, list):
        raise TensorError("tensor() needs a list of numbers, e.g. tensor([[1, 2], [3, 4]])")
    check(v, 0)
    if dtype is None:
        dtype = "f64"
    if dtype not in DTYPES:
        raise TensorError(f"unknown number type '{dtype}'", "use f64, f32, f16, i64, i32 or i8")
    if DTYPES[dtype].startswith("int"):
        fits(_flat(v), dtype)
    return Tensor(np.array(v, dtype=DTYPES[dtype]))

def make(kind, args, rng):
    """zeros(3, 4), ones(2, 2, "f16"), eye(3), rand(2, 3)"""
    need_numpy()
    dtype = "f64"
    if args and isinstance(args[-1], str):
        dtype, args = args[-1], args[:-1]
    if dtype not in DTYPES:
        raise TensorError(f"unknown number type '{dtype}'", "use f64, f32, f16, i64, i32 or i8")
    if len(args) == 1 and isinstance(args[0], list):
        args = args[0]
    if not args or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in args):
        raise TensorError(f"{kind}() needs sizes as whole numbers, e.g. {kind}(3, 4)")
    dt = DTYPES[dtype]
    count = 1
    for d in (args if kind != "eye" else args[:1] * 2):
        count *= d
    if count > MAX_VALUES:
        raise TensorError("this tensor would be too large for memory", f"a tensor holds at most {MAX_VALUES} values")
    try:
        return _make(kind, args, dt, rng)
    except MemoryError:
        raise TensorError("this tensor would be too large for memory", "make it smaller")

MAX_VALUES = 2**34   # the most values one tensor may hold (as compiler/src/tensor.rs)

def _make(kind, args, dt, rng):
    if kind == "zeros": return Tensor(np.zeros(args, dtype=dt))
    if kind == "ones": return Tensor(np.ones(args, dtype=dt))
    if kind == "eye":
        if len(args) != 1: raise TensorError("eye(n) makes an n × n identity matrix")
        return Tensor(np.eye(args[0], dtype=dt))
    if kind == "rand": return Tensor(rng.standard_normal(args).astype(dt))
    raise TensorError(f"unknown tensor maker {kind}")

def _libm(fn, A, dtype):
    """fn on every value, worked out in f64 by the C maths library and rounded to
    dtype. numpy's own fast versions of exp, log and power give different last
    digits on different CPUs; Nunn gives the same answer on every machine."""
    def safe(x):
        try:
            return fn(x)
        except OverflowError:
            return math.inf
        except ValueError:
            return math.nan
    flat = np.array([safe(float(x)) for x in np.asarray(A).ravel()], dtype="float64")
    return flat.reshape(np.shape(A)).astype(dtype)

def _float_type(A):
    """The float type exp, log, sqrt and softmax give: A's own, and f64 for whole numbers."""
    return A.dtype if A.dtype.kind == "f" else np.dtype("float64")

def _pow(A, B):
    R = A ** B   # numpy's result type, shape and errors (0 ** -1)
    if isinstance(R, np.ndarray) and R.dtype.kind == "f":
        Ab, Bb = np.broadcast_arrays(np.asarray(A).astype(R.dtype), np.asarray(B).astype(R.dtype))
        R = _libm2(math.pow, Ab, Bb, R.dtype)
        if (np.isnan(R) & ~np.isnan(Ab) & ~np.isnan(Bb)).any():
            raise TensorError("a negative number can only be raised to whole-number powers",
                              "the result would not be a real number")
    return R

def _libm2(fn, A, B, dtype):
    def safe(x, y):
        try:
            return fn(x, y)
        except OverflowError:
            return math.inf
        except (ValueError, ZeroDivisionError):
            return math.nan
    flat = np.array([safe(float(x), float(y)) for x, y in zip(A.ravel(), B.ravel())], dtype="float64")
    return flat.reshape(A.shape).astype(dtype)

def _matmul(A, B):
    """a · b as a plain sum of products in order (no fused multiply-add, no
    reordering), so every machine gives the same answer, unlike BLAS. f16 adds in f32
    and rounds once at the end; whole numbers are added exactly, and must fit."""
    dt = np.result_type(A, B)
    if dt.kind == "i":
        R = _matmul_in(A, B, object)
        return fits(R, str(dt)).astype(dt) if isinstance(R, np.ndarray) else int(fits(R, str(dt)))
    if dt == np.float16:
        return _matmul_in(A, B, np.dtype("float32")).astype(dt)
    return _matmul_in(A, B, dt)

def _matmul_in(A, B, dt):
    A2 = (A.reshape(1, -1) if A.ndim == 1 else A).astype(dt)
    B2 = (B.reshape(-1, 1) if B.ndim == 1 else B).astype(dt)
    acc = np.zeros((A2.shape[0], B2.shape[1]), dtype=dt)
    for p in range(A2.shape[1]):
        acc = acc + A2[:, p:p + 1] * B2[p:p + 1, :]
    if A.ndim == 1 and B.ndim == 1: return acc[0, 0]
    if A.ndim == 1: return acc[0]
    if B.ndim == 1: return acc[:, 0]
    return acc

def _flat(x):
    return [z for y in x for z in _flat(y)] if isinstance(x, list) else [x]

def fits(v, dtype, what=None):
    """v, when every number in it fits in the whole-number type (a decimal is cut to a whole
    number first); a mistake that names the first one that does not."""
    dtype = DTYPES.get(dtype, dtype)
    info = np.iinfo(dtype)
    if isinstance(v, np.ndarray) and v.dtype != object:
        if v.dtype.kind == "i" and v.dtype.itemsize <= info.dtype.itemsize:
            return v
        with np.errstate(invalid="ignore"):
            # -2^63 and 2^63 are decimals; 2^63 - 1 is not
            t = np.trunc(v.astype("float64")) if v.dtype.kind == "f" else v
            bad = ~((t >= info.min) & (t < float(info.max) + 1)) if v.dtype.kind == "f" else (t < info.min) | (t > info.max)
        bad = v[bad][:1].tolist()
    else:
        xs = v.ravel().tolist() if isinstance(v, np.ndarray) else v if isinstance(v, list) else [v]
        bad = [x for x in xs if not (math.isfinite(x) and info.min <= int(x) <= info.max)][:1]
    if bad:
        x = bad[0]
        text = what or str(int(x)) if isinstance(x, int) or math.isfinite(x) and abs(x) < 1e15 else f"{x:.10g}"
        raise TensorError(f"{text} does not fit in {NAME_OF[dtype]} (it holds {info.min} to {info.max})",
                          "use a larger type, e.g. i32 or i64")
    return v

def cast(A, dtype):
    """A in another number type; numbers that a whole-number type cannot hold are mistakes."""
    if DTYPES[dtype].startswith("int"):
        fits(A, dtype)
    return A.astype(DTYPES[dtype])

def as_array(x):
    if isinstance(x, Tensor): return x.real()
    return x

def elementwise(op, a, b):
    A, B = as_array(a), as_array(b)
    sa = a.shape if isinstance(a, Tensor) else ()
    sb = b.shape if isinstance(b, Tensor) else ()
    try:
        np.broadcast_shapes(sa, sb)
    except ValueError:
        raise TensorError(f"cannot use '{op}' on shapes {shape_text(sa)} and {shape_text(sb)}",
                          "shapes must match, or one side must be a single number or a row that repeats")
    plain = [x for x in (A, B) if isinstance(x, np.ndarray)]
    if op in ("/", "%") and np.any(np.asarray(B) == 0) and all(x.size for x in plain):
        raise TensorError("division by zero inside a tensor")
    whole = plain[0].dtype if op in ("+", "-", "*", "^") and plain[0].dtype.kind == "i" else None
    if whole and all(isinstance(x, int) or isinstance(x, np.ndarray) and x.dtype.kind == "i" for x in (A, B)):
        # whole numbers are worked out exactly, and must fit in the result's type
        t = np.result_type(*[x.dtype for x in plain])
        fits([x for x in (A, B) if isinstance(x, int)], str(t))
        if op == "^" and np.any(np.asarray(B) < 0):
            raise TensorError("whole numbers in a tensor cannot be raised to a negative power",
                              'make it decimal first, e.g. tensor(t, "f64")')
        A, B = (x.astype(object) if isinstance(x, np.ndarray) else x for x in (A, B))
        R = np.asarray(A + B if op == "+" else A - B if op == "-" else A * B if op == "*" else _whole_pow(A, B, t))
        return wrap(fits(R, str(t), "the result" if op == "^" else None).astype(t))
    with np.errstate(divide="raise", invalid="ignore"):
        try:
            if op == "+": return wrap(A + B)
            if op == "-": return wrap(A - B)
            if op == "*": return wrap(A * B)
            if op == "/": return wrap(A / B)
            if op == "^": return wrap(_pow(A, B))
            if op == "%": return wrap(A % B)
        except FloatingPointError:
            raise TensorError("division by zero inside a tensor")
        except OverflowError:  # a whole number too big for the tensor's type
            t = a if isinstance(a, Tensor) else b
            if t.real().dtype.kind == "i":
                fits([a if not isinstance(a, Tensor) else b], str(t.real().dtype))
            raise TensorError("this whole number is too big for a decimal")
    raise TensorError(f"'{op}' does not work on tensors")

def _whole_pow(A, B, t):
    """A ^ B, exactly, except that one far outside the type's range is only far outside it."""
    def one(x, y):
        if abs(x) > 1 and y > 64: return 2**63 if x > 0 or y % 2 == 0 else -2**63 - 1
        return x ** y
    return np.vectorize(one, otypes=[object])(A, B) if np.size(A) and np.size(B) else np.asarray(A * B)

def matmul(a, b):
    """a · b with the inner sizes checked."""
    sa, sb = a.shape, b.shape
    if len(sa) > 2 or len(sb) > 2:
        raise TensorError("· works on vectors and matrices; use matmul over batches later")
    inner_a, inner_b = sa[-1], sb[0]
    if inner_a != inner_b:
        hint = "transpose one side with .T" if (len(sa) == 2 and sa[0] == inner_b) or \
                                               (len(sb) == 2 and sb[-1] == inner_a) else \
               "the last size on the left must equal the first size on the right"
        raise TensorError(f"cannot multiply shapes {shape_text(sa)} · {shape_text(sb)}: "
                          f"inner sizes {inner_a} and {inner_b} differ", hint)
    with np.errstate(over="ignore", invalid="ignore"):
        if a.bits == 2 and len(sa) == 2 and (sa[1] // a.scale.shape[1]) % 4 == 0:
            return wrap(ternary_matmul(a, b.real()))
        return wrap(_matmul(a.real(), b.real()))

def ternary_matmul(a, B):
    """A ternary matrix (2-bit values v = c - 1, one scale a group of g values, g a
    multiple of 4) times B, as compiler/src/tensor.rs ternary_times adds (decision 149):
    group by group in order, s = s + fold * scale, fold = ((L0 + L1) + L2) + L3, lane L_l
    the sum in order of the products v * b of the group's values l, l + 4, ... (exact:
    v is -1, 0, 1 or 2), every sum rounded to f32."""
    rows, k = a.shape
    G = a.scale.shape[1]
    g = k // G
    vec = B.ndim == 1
    B2 = (B.reshape(-1, 1) if vec else B).astype("float32")
    m = B2.shape[1]
    V = a.a.astype("float32").reshape(rows, G, g // 4, 4)
    Bv = B2.reshape(G, g // 4, 4, m)
    sc = a.scale.astype("float32").reshape(rows, G)
    s = np.zeros((rows, m), dtype="float32")
    for gi in range(G):
        acc = np.zeros((rows, 4, m), dtype="float32")
        for t in range(g // 4):
            acc = acc + V[:, gi, t, :, None] * Bv[None, gi, t, :, :]
        fold = ((acc[:, 0] + acc[:, 1]) + acc[:, 2]) + acc[:, 3]
        s = s + fold * sc[:, gi:gi + 1]
    return s[:, 0] if vec else s

def index(t, i):
    if isinstance(i, bool) or not isinstance(i, int):
        raise TensorError("tensor positions must be whole numbers")
    n = len(t)
    if not -n <= i < n:
        raise TensorError(f"position {i} is outside the tensor (its first size is {n})",
                          f"positions start at 0, so the last one is {n - 1}")
    if t.scale is None:
        return wrap(t.a[i])
    # only this row's values, as real() gives them
    if t.bits == 2:
        return wrap(grouped(t.a[i], t.scale[i]))
    scale = t.scale[i] if isinstance(t.scale, np.ndarray) else t.scale
    return wrap(t.a[i].astype("float32") * scale)

def grouped(a, scale):
    """Values a (the last size made of groups) times one scale a group (scale [..., groups, 1])."""
    g = scale.shape[-2]
    return (a.reshape(a.shape[:-1] + (g, a.shape[-1] // g)).astype("float32") * scale).reshape(a.shape)

def set_index(t, i, v):
    if not isinstance(v, (Tensor, int, float, bool)):
        index(t, i)  # a wrong position is the first mistake, as compiled code reports it
        raise TensorError("a tensor can only hold numbers")
    if t.scale is not None:
        index(t, i)  # a wrong position is the first mistake, as the checker reports it
        if t.bits == 2:   # ternary weights keep the values they were published with
            raise TensorError("a quantized tensor cannot be changed in place", "dequantize() it first")
        if not isinstance(t.scale, np.ndarray) or len(t.shape) < 2:
            raise TensorError("a quantized tensor cannot be changed in place", "dequantize() it first")
        # a row of a matrix quantized per row: that row alone is quantized again, with
        # its own scale, exactly as quantize(t, bits, per_row: true) gives it (a KV cache
        # in 8 or 4 bits is written a token at a time this way)
        index(t, i)
        target_shape = t.shape[1:]
        vs = v.shape if isinstance(v, Tensor) else ()
        if vs != target_shape:
            raise TensorError(f"cannot put shape {shape_text(vs)} where shape {shape_text(target_shape)} goes")
        row = quantize(Tensor(np.asarray(as_array(v), dtype="float32").reshape((1,) + target_shape)), t.bits, True)
        t.a[i] = row.a[0]
        t.scale = t.scale.copy()   # copies share their scales until one changes
        t.scale[i] = row.scale[0]
        return
    index(t, i)  # bounds check
    target_shape = t.shape[1:]
    vs = v.shape if isinstance(v, Tensor) else ()
    if vs != target_shape:
        raise TensorError(f"cannot put shape {shape_text(vs)} where shape {shape_text(target_shape)} goes")
    x = as_array(v)
    if t.a.dtype.kind == "i":
        fits(x, str(t.a.dtype))
    t.a[i] = x

def field(t, name):
    if name == "shape": return list(t.shape)
    if name == "rank": return len(t.shape)
    if name == "size": return int(t.a.size)
    if name == "dtype": return t.dtype
    if name == "T":
        if len(t.shape) != 2:
            raise TensorError(".T transposes a matrix (2 dimensions)",
                              f"this tensor has {len(t.shape)}; use transpose()")
        return Tensor(t.real().T.copy())
    raise TensorError(f"a tensor has no field '{name}'", "fields: shape, rank, size, dtype, T")

def show(t, show_num):
    if t.a.size > 64:
        return f"tensor<{t.dtype}, {shape_text(t.shape)}>"
    def rec(x):
        if isinstance(x, np.ndarray):
            return "[" + ", ".join(rec(y) for y in x) + "]"
        return show_num(x.item())
    body = rec(t.a)
    if isinstance(t.scale, np.ndarray):
        rows = ", ".join(show_num(float(x)) for x in t.scale.reshape(-1))
        return f"{body} ({t.dtype}, row scales [{rows}])"
    if t.scale is not None:
        return f"{body} ({t.dtype}, scale {show_num(float(t.scale))})"
    return body

# ---- functions used by models
def reduce(name, t):
    """One number from a whole tensor. Sums are added in f64 whatever the tensor's type."""
    A = t.real()
    if name in ("mean", "max", "min", "argmax") and not A.size:
        raise TensorError("this tensor is empty")
    if A.dtype.kind == "f" and name in ("sum", "mean"):
        A = A.astype("float64")
    if name == "sum":
        if A.dtype.kind == "i":
            return int(fits(sum(A.ravel().tolist()), "i64"))
        return wrap(A.sum())
    if name == "mean":      # whole numbers are added exactly: decimals lose the small ones
        return float(sum(A.ravel().tolist())) / A.size if A.dtype.kind == "i" else wrap(A.mean())
    if name == "max": return wrap(A.max())
    if name == "min": return wrap(A.min())
    if name == "norm":
        A = A.astype("float64")
        s, top = float((A * A).sum()), float(np.abs(A).max(initial=0))
        if (math.isinf(s) or s < 1e-280) and 0 < top < math.inf:   # the squares left f64's range
            A = A / top
            return top * math.sqrt(float((A * A).sum()))
        return math.sqrt(s)
    if name == "argmax": return int(A.argmax())

def apply(name, t):
    A = t.real()
    if name == "sqrt":
        if (A < 0).any(): raise TensorError("square root of a negative number in a tensor")
        return wrap(np.sqrt(A.astype(_float_type(A))))
    if name == "exp": return wrap(_libm(math.exp, A, _float_type(A)))
    if name == "log":
        if (A <= 0).any(): raise TensorError("log of zero or a negative number in a tensor")
        return wrap(_libm(math.log, A, _float_type(A)))
    if name == "abs":
        return wrap(np.abs(A)) if A.dtype.kind == "f" else elementwise("*", t, Tensor(np.where(A < 0, -1, 1).astype(A.dtype)))
    if name == "relu": return wrap(np.maximum(A, 0))
    if name == "softmax":
        if not A.size: return t.copy()
        A = A.astype(_float_type(A))
        e = _libm(math.exp, A - A.max(axis=-1, keepdims=True), A.dtype)
        return wrap(e / e.sum(axis=-1, keepdims=True))

def hadamard(t, n):
    """hadamard(t, n): each run of n values along t's last size (n a power of two) through
    the normalized Walsh-Hadamard transform, stage by stage in float32 as compiled code
    does it (pairs (x, y) -> (x + y, x - y), 1 apart, then 2, 4...), then times 1/sqrt(n)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n & (n - 1):
        raise TensorError("the block size must be a power of two, e.g. hadamard(t, 128)")
    if not t.shape or t.shape[-1] % n:
        raise TensorError(f"the last size of {shape_text(t.shape)} is not a whole number of blocks of {n}")
    a = t.real().astype("float32").reshape(-1, n).copy()
    h = 1
    while h < n:
        b = a.reshape(-1, n // (2 * h), 2, h)
        x, y = b[:, :, 0, :].copy(), b[:, :, 1, :].copy()
        b[:, :, 0, :] = x + y
        b[:, :, 1, :] = x - y
        h *= 2
    return Tensor((a * np.float32(1 / math.sqrt(n))).reshape(t.shape))

def _ints(v, n, what):
    if not isinstance(v, list) or len(v) != n or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in v):
        raise TensorError(f"{what} is a list of {n} whole numbers of at least 0")
    return v

def _window_out(size, pad, k, stride, dil):
    span = dil * (k - 1) + 1
    if stride == 0 or k == 0 or dil == 0 or size + pad < span:
        return None
    return (size + pad - span) // stride + 1

def conv(x, w, stride, pads, dil, groups):
    """conv(x, w, stride, pads, dilations, groups): ONNX's Conv without the bias, of
    x [C, H, W] by w [M, C / groups, kh, kw]; gives [M, Ho, Wo]. The products are added in
    the order channel, kernel row, kernel column, each rounded to the type, as compiled
    code does (f32 when both are f32, else f64)."""
    if not isinstance(w, Tensor):
        raise TensorError("conv() needs the weights as a tensor")
    s, p, d = _ints(stride, 2, "the stride"), _ints(pads, 4, "the pads"), _ints(dil, 2, "the dilations")
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise TensorError("groups is a whole number of at least 1")
    if len(x.shape) != 3 or len(w.shape) != 4:
        raise TensorError(f"conv() takes x [C, H, W] and w [M, C / groups, kh, kw], not {shape_text(x.shape)} and {shape_text(w.shape)}")
    C, H, W = x.shape
    M, cg, kh, kw = w.shape
    if C % groups or M % groups or cg * groups != C:
        raise TensorError(f"{groups} groups do not fit {C} channels in and {M} out with w {shape_text(w.shape)}")
    ho, wo = _window_out(H, p[0] + p[2], kh, s[0], d[0]), _window_out(W, p[1] + p[3], kw, s[1], d[1])
    if ho is None or wo is None:
        raise TensorError(f"the kernel {kh}x{kw} does not fit in {shape_text(x.shape)} with those pads, strides and dilations")
    dt = np.float32 if x.dtype == "f32" and w.dtype == "f32" else np.float64
    X, Wt = x.real().astype(dt), w.real().astype(dt)
    xp = np.zeros((C, H + p[0] + p[2], W + p[1] + p[3]), dt)
    xp[:, p[0]:p[0] + H, p[1]:p[1] + W] = X
    mg = M // groups
    out = np.zeros((M, ho, wo), dt)
    for g in range(groups):
        acc = np.zeros((mg, ho, wo), dt)
        for c in range(cg):
            for ky in range(kh):
                for kx in range(kw):
                    y0, x0 = ky * d[0], kx * d[1]
                    patch = xp[g * cg + c, y0:y0 + s[0] * (ho - 1) + 1:s[0], x0:x0 + s[1] * (wo - 1) + 1:s[1]]
                    acc = acc + Wt[g * mg:(g + 1) * mg, c, ky, kx][:, None, None] * patch[None]
        out[g * mg:(g + 1) * mg] = acc
    return wrap(out)

def pool(x, kind, kernel, stride, pads):
    """pool(x, kind, kernel, stride, pads): each window's largest value ("max"), or its
    mean over the values inside x ("avg") or over the whole window ("avg_pad"), over
    x [C, H, W]; gives [C, Ho, Wo] (f32 for f32 x, else f64)."""
    if kind not in ("max", "avg", "avg_pad"):
        raise TensorError('the kind of pool is "max", "avg" or "avg_pad"')
    k, s, p = _ints(kernel, 2, "the kernel"), _ints(stride, 2, "the stride"), _ints(pads, 4, "the pads")
    if len(x.shape) != 3:
        raise TensorError(f"pool() takes x [C, H, W], not {shape_text(x.shape)}")
    C, H, W = x.shape
    ho, wo = _window_out(H, p[0] + p[2], k[0], s[0], 1), _window_out(W, p[1] + p[3], k[1], s[1], 1)
    if ho is None or wo is None or p[0] >= k[0] or p[2] >= k[0] or p[1] >= k[1] or p[3] >= k[1]:
        raise TensorError(f"the window {k[0]}x{k[1]} does not fit in {shape_text(x.shape)} with those pads and strides "
                          "(pads must be smaller than the window)")
    dt = np.float32 if x.dtype == "f32" else np.float64
    fill = -np.inf if kind == "max" else 0
    xp = np.full((C, H + p[0] + p[2], W + p[1] + p[3]), fill, dt)
    xp[:, p[0]:p[0] + H, p[1]:p[1] + W] = x.real().astype(dt)
    inside = np.zeros(xp.shape[1:], dt)
    inside[p[0]:p[0] + H, p[1]:p[1] + W] = 1
    acc = np.full((C, ho, wo), fill, dt)
    n = np.zeros((ho, wo), dt)
    for ky in range(k[0]):
        for kx in range(k[1]):
            sl = (slice(ky, ky + s[0] * (ho - 1) + 1, s[0]), slice(kx, kx + s[1] * (wo - 1) + 1, s[1]))
            v = xp[(slice(None),) + sl]
            if kind == "max":
                acc = np.where(v > acc, v, acc)
            else:
                acc = acc + v
            n = n + (np.ones_like(n) if kind == "avg_pad" else inside[sl])
    return wrap(acc if kind == "max" else (acc / n).astype(dt))

def concat(ts, axis):
    """concat(ts, axis): the tensors of the list joined along size `axis` (f32 when every
    one is f32, else f64)."""
    if not isinstance(ts, list) or not ts or not all(isinstance(t, Tensor) for t in ts):
        raise TensorError("concat() joins a list of tensors, e.g. concat([a, b], 0)")
    rank = len(ts[0].shape)
    if isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis < rank:
        raise TensorError(f"the axis is a whole number from 0 to {rank - 1}")
    for t in ts:
        if len(t.shape) != rank or any(i != axis and t.shape[i] != ts[0].shape[i] for i in range(rank)):
            raise TensorError(f"cannot join {shape_text(ts[0].shape)} and {shape_text(t.shape)} along size {axis}")
    dt = np.float32 if all(t.dtype == "f32" for t in ts) else np.float64
    return wrap(np.concatenate([t.real().astype(dt) for t in ts], axis))

def permute(t, perm):
    """permute(t, perm): size i of the result is size perm[i] of t (ONNX's Transpose)."""
    rank = len(t.shape)
    p = _ints(perm, rank, "the order")
    if sorted(p) != list(range(rank)):
        raise TensorError(f"{p} is not an order of the {rank} sizes")
    return Tensor(np.ascontiguousarray(np.transpose(t.real(), p)))

def take(t, indices, axis):
    """take(t, indices, axis): the slices of t at those positions along size `axis`
    (ONNX's Gather with a list of positions; -1 counts from the end)."""
    rank = len(t.shape)
    if isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis < rank:
        raise TensorError(f"the axis is a whole number from 0 to {rank - 1}")
    if not isinstance(indices, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in indices):
        raise TensorError("take() needs a list of positions, e.g. take(t, [0, 2], 0)")
    size = t.shape[axis]
    for i in indices:
        if not -size <= i < size:
            raise TensorError(f"position {i} is outside size {axis} ({size})")
    return Tensor(np.ascontiguousarray(np.take(t.real(), np.array(indices, dtype=np.int64).reshape(-1), axis)))

def reshape(t, shape):
    if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) for d in shape):
        raise TensorError("reshape() needs a list of sizes, e.g. reshape(t, [2, 3])")
    if math.prod(shape) != t.a.size:
        raise TensorError(f"cannot reshape {shape_text(t.shape)} ({t.a.size} values) "
                          f"to {shape_text(shape)} ({math.prod(shape)} values)")
    return Tensor(t.real().reshape(shape).copy())

def quantize(t, bits, per_row=False):
    """Store as 8-bit or 4-bit integers with one scale: 4x or 8x less memory than f32.
    per_row: true gives each row (each t[i]) its own scale, as model weights need."""
    if bits not in (8, 4):
        raise TensorError("quantize() supports 8 or 4 bits")
    if not isinstance(per_row, bool):
        raise TensorError("per_row must be true or false")
    A = t.real().astype("float32")
    top = 127 if bits == 8 else 7
    if per_row:
        if A.ndim < 2:
            raise TensorError("per_row needs a matrix or more dimensions",
                              "a vector has one scale: quantize(v, 8)")
        rows = np.abs(A).reshape(A.shape[0], -1)
        big = rows.max(axis=1) if rows.shape[1] else np.zeros(A.shape[0], "float32")
        scale = big.astype("float64") / top
        scale[scale == 0] = 1.0
        s32 = scale.astype("float32").reshape((A.shape[0],) + (1,) * (A.ndim - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.clip(np.round(A / s32), -top - 1, top)
        return Tensor(np.nan_to_num(q, nan=0.0).astype("int8"), bits, s32)
    scale = float(np.abs(A).max(initial=0)) / top or 1.0
    q = np.clip(np.round(A / scale), -top - 1, top).astype("int8")
    return Tensor(q, bits, scale)

def dequantize(t):
    return Tensor(t.real().astype("float32")) if t.scale is not None else t.copy()

def check_shape(t, base, args):
    """Type annotations: Vector<f32, 3>, Matrix<f64, n, n>, Tensor<f16, [2, 3, 4]>."""
    if not args:
        return t
    dtype, dims = args[0], args[1:]
    if dims and dims[0] == "[":
        dims = [d for d in dims[1:] if d != "]"]
    want_rank = {"Vector": 1, "Matrix": 2}.get(base, len(dims))
    if len(t.shape) != want_rank:
        raise TensorError(f"expected a {base} with {want_rank} dimension(s) but got shape {shape_text(t.shape)}")
    names = {}
    for i, (d, actual) in enumerate(zip(dims, t.shape)):
        if d.isdigit():
            if int(d) != actual:
                raise TensorError(f"expected shape {shape_text(dims)} but got {shape_text(t.shape)}",
                                  f"dimension {i} should be {d}, not {actual}")
        elif d != "_":
            if names.setdefault(d, actual) != actual:
                raise TensorError(f"'{d}' must be the same size everywhere, but got "
                                  f"{names[d]} and {actual} in shape {shape_text(t.shape)}")
    if dtype in DTYPES and t.scale is None and t.dtype != dtype:
        return Tensor(cast(t.a, dtype))  # store as the declared type
    return t
