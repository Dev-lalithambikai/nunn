"""
Tensors for Ganit: n-dimensional arrays of numbers with shapes checked on
every operation, storage types from f64 down to 4-bit, and the operations
AI models are built from.

The prototype uses numpy for the arithmetic. The Rust compiler will instead
emit the chip's own vector and matrix instructions (AVX, NEON, RISC-V V,
GPU/NPU kernels).
"""
import math

try:
    import numpy as np
except ImportError:  # tensors are optional; the rest of Ganit runs without numpy
    np = None

DTYPES = {"f64": "float64", "f32": "float32", "f16": "float16",
          "i64": "int64", "i32": "int32", "i8": "int8", "int": "int64"}
NAME_OF = {v: k for k, v in DTYPES.items() if k != "int"}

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
    real value = stored integer × scale."""
    __slots__ = ("a", "bits", "scale")

    def __init__(self, a, bits=None, scale=None):
        self.a, self.bits, self.scale = a, bits, scale

    @property
    def shape(self): return tuple(self.a.shape)
    @property
    def dtype(self):
        if self.bits == 4: return "i4"
        return NAME_OF.get(str(self.a.dtype), str(self.a.dtype))
    @property
    def nbytes(self):
        if self.bits:
            return math.ceil(self.a.size * self.bits / 8) + 8  # packed values + the scale
        return self.a.nbytes

    def real(self):
        """The values as ordinary numbers (undoes quantization)."""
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
    """numpy result -> Ganit value: 0-d arrays become plain numbers."""
    if isinstance(x, np.ndarray) and x.ndim > 0:
        return Tensor(x)
    v = x.item() if hasattr(x, "item") else x
    return v

def from_value(v, dtype=None):
    need_numpy()
    if isinstance(v, Tensor):
        return Tensor(v.real().astype(DTYPES[dtype]) if dtype else v.real().copy())
    def depth(x):
        return 1 + depth(x[0]) if isinstance(x, list) and x else (1 if isinstance(x, list) else 0)
    def check(x, level):
        if isinstance(x, list):
            lens = {len(y) if isinstance(y, list) else -1 for y in x}
            if len(lens) > 1:
                raise TensorError("rows of a tensor must all be the same length",
                                  "e.g. tensor([[1, 2], [3, 4]])")
            for y in x: check(y, level + 1)
        elif isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TensorError(f"a tensor can only hold numbers")
    if not isinstance(v, list):
        raise TensorError("tensor() needs a list of numbers, e.g. tensor([[1, 2], [3, 4]])")
    check(v, 0)
    if dtype is None:
        dtype = "f64"
    if dtype not in DTYPES:
        raise TensorError(f"unknown number type '{dtype}'", "use f64, f32, f16, i64, i32 or i8")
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
    if kind == "zeros": return Tensor(np.zeros(args, dtype=dt))
    if kind == "ones": return Tensor(np.ones(args, dtype=dt))
    if kind == "eye":
        if len(args) != 1: raise TensorError("eye(n) makes an n × n identity matrix")
        return Tensor(np.eye(args[0], dtype=dt))
    if kind == "rand": return Tensor(rng.standard_normal(args).astype(dt))
    raise TensorError(f"unknown tensor maker {kind}")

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
    with np.errstate(divide="raise", invalid="ignore"):
        try:
            if op == "+": return wrap(A + B)
            if op == "-": return wrap(A - B)
            if op == "*": return wrap(A * B)
            if op == "/": return wrap(A / B)
            if op == "^": return wrap(A ** B)
            if op == "%": return wrap(A % B)
        except FloatingPointError:
            raise TensorError("division by zero inside a tensor")
    raise TensorError(f"'{op}' does not work on tensors")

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
    return wrap(a.real() @ b.real())

def index(t, i):
    if isinstance(i, bool) or not isinstance(i, int):
        raise TensorError("tensor positions must be whole numbers")
    n = len(t)
    if not -n <= i < n:
        raise TensorError(f"position {i} is outside the tensor (its first size is {n})",
                          f"positions start at 0, so the last one is {n - 1}")
    return wrap(t.real()[i]) if t.scale is not None else wrap(t.a[i])

def set_index(t, i, v):
    if t.scale is not None:
        raise TensorError("a quantized tensor cannot be changed in place", "dequantize() it first")
    index(t, i)  # bounds check
    target_shape = t.shape[1:]
    vs = v.shape if isinstance(v, Tensor) else ()
    if vs != target_shape:
        raise TensorError(f"cannot put shape {shape_text(vs)} where shape {shape_text(target_shape)} goes")
    t.a[i] = as_array(v)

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
    if t.scale is not None:
        return f"{body} ({t.dtype}, scale {show_num(float(t.scale))})"
    return body

# ---- functions used by models
def reduce(name, t):
    A = t.real()
    if name == "sum": return wrap(A.sum())
    if name == "mean": return wrap(A.mean())
    if name == "max": return wrap(A.max())
    if name == "min": return wrap(A.min())
    if name == "norm": return wrap(np.sqrt((A.astype("float64") ** 2).sum()))
    if name == "argmax": return int(A.argmax())

def apply(name, t):
    A = t.real()
    if name == "sqrt":
        if (A < 0).any(): raise TensorError("square root of a negative number in a tensor")
        return wrap(np.sqrt(A))
    if name == "exp": return wrap(np.exp(A))
    if name == "log":
        if (A <= 0).any(): raise TensorError("log of zero or a negative number in a tensor")
        return wrap(np.log(A))
    if name == "abs": return wrap(np.abs(A))
    if name == "relu": return wrap(np.maximum(A, 0))
    if name == "softmax":
        e = np.exp(A - A.max(axis=-1, keepdims=True))
        return wrap(e / e.sum(axis=-1, keepdims=True))

def reshape(t, shape):
    if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) for d in shape):
        raise TensorError("reshape() needs a list of sizes, e.g. reshape(t, [2, 3])")
    if math.prod(shape) != t.a.size:
        raise TensorError(f"cannot reshape {shape_text(t.shape)} ({t.a.size} values) "
                          f"to {shape_text(shape)} ({math.prod(shape)} values)")
    return Tensor(t.real().reshape(shape).copy())

def quantize(t, bits):
    """Store as 8-bit or 4-bit integers with one scale: 4x or 8x less memory than f32."""
    if bits not in (8, 4):
        raise TensorError("quantize() supports 8 or 4 bits")
    A = t.real().astype("float32")
    top = 127 if bits == 8 else 7
    scale = float(np.abs(A).max()) / top or 1.0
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
        return Tensor(t.a.astype(DTYPES[dtype]))  # store as the declared type
    return t
