//! Unit and builtin tables, kept in step with interpreter/units.py and nunn.py
//! (tests/compare_frontends.py checks that they match).

pub const UNIT_NAMES: &[&str] = &["m", "km", "cm", "mm", "nm", "kg", "g", "mg", "s", "ms", "min", "h", "day", "A", "K", "mol", "cd", "L", "mL", "N", "J", "kJ", "Wh", "kWh", "W", "kW", "Pa", "kPa", "Hz", "kHz", "MHz", "GHz", "C", "V", "B", "KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "TiB"];

/// Dimensions of each unit above, in SI base order: length, mass, time, current,
/// temperature, amount, luminosity, data.
pub const UNIT_DIMS: &[[i32; 8]] = &[
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [3, 0, 0, 0, 0, 0, 0, 0],
    [3, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, -2, 0, 0, 0, 0, 0],
    [2, 1, -2, 0, 0, 0, 0, 0],
    [2, 1, -2, 0, 0, 0, 0, 0],
    [2, 1, -2, 0, 0, 0, 0, 0],
    [2, 1, -2, 0, 0, 0, 0, 0],
    [2, 1, -3, 0, 0, 0, 0, 0],
    [2, 1, -3, 0, 0, 0, 0, 0],
    [-1, 1, -2, 0, 0, 0, 0, 0],
    [-1, 1, -2, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 0],
    [2, 1, -3, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
];

/// Names used in type annotations: let F: Force = ...
pub const KINDS: &[(&str, [i32; 8])] = &[
    ("Length", [1, 0, 0, 0, 0, 0, 0, 0]),
    ("Mass", [0, 1, 0, 0, 0, 0, 0, 0]),
    ("Time", [0, 0, 1, 0, 0, 0, 0, 0]),
    ("Current", [0, 0, 0, 1, 0, 0, 0, 0]),
    ("Temperature", [0, 0, 0, 0, 1, 0, 0, 0]),
    ("Amount", [0, 0, 0, 0, 0, 1, 0, 0]),
    ("Speed", [1, 0, -1, 0, 0, 0, 0, 0]),
    ("Velocity", [1, 0, -1, 0, 0, 0, 0, 0]),
    ("Acceleration", [1, 0, -2, 0, 0, 0, 0, 0]),
    ("Force", [1, 1, -2, 0, 0, 0, 0, 0]),
    ("Newton", [1, 1, -2, 0, 0, 0, 0, 0]),
    ("Energy", [2, 1, -2, 0, 0, 0, 0, 0]),
    ("Joule", [2, 1, -2, 0, 0, 0, 0, 0]),
    ("Power", [2, 1, -3, 0, 0, 0, 0, 0]),
    ("Watt", [2, 1, -3, 0, 0, 0, 0, 0]),
    ("Pressure", [-1, 1, -2, 0, 0, 0, 0, 0]),
    ("Frequency", [0, 0, -1, 0, 0, 0, 0, 0]),
    ("Charge", [0, 0, 1, 1, 0, 0, 0, 0]),
    ("Voltage", [2, 1, -3, -1, 0, 0, 0, 0]),
    ("Area", [2, 0, 0, 0, 0, 0, 0, 0]),
    ("Volume", [3, 0, 0, 0, 0, 0, 0, 0]),
    ("Data", [0, 0, 0, 0, 0, 0, 0, 1]),
    ("Dimensionless", [0, 0, 0, 0, 0, 0, 0, 0]),
];

/// Everything the interpreter defines before a program starts, in its order.
pub const BUILTIN_NAMES: &[&str] = &["π", "pi", "τ", "e", "∞", "print", "len", "abs", "min", "max", "sum", "sqrt", "value", "unit", "sin", "cos", "tan", "log", "exp", "floor", "ceil", "round", "text", "int", "float", "type", "dot", "sizeof", "mean", "keys", "values", "has", "norm", "tensor", "zeros", "ones", "eye", "rand", "seed", "reshape", "quantize", "dequantize", "transpose", "hadamard", "conv", "pool", "concat", "permute", "take", "relu", "softmax", "argmax", "read", "write", "exists", "image", "gray", "resize", "crop", "flip", "pixels", "tone", "silence", "volume", "mix", "loudness", "samples", "trim", "chunks", "words", "tokens", "lines", "split", "join", "lower", "upper", "replace", "find", "char_kind", "code", "char", "args", "files", "folders", "delete", "sleep", "from_json", "bits", "from_bits", "store", "vectors", "search", "embed", "get", "listen", "connect", "accept", "waiting", "send", "receive", "close", "peer", "send_bytes", "receive_bytes", "clock", "threads", "bit_and", "bit_or", "bit_xor", "bit_not", "shift_left", "shift_right", "wrap_add", "wrap_mul", "file_sha512", "random_bytes", "execute", "memory_used", "power_mode", "push", "remove", "add"];

/// How many SI base units each unit above is (km = 1000 m).
pub const UNIT_SCALES: &[f64] = &[1.0, 1000.0, 0.01, 0.001, 1e-09, 1.0, 0.001, 1e-06, 1.0, 0.001, 60.0, 3600.0, 86400.0, 1.0, 1.0, 1.0, 1.0, 0.001, 1e-06, 1.0, 1.0, 1000.0, 3600.0, 3600000.0, 1.0, 1000.0, 1.0, 1000.0, 1.0, 1000.0, 1000000.0, 1000000000.0, 1.0, 1.0, 1.0, 1000.0, 1000000.0, 1000000000.0, 1000000000000.0, 1024.0, 1048576.0, 1073741824.0, 1099511627776.0];

/// How a result with no unit of its own is shown, for familiar dimensions.
pub const DISPLAY: &[([i32; 8], &str)] = &[([1, 1, -2, 0, 0, 0, 0, 0], "N"), ([2, 1, -2, 0, 0, 0, 0, 0], "J"), ([2, 1, -3, 0, 0, 0, 0, 0], "W"), ([-1, 1, -2, 0, 0, 0, 0, 0], "Pa"), ([0, 0, -1, 0, 0, 0, 0, 0], "Hz"), ([0, 0, 1, 1, 0, 0, 0, 0], "C"), ([2, 1, -3, -1, 0, 0, 0, 0], "V"), ([0, 0, 0, 0, 0, 0, 0, 1], "B")];
