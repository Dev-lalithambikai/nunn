"""
Units and dimensions for Nunn.

Every quantity is stored in SI base units plus a dimension vector, so
`5 km + 300 m` works, `5 kg + 3 m` is an error, and `9.8 m/s² * 70 kg`
comes out in newtons.
"""
import math

# Dimension order: length, mass, time, current, temperature, amount, luminosity, data
DIM_NAMES = ["m", "kg", "s", "A", "K", "mol", "cd", "B"]
ZERO = (0,) * 8

def _d(**k):
    return tuple(k.get(n, 0) for n in ("L", "M", "T", "I", "Th", "N", "J", "D"))

L, M, T, I, TH, N, J, D = (_d(L=1), _d(M=1), _d(T=1), _d(I=1), _d(Th=1), _d(N=1), _d(J=1), _d(D=1))

def dmul(a, b): return tuple(x + y for x, y in zip(a, b))
def ddiv(a, b): return tuple(x - y for x, y in zip(a, b))
def dpow(a, n): return tuple(x * n for x in a)

SPEED, ACCEL = ddiv(L, T), ddiv(L, dpow(T, 2))
FORCE = dmul(M, ACCEL)
ENERGY, POWER = dmul(FORCE, L), ddiv(dmul(FORCE, L), T)
PRESSURE = ddiv(FORCE, dpow(L, 2))
CHARGE = dmul(I, T)
VOLTAGE = ddiv(POWER, I)
FREQ = dpow(T, -1)

# name -> (scale to SI base, dimensions)
UNITS = {
    # length
    "m": (1, L), "km": (1e3, L), "cm": (1e-2, L), "mm": (1e-3, L), "nm": (1e-9, L),
    # mass
    "kg": (1, M), "g": (1e-3, M), "mg": (1e-6, M),
    # time
    "s": (1, T), "ms": (1e-3, T), "min": (60, T), "h": (3600, T), "day": (86400, T),
    # other SI base
    "A": (1, I), "K": (1, TH), "mol": (1, N), "cd": (1, J),
    # volume
    "L": (1e-3, dpow(L, 3)), "mL": (1e-6, dpow(L, 3)),
    # derived
    "N": (1, FORCE), "J": (1, ENERGY), "kJ": (1e3, ENERGY), "Wh": (3600, ENERGY),
    "kWh": (3.6e6, ENERGY), "W": (1, POWER), "kW": (1e3, POWER), "Pa": (1, PRESSURE),
    "kPa": (1e3, PRESSURE), "Hz": (1, FREQ), "kHz": (1e3, FREQ), "MHz": (1e6, FREQ),
    "GHz": (1e9, FREQ), "C": (1, CHARGE), "V": (1, VOLTAGE),
    # data - what memory budgets and models are measured in
    "B": (1, D), "KB": (1e3, D), "MB": (1e6, D), "GB": (1e9, D), "TB": (1e12, D),
    "KiB": (2**10, D), "MiB": (2**20, D), "GiB": (2**30, D), "TiB": (2**40, D),
}

# How a result with no unit of its own is shown, for familiar dimensions
DISPLAY = {FORCE: "N", ENERGY: "J", POWER: "W", PRESSURE: "Pa", FREQ: "Hz",
           CHARGE: "C", VOLTAGE: "V", D: "B"}

# Names used in type annotations: let F: Force = ...
KINDS = {
    "Length": L, "Mass": M, "Time": T, "Current": I, "Temperature": TH, "Amount": N,
    "Speed": SPEED, "Velocity": SPEED, "Acceleration": ACCEL, "Force": FORCE,
    "Newton": FORCE, "Energy": ENERGY, "Joule": ENERGY, "Power": POWER, "Watt": POWER,
    "Pressure": PRESSURE, "Frequency": FREQ, "Charge": CHARGE, "Voltage": VOLTAGE,
    "Area": dpow(L, 2), "Volume": dpow(L, 3), "Data": D, "Dimensionless": ZERO,
}
KIND_BY_DIMS = {}
for _name, _dims in KINDS.items():
    KIND_BY_DIMS.setdefault(_dims, _name.lower())

def describe(dims):
    """A human name for a dimension, for error messages."""
    if dims == ZERO:
        return "a plain number"
    return KIND_BY_DIMS.get(dims) or base_formula(dims)

def base_formula(dims):
    sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    top, bottom = [], []
    for name, p in zip(DIM_NAMES, dims):
        if p == 0:
            continue
        part = name + (str(abs(p)).translate(sup) if abs(p) != 1 else "")
        (top if p > 0 else bottom).append(part)
    if not top and not bottom:
        return ""
    s = "·".join(top) or "1"
    if bottom:
        s += "/" + ("·".join(bottom) if len(bottom) == 1 else "(" + "·".join(bottom) + ")")
    return s

def power(a, b):
    """a ^ b. A result too large for a decimal is infinite, as in compiled code; one that is
    not a real number (a complex one in Python) is a mistake."""
    try:
        r = a ** b
    except OverflowError:
        return -math.inf if a < 0 and b % 2 == 1 else math.inf
    if isinstance(r, complex):
        raise UnitError("a negative number can only be raised to whole-number powers",
                        "the result would not be a real number")
    return r

class UnitError(Exception):
    def __init__(self, msg, hint=None):
        self.msg, self.hint = msg, hint
        super().__init__(msg)

class Quantity:
    """A number with a physical dimension. `value` is always in SI base units."""
    __slots__ = ("value", "dims", "label", "scale")

    def __init__(self, value, dims, label=None, scale=1):
        self.value, self.dims, self.label, self.scale = value, dims, label, scale

    @staticmethod
    def make(value, dims, label=None, scale=1):
        if dims == ZERO and not label:
            return value  # all units cancelled: it is a plain number again
        return Quantity(value, dims, label, scale)

    # ---- the rules of dimensional analysis
    def _same(self, other, op):
        o = other if isinstance(other, Quantity) else Quantity(other, ZERO)
        if o.dims != self.dims:
            if not isinstance(other, Quantity) and other == 0 and op in ("+", "-"):
                return Quantity(0, self.dims)  # 0 + 5 kg is fine (used by sum)
            raise UnitError(
                f"cannot {'compare' if op in '<>=' else 'use ' + repr(op) + ' on'} "
                f"{describe(self.dims)} and {describe(o.dims)}",
                "both sides must measure the same kind of thing")
        return o

    def __add__(self, o):  o = self._same(o, "+"); return Quantity(self.value + o.value, self.dims, self.label, self.scale)
    def __radd__(self, o): return self.__add__(o)
    def __sub__(self, o):  o = self._same(o, "-"); return Quantity(self.value - o.value, self.dims, self.label, self.scale)
    def __rsub__(self, o): return (-self).__add__(o)
    def __neg__(self):     return Quantity(-self.value, self.dims, self.label, self.scale)
    def __abs__(self):     return Quantity(abs(self.value), self.dims, self.label, self.scale)

    def __mul__(self, o):
        if isinstance(o, Quantity):
            return Quantity.make(self.value * o.value, dmul(self.dims, o.dims))
        return Quantity(self.value * o, self.dims, self.label, self.scale)
    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Quantity):
            return Quantity.make(self.value / o.value, ddiv(self.dims, o.dims))
        return Quantity(self.value / o, self.dims, self.label, self.scale)

    def __rtruediv__(self, o):
        return Quantity.make(o / self.value, dpow(self.dims, -1))

    def __pow__(self, n):
        if isinstance(n, Quantity):
            raise UnitError("a power must be a plain number, not a quantity with units")
        if n != int(n):
            raise UnitError("quantities with units can only be raised to whole-number powers",
                            "use sqrt() for square roots")
        return Quantity.make(power(self.value, n), dpow(self.dims, int(n)))

    def sqrt(self):
        if any(p % 2 for p in self.dims):
            raise UnitError(f"cannot take the square root of {describe(self.dims)}",
                            "every unit inside the root must have an even power, like m²")
        return Quantity.make(math.sqrt(self.value), tuple(p // 2 for p in self.dims))

    def __eq__(self, o):
        if not isinstance(o, Quantity) or o.dims != self.dims:
            return False
        return math.isclose(self.value, o.value, rel_tol=1e-12, abs_tol=1e-300)
    # quantities that are == are neither < nor > (decision 302)
    def __lt__(self, o): o = self._same(o, "<"); return self.value < o.value and self != o
    def __le__(self, o): o = self._same(o, "<"); return self.value <= o.value or self == o
    def __gt__(self, o): o = self._same(o, ">"); return self.value > o.value and self != o
    def __ge__(self, o): o = self._same(o, ">"); return self.value >= o.value or self == o
    def __hash__(self): return hash((self.value, self.dims))

    # ---- conversion and display
    def to(self, scale, dims, label):
        if dims != self.dims:
            raise UnitError(f"cannot convert {describe(self.dims)} to {describe(dims)}")
        return Quantity(self.value, dims, label, scale)

    def amount(self):
        """The number as shown, in the quantity's own unit."""
        if not self.label:
            return self.value
        a = self.value / self.scale
        if self.scale != 1 and abs(a) < 2**53:
            # 7 cm is kept as 0.07 m, and 0.07 / 0.01 is 7.000000000000001: a whole number
            # within the rounding of those two steps is the number that was meant
            whole = float(round(a))
            if abs(a - whole) <= 4.5e-16 * abs(whole):
                return whole
        return a

    def unit_text(self):
        return self.label or DISPLAY.get(self.dims) or base_formula(self.dims)

def parse_unit_atoms(atoms):
    """atoms: list of (op, name, power), op in '*', '/'. Returns (scale, dims, label)."""
    # above / below: whole numbers (cm is 1 / 100), so that the scale is rounded only once
    above, below, dims, label = 1.0, 1.0, ZERO, ""
    sup = {2: "²", 3: "³"}
    for op, name, power in atoms:
        s, d = UNITS[name]
        n, m = (s, 1.0) if s >= 1 else (1.0, float(round(1 / s)))
        if power < 0:
            n, m = m, n
        n, m, d = float(n) ** abs(power), m ** abs(power), dpow(d, power)
        if op == "/":
            above, below, dims = above * m, below * n, ddiv(dims, d)
        else:
            above, below, dims = above * n, below * m, dmul(dims, d)
        piece = name + (sup.get(power, f"^{power}") if power != 1 else "")
        label += ("" if not label else ("/" if op == "/" else "·")) + piece
    return above / below, dims, label
