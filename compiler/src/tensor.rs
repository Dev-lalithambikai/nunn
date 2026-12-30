//! Tensors for compiled Nunn programs: n-dimensional arrays of numbers with
//! numpy's number types and rules. The interpreter (interpreter/tensors.py) uses
//! numpy; this follows it exactly (same results, same printing, same messages):
//! type promotion, f32 and f16 arithmetic, wrapping whole numbers, pairwise
//! summation, broadcasting, 8-bit and 4-bit quantization.

use crate::runtime::{show, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// A tensor mistake: message and hint (TensorError).
pub type TErr = (String, Option<String>);
pub type TRes<T> = Result<T, TErr>;

fn terr<T>(msg: impl Into<String>) -> TRes<T> {
    Err((msg.into(), None))
}
fn terr_h<T>(msg: impl Into<String>, hint: impl Into<String>) -> TRes<T> {
    Err((msg.into(), Some(hint.into())))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F64,
    F32,
    F16,
    I64,
    I32,
    I8,
}
use DType::*;

impl DType {
    /// DTYPES: the number types a tensor can store ("int" is i64).
    pub fn parse(s: &str) -> Option<DType> {
        Some(match s {
            "f64" => F64,
            "f32" => F32,
            "f16" => F16,
            "i64" | "int" => I64,
            "i32" => I32,
            "i8" => I8,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            F64 => "f64",
            F32 => "f32",
            F16 => "f16",
            I64 => "i64",
            I32 => "i32",
            I8 => "i8",
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, F64 | F32 | F16)
    }
    fn size(self) -> usize {
        match self {
            F64 | I64 => 8,
            F32 | I32 => 4,
            F16 => 2,
            I8 => 1,
        }
    }
    /// The float type sqrt, exp, log and softmax give: its own, and f64 for whole numbers.
    fn float_of(self) -> DType {
        if self.is_float() { self } else { F64 }
    }
    fn rank(self) -> u8 {
        match self {
            F16 | I8 => 1,
            F32 | I32 => 2,
            F64 | I64 => 3,
        }
    }
}

/// numpy's type promotion for two arrays.
fn promote(a: DType, b: DType) -> DType {
    match (a.is_float(), b.is_float()) {
        (true, true) | (false, false) => if a.rank() >= b.rank() { a } else { b },
        _ => {
            let (f, i) = if a.is_float() { (a, b) } else { (b, a) };
            let need = match i {
                I8 => F16,
                _ => F64,
            };
            if f.rank() >= need.rank() { f } else { need }
        }
    }
}

/// The nearest f16 value (round half to even), as numpy's casts give it.
fn f16_round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return f64::INFINITY.copysign(x);
    }
    let q = if a < 2f64.powi(-14) {
        2f64.powi(-24)
    } else {
        let e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        2f64.powi(e - 10)
    };
    ((a / q).round_ties_even() * q).copysign(x)
}

/// A float rounded to a tensor number type.
pub fn round_to(dt: DType, x: f64) -> f64 {
    round_f(dt, x)
}

/// numpy's pairwise sum in f64.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    pairwise(a, false)
}

/// numpy's pairwise sum of f32 values, added in f32.
pub fn pairwise_f32(a: &[f64]) -> f32 {
    pairwise(a, true) as f32
}

/// A float rounded to a float type.
fn round_f(dt: DType, x: f64) -> f64 {
    match dt {
        F32 => x as f32 as f64,
        F16 => f16_round(x),
        _ => x,
    }
}

/// A whole number wrapped to a whole-number type's width.
fn wrap_i(dt: DType, x: i64) -> i64 {
    match dt {
        I32 => x as i32 as i64,
        I8 => x as i8 as i64,
        _ => x,
    }
}

/// A float cast to a whole-number type (C's cast: toward zero).
fn float_to_int(dt: DType, x: f64) -> i64 {
    if !x.is_finite() {
        return wrap_i(dt, i64::MIN);
    }
    wrap_i(dt, x.trunc() as i64)
}

fn no_fit<T>(dt: DType, x: impl std::fmt::Display) -> TRes<T> {
    let (lo, hi) = match dt {
        I8 => (i8::MIN as i64, i8::MAX as i64),
        I32 => (i32::MIN as i64, i32::MAX as i64),
        _ => (i64::MIN, i64::MAX),
    };
    terr_h(format!("{} does not fit in {} (it holds {} to {})", x, dt.name(), lo, hi),
           "use a larger type, e.g. i32 or i64")
}

/// x, when it fits in the whole-number type; otherwise a mistake (decision 300).
fn fits(dt: DType, x: i128) -> TRes<i64> {
    match i64::try_from(x) {
        Ok(v) if dt.is_float() || wrap_i(dt, v) == v => Ok(v),
        _ if dt.is_float() => Ok(0),
        _ => no_fit(dt, x),
    }
}

/// Whether a number can go into a tensor of type dt: a decimal going into whole numbers is
/// cut to a whole number first.
fn check_num(dt: DType, x: Num) -> TRes<()> {
    match x {
        _ if dt.is_float() => Ok(()),
        Num::I(i) => fits(dt, i as i128).map(|_| ()),
        Num::F(f) => {
            let t = f.trunc();
            if t >= -9223372036854775808.0 && t < 9223372036854775808.0 && wrap_i(dt, t as i64) == t as i64 {
                return Ok(());
            }
            no_fit(dt, show(&Value::Float(t)))
        }
    }
}

/// One element.
#[derive(Clone, Copy, Debug)]
enum Num {
    I(i64),
    F(f64),
}
impl Num {
    fn f(self) -> f64 {
        match self {
            Num::I(i) => i as f64,
            Num::F(f) => f,
        }
    }
    fn value(self) -> Value {
        match self {
            Num::I(i) => Value::Int(i),
            Num::F(f) => Value::Float(f),
        }
    }
}

/// A tensor's values, each number type in its own width: a weight takes 4 bytes as f32,
/// 1 byte as i8 (quantized), not 8. f16 values are kept in f32 (every f16 is an f32).
#[derive(Clone, Debug)]
pub enum Data {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    /// 4-bit values (a tensor quantized to 4 bits), two to a byte: value k is the low
    /// half of byte k / 2 when k is even, the high half when odd, from -8 to 7.
    I4(Vec<u8>),
    /// 2-bit codes (ternary weights, Bonsai's Q2_0 layout), four to a byte: value k is
    /// bits 2*(k%4) of byte k / 4, code c meaning c - 1 (from -1 to 2).
    I2(Vec<u8>),
}

/// Value k of packed 2-bit storage.
#[inline(always)]
fn two(v: &[u8], k: usize) -> i8 {
    ((v[k >> 2] >> (2 * (k & 3))) & 3) as i8 - 1
}

/// 2-bit values (each from -1 to 2) packed four to a byte.
pub fn pack2(vals: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len().div_ceil(4)];
    for (k, v) in vals.iter().enumerate() {
        out[k >> 2] |= (((*v + 1) as u8) & 3) << (2 * (k & 3));
    }
    out
}

/// Value k of packed 4-bit storage.
#[inline(always)]
fn nib(v: &[u8], k: usize) -> i8 {
    let b = v[k >> 1];
    let n = if k & 1 == 0 { b << 4 } else { b & 0xf0 };
    (n as i8) >> 4
}

/// 4-bit values (each from -8 to 7) packed two to a byte.
fn pack4(vals: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len().div_ceil(2)];
    for (k, v) in vals.iter().enumerate() {
        let n = (*v as u8) & 0x0f;
        out[k >> 1] |= if k & 1 == 0 { n } else { n << 4 };
    }
    out
}

/// 4-bit values first..first + len of packed storage, into `buf`: whole bytes at a time.
fn unpack4(q: &[u8], first: usize, len: usize, buf: &mut Vec<i8>) {
    buf.clear();
    buf.resize(len, 0);
    let (end, mut k, mut at) = (first + len, first, 0);
    if k & 1 == 1 && k < end {
        buf[0] = nib(q, k);
        k += 1;
        at = 1;
    }
    let pairs = (end - k) / 2;
    for (j, b) in q[k / 2..k / 2 + pairs].iter().enumerate() {
        buf[at + 2 * j] = ((b << 4) as i8) >> 4;
        buf[at + 2 * j + 1] = (*b as i8) >> 4;
    }
    k += 2 * pairs;
    if k < end {
        buf[len - 1] = nib(q, k);
    }
}

/// A quantized tensor's stored integers, without copying them: 8-bit values as they
/// are, or 4-bit values packed two to a byte (from nibble `offset` on).
enum QSrc<'a> {
    B8(std::cell::Ref<'a, [i8]>),
    B4(std::cell::Ref<'a, [u8]>, usize),
    B2(std::cell::Ref<'a, [u8]>, usize),
}

impl QSrc<'_> {
    /// The same values as plain slices, which several threads can read at once.
    fn view(&self) -> QView<'_> {
        match self {
            QSrc::B8(q) => QView::B8(q),
            QSrc::B4(q, o) => QView::B4(q, *o),
            QSrc::B2(q, o) => QView::B2(q, *o),
        }
    }
    #[inline(always)]
    fn at(&self, i: usize) -> i8 {
        self.view().at(i)
    }
}

/// QSrc's values borrowed as plain slices.
#[derive(Clone, Copy)]
enum QView<'a> {
    B8(&'a [i8]),
    B4(&'a [u8], usize),
    B2(&'a [u8], usize),
}

impl<'a> QView<'a> {
    #[inline(always)]
    fn at(&self, i: usize) -> i8 {
        match self {
            QView::B8(q) => q[i],
            QView::B4(q, o) => nib(q, o + i),
            QView::B2(q, o) => two(q, o + i),
        }
    }
    /// Values start..start + len as packed bytes, when they are 4-bit values that fill
    /// whole bytes (two values each, the first in the low half).
    #[inline(always)]
    fn packed(&self, start: usize, len: usize) -> Option<&'a [u8]> {
        match *self {
            QView::B4(q, o) if (o + start) % 2 == 0 && len % 2 == 0 => Some(&q[(o + start) / 2..(o + start + len) / 2]),
            _ => None,
        }
    }
    /// Values start..start + len: the 8-bit values themselves, or 4-bit values unpacked
    /// into `buf`.
    #[inline(always)]
    fn row<'b>(&self, start: usize, len: usize, buf: &'b mut Vec<i8>) -> &'b [i8]
    where
        'a: 'b,
    {
        match *self {
            QView::B8(q) => &q[start..start + len],
            QView::B4(q, o) => {
                unpack4(q, o + start, len, buf);
                &buf[..]
            }
            QView::B2(q, o) => {
                buf.clear();
                buf.extend((o + start..o + start + len).map(|k| two(q, k)));
                &buf[..]
            }
        }
    }
}

/// A tensor. A quantized one stores i8 values with `bits` (8 or 4) and `scale`:
/// real value = stored integer × scale. With `quantize(t, 8, per_row: true)` each row
/// (each t[i]) has its own f32 scale in `rows`, and `scale` only marks it quantized.
///
/// t[i] is a view, as in numpy: it shares its parent's storage (`store`, from
/// `offset`), so `t[i][j] = x` changes t. Binding a view to a name copies it.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    store: Rc<RefCell<Data>>,
    offset: usize,
    pub bits: Option<u8>,
    pub scale: Option<f64>,
    pub rows: Option<Rc<Vec<f32>>>,
}

pub fn shape_text(shape: &[usize]) -> String {
    format!("[{}]", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))
}

impl Tensor {
    fn new(dtype: DType, shape: Vec<usize>, vals: Vec<Num>) -> Tensor {
        let int = |v: Num| match v {
            Num::I(i) => wrap_i(dtype, i),
            Num::F(f) => float_to_int(dtype, f),
        };
        let data = match dtype {
            F64 => Data::F64(vals.into_iter().map(|v| v.f()).collect()),
            F32 | F16 => Data::F32(vals.into_iter().map(|v| round_f(dtype, v.f()) as f32).collect()),
            I64 => Data::I64(vals.into_iter().map(int).collect()),
            I32 => Data::I32(vals.into_iter().map(|v| int(v) as i32).collect()),
            I8 => Data::I8(vals.into_iter().map(|v| int(v) as i8).collect()),
        };
        Tensor { dtype, shape, store: Rc::new(RefCell::new(data)), offset: 0, bits: None, scale: None, rows: None }
    }
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    fn get(&self, i: usize) -> Num {
        let k = self.offset + i;
        match &*self.store.borrow() {
            Data::F64(v) => Num::F(v[k]),
            Data::F32(v) => Num::F(v[k] as f64),
            Data::I64(v) => Num::I(v[k]),
            Data::I32(v) => Num::I(v[k] as i64),
            Data::I8(v) => Num::I(v[k] as i64),
            Data::I4(v) => Num::I(nib(v, k) as i64),
            Data::I2(v) => Num::I(two(v, k) as i64),
        }
    }
    /// A tensor straight from its storage (the values already of dtype's width).
    pub fn from_data(dtype: DType, shape: Vec<usize>, data: Data) -> Tensor {
        Tensor { dtype, shape, store: Rc::new(RefCell::new(data)), offset: 0, bits: None, scale: None, rows: None }
    }
    /// A tensor of the given float type made from values.
    pub fn from_floats(dtype: DType, shape: Vec<usize>, vals: Vec<f64>) -> Tensor {
        Tensor::new(dtype, shape, vals.into_iter().map(Num::F).collect())
    }
    /// The stored values as whole numbers (a whole-number tensor's own values).
    pub fn ints(&self) -> Vec<i64> {
        (0..self.size()).map(|i| match self.get(i) { Num::I(v) => v, Num::F(f) => f as i64 }).collect()
    }
    /// A copy that shares nothing (value semantics on binding).
    pub fn copy(&self) -> Tensor {
        let (a, b) = (self.offset, self.offset + self.size());
        let data = match &*self.store.borrow() {
            Data::F64(v) => Data::F64(v[a..b].to_vec()),
            Data::F32(v) => Data::F32(v[a..b].to_vec()),
            Data::I64(v) => Data::I64(v[a..b].to_vec()),
            Data::I32(v) => Data::I32(v[a..b].to_vec()),
            Data::I8(v) => Data::I8(v[a..b].to_vec()),
            Data::I4(v) => Data::I4(pack4(&(a..b).map(|k| nib(v, k)).collect::<Vec<_>>())),
            Data::I2(v) => Data::I2(pack2(&(a..b).map(|k| two(v, k)).collect::<Vec<_>>())),
        };
        let mut t = Tensor::from_data(self.dtype, self.shape.clone(), data);
        t.bits = self.bits;
        t.scale = self.scale;
        t.rows = self.rows.clone();
        t
    }
    fn nums(&self) -> Vec<Num> {
        (0..self.size()).map(|i| self.get(i)).collect()
    }
    /// The values of an f32 tensor, or of one rounded to f32, without going through f64.
    fn floats32(&self) -> Vec<f32> {
        if let (None, None, Data::F32(v)) = (self.scale, &self.rows, &*self.store.borrow()) {
            return v[self.offset..self.offset + self.size()].to_vec();
        }
        self.real().floats().into_iter().map(|v| v as f32).collect()
    }
    pub fn floats(&self) -> Vec<f64> {
        (0..self.size()).map(|i| self.get(i).f()).collect()
    }
    pub fn nbytes(&self) -> usize {
        match self.bits {
            Some(b) => (self.size() * b as usize).div_ceil(8)
                + self.rows.as_ref().map(|r| 4 * r.len()).unwrap_or(8),
            None => self.size() * self.dtype.size(),
        }
    }
    /// The number type of real(): a quantized tensor's values are f32.
    fn dtype_after_real(&self) -> DType {
        if self.scale.is_some() { F32 } else { self.dtype }
    }
    pub fn dtype_name(&self) -> &'static str {
        match self.bits {
            Some(4) => "i4",
            Some(2) => "i2",
            _ => self.dtype.name(),
        }
    }
    /// The values as ordinary numbers (undoes quantization).
    pub fn real(&self) -> Tensor {
        if let Some(rows) = &self.rows {
            let per = (self.size() / rows.len().max(1)).max(1);
            let vals = self.nums().into_iter().enumerate()
                .map(|(i, v)| Num::F((v.f() as f32 * rows[i / per]) as f64)).collect();
            return Tensor::new(F32, self.shape.clone(), vals);
        }
        match self.scale {
            Some(s) => {
                let s = s as f32;
                let vals = self.nums().into_iter().map(|v| Num::F((v.f() as f32 * s) as f64)).collect();
                Tensor::new(F32, self.shape.clone(), vals)
            }
            None => self.copy(),
        }
    }
    fn astype(&self, dt: DType) -> Tensor {
        Tensor::new(dt, self.shape.clone(), self.nums())
    }
    /// astype, when every number can be held in dt.
    fn cast(&self, dt: DType) -> TRes<Tensor> {
        if !dt.is_float() {
            self.nums().into_iter().try_for_each(|x| check_num(dt, x))?;
        }
        Ok(self.astype(dt))
    }
    /// The tensor's rows: what t[i] is for each i (a quantized tensor's real values).
    fn row(&self, i: usize) -> Value {
        let inner: Vec<usize> = self.shape[1..].to_vec();
        let n: usize = inner.iter().product();
        if let Some(s) = self.scale {
            // only this row's values, as real() gives them (an embedding table is read
            // one row a token)
            // one scale a row, or (2-bit ternary weights) one a group of `per` values
            let per = match &self.rows {
                Some(rows) => (self.size() / rows.len().max(1)).max(1),
                None => usize::MAX,
            };
            let sc = |k: usize| match &self.rows {
                Some(rows) => rows[k / per],
                None => s as f32,
            };
            let vals = (i * n..(i + 1) * n).map(|k| Num::F((self.get(k).f() as f32 * sc(k)) as f64)).collect();
            return wrap(Tensor::new(F32, inner, vals));
        }
        wrap(Tensor { dtype: self.dtype, shape: inner, store: self.store.clone(), offset: self.offset + i * n,
                      bits: None, scale: None, rows: None })
    }
}

/// A tensor's values as dt (a float type) for reading: its own storage when it already
/// holds dt, otherwise a converted copy.
enum Floats<'a> {
    Shared(std::cell::Ref<'a, [f64]>),
    Own(Vec<f64>),
}

impl std::ops::Deref for Floats<'_> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        match self {
            Floats::Shared(r) => r,
            Floats::Own(v) => v,
        }
    }
}

fn floats_as(t: &Tensor, dt: DType) -> Floats<'_> {
    if t.scale.is_none() && t.dtype == dt {
        let (from, to) = (t.offset, t.offset + t.size());
        if let Ok(r) = std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
            Data::F64(v) => Some(&v[from..to]),
            _ => None,
        }) {
            return Floats::Shared(r);
        }
    }
    let r = t.real();
    Floats::Own((0..r.size()).map(|i| round_f(dt, r.get(i).f())).collect())
}

/// Where an f32 product reads its values: an f32 tensor's own storage, a quantized
/// tensor's i8 values times its scale (as real() would give them, without the copy), or
/// a converted copy.
enum F32Src<'a> {
    Shared(std::cell::Ref<'a, [f32]>),
    Quant(QSrc<'a>, f32),
    /// stored integers with one scale per row of `cols` values
    QuantRows(QSrc<'a>, Rc<Vec<f32>>, usize),
    Own(Vec<f32>),
}

impl F32Src<'_> {
    #[inline(always)]
    fn at(&self, i: usize) -> f32 {
        match self {
            F32Src::Shared(v) => v[i],
            F32Src::Quant(q, s) => q.at(i) as f32 * *s,
            F32Src::QuantRows(q, r, cols) => q.at(i) as f32 * r[i / *cols],
            F32Src::Own(v) => v[i],
        }
    }
}

fn f32_src(t: &Tensor) -> F32Src<'_> {
    let (from, to) = (t.offset, t.offset + t.size());
    match t.scale {
        None if matches!(t.dtype, F32 | F16) => {
            if let Ok(r) = std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                Data::F32(v) => Some(&v[from..to]),
                _ => None,
            }) {
                return F32Src::Shared(r);
            }
        }
        Some(s) => {
            let q = if let Ok(r) = std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                Data::I8(v) => Some(&v[from..to]),
                _ => None,
            }) {
                Some(QSrc::B8(r))
            } else if let Ok(r) = std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                Data::I4(v) => Some(&v[..]),
                _ => None,
            }) {
                Some(QSrc::B4(r, from))
            } else if let Ok(r) = std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                Data::I2(v) => Some(&v[..]),
                _ => None,
            }) {
                Some(QSrc::B2(r, from))
            } else {
                None
            };
            if let Some(r) = q {
                return match &t.rows {
                    Some(rows) if !rows.is_empty() => {
                        let cols = (t.size() / rows.len()).max(1);
                        F32Src::QuantRows(r, rows.clone(), cols)
                    }
                    _ => F32Src::Quant(r, s as f32),
                };
            }
        }
        _ => {}
    }
    let r = t.real();
    F32Src::Own((0..r.size()).map(|i| r.get(i).f() as f32).collect())
}

/// numpy result -> Nunn value: 0-d arrays become plain numbers.
pub fn wrap(t: Tensor) -> Value {
    if t.shape.is_empty() {
        return t.get(0).value();
    }
    Value::Tensor(Rc::new(RefCell::new(t)))
}

fn num_of(v: &Value) -> Option<Num> {
    match v {
        Value::Int(i) => Some(Num::I(*i)),
        Value::Float(f) => Some(Num::F(*f)),
        _ => None,
    }
}

// ------------------------------------------------------------------ making tensors

/// tensor(list) / tensor(list, "f32") / tensor(t, "f16")
pub fn from_value(v: &Value, dtype: Option<&Value>) -> TRes<Tensor> {
    let unknown = |d: &Value| -> TErr {
        (format!("unknown number type '{}'", show(d)), Some("use f64, f32, f16, i64, i32 or i8".into()))
    };
    let parse = |d: &Value| match d {
        Value::Text(s) => DType::parse(s),
        _ => None,
    };
    if let Value::Tensor(t) = v {
        let r = t.borrow().real();
        return Ok(match dtype {
            Some(d) => r.cast(parse(d).ok_or_else(|| unknown(d))?)?,
            None => r,
        });
    }
    let Value::List(items) = v else {
        return terr("tensor() needs a list of numbers, e.g. tensor([[1, 2], [3, 4]])");
    };
    // the list's sizes; items of other sizes (or deeper) are a mistake
    fn check(x: &Value) -> TRes<Vec<usize>> {
        match x {
            Value::List(l) => {
                let l = l.borrow();
                let mut lens: Vec<i64> = l.iter().map(|y| match y {
                    Value::List(z) => z.borrow().len() as i64,
                    _ => -1,
                }).collect();
                lens.sort();
                lens.dedup();
                let ragged = || terr_h("rows of a tensor must all be the same length", "e.g. tensor([[1, 2], [3, 4]])");
                if lens.len() > 1 {
                    return ragged();
                }
                let shapes: Vec<Vec<usize>> = l.iter().map(check).collect::<TRes<_>>()?;
                if shapes.windows(2).any(|w| w[0] != w[1]) {
                    return ragged();
                }
                let mut shape = vec![l.len()];
                shape.extend(shapes.first().into_iter().flatten());
                Ok(shape)
            }
            Value::Int(_) | Value::Float(_) => Ok(vec![]),
            _ => terr("a tensor can only hold numbers"),
        }
    }
    check(v)?;
    let dt = match dtype {
        None => F64,
        Some(d) => parse(d).ok_or_else(|| unknown(d))?,
    };
    let mut shape = vec![];
    let mut cur = v.clone();
    loop {
        let Value::List(l) = cur else { break };
        let n = l.borrow().len();
        shape.push(n);
        if n == 0 {
            break;
        }
        let first = l.borrow()[0].clone();
        cur = first;
    }
    let mut vals = vec![];
    fn flat(x: &Value, out: &mut Vec<Num>) {
        match x {
            Value::List(l) => l.borrow().iter().for_each(|y| flat(y, out)),
            v => out.extend(num_of(v)),
        }
    }
    let _ = items;
    flat(v, &mut vals);
    for x in &vals {
        check_num(dt, *x)?;
    }
    Ok(Tensor::new(dt, shape, vals))
}

/// zeros(3, 4), ones(2, 2, "f16"), eye(3), rand(2, 3)
pub fn make(kind: &str, args: &[Value]) -> TRes<Tensor> {
    let mut args: Vec<Value> = args.to_vec();
    let mut dt = F64;
    if let Some(Value::Text(s)) = args.last() {
        let s = s.to_string();
        args.pop();
        dt = DType::parse(&s).ok_or_else(|| -> TErr {
            (format!("unknown number type '{}'", s), Some("use f64, f32, f16, i64, i32 or i8".into()))
        })?;
    }
    if args.len() == 1 {
        if let Value::List(l) = &args[0] {
            let items = l.borrow().to_vec();
            args = items;
        }
    }
    let mut dims = vec![];
    for a in &args {
        match a {
            Value::Int(i) if *i >= 0 => dims.push(*i as usize),
            _ => dims.clear(),
        }
        if dims.is_empty() {
            break;
        }
    }
    if args.is_empty() || dims.len() != args.len() {
        return terr(format!("{}() needs sizes as whole numbers, e.g. {}(3, 4)", kind, kind));
    }
    // the most values one tensor may hold, as interpreter/tensors.py; a size the machine
    // cannot hold is a mistake rather than a crash
    // u64, not usize: 2^34 does not fit a 32-bit usize (armv7 and i686 builds)
    const MAX_VALUES: u64 = 1 << 34;
    let count = if kind == "eye" && dims.len() == 1 { dims[0].checked_mul(dims[0]) } else {
        dims.iter().try_fold(1usize, |a, d| a.checked_mul(*d))
    };
    let too_big = || terr_h("this tensor would be too large for memory", format!("a tensor holds at most {} values", MAX_VALUES));
    match count {
        Some(c) if c as u64 <= MAX_VALUES => {
            let mut probe: Vec<Num> = Vec::new();
            if probe.try_reserve_exact(c).is_err() {
                return terr_h("this tensor would be too large for memory", "make it smaller");
            }
        }
        _ => return too_big(),
    }
    let n: usize = dims.iter().product();
    Ok(match kind {
        "zeros" => Tensor::new(dt, dims, vec![Num::I(0); n]),
        "ones" => Tensor::new(dt, dims, vec![Num::I(1); n]),
        "rand" => Tensor::new(dt, dims, crate::ziggurat::normals(n).into_iter().map(Num::F).collect()),
        _ => {
            if dims.len() != 1 {
                return terr("eye(n) makes an n × n identity matrix");
            }
            let k = dims[0];
            Tensor::new(dt, vec![k, k], (0..k * k).map(|i| Num::I((i / k == i % k) as i64)).collect())
        }
    })
}

// ------------------------------------------------------------------ arithmetic

fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
        let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
        out[i] = if x == y || y == 1 { x } else if x == 1 { y } else { return None };
    }
    Some(out)
}

/// Flat positions in a tensor of shape `s` for each position of the broadcast `out`.
fn positions(s: &[usize], out: &[usize]) -> Vec<usize> {
    let total: usize = out.iter().product();
    let off = out.len() - s.len();
    let mut strides = vec![0; out.len()];
    let mut acc = 1;
    for i in (0..s.len()).rev() {
        strides[i + off] = if s[i] == 1 { 0 } else { acc };
        acc *= s[i];
    }
    let mut res = Vec::with_capacity(total);
    let mut idx = vec![0usize; out.len()];
    for _ in 0..total {
        res.push(idx.iter().zip(&strides).map(|(i, s)| i * s).sum());
        for d in (0..out.len()).rev() {
            idx[d] += 1;
            if idx[d] < out[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    res
}

/// Python's % on floats (numpy's remainder): the result takes the divisor's sign.
fn py_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if b == 0.0 {
        return m;
    }
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0f64.copysign(b)
    }
}
fn py_mod32(a: f32, b: f32) -> f32 {
    let m = a % b;
    if b == 0.0 {
        return m;
    }
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0f32.copysign(b)
    }
}

fn float_op(op: &str, dt: DType, x: f64, y: f64) -> TRes<f64> {
    let zero_div = || terr("division by zero inside a tensor");
    if y == 0.0 && (op == "/" || op == "%") {
        return zero_div();
    }
    if op == "^" {
        // worked out in f64 by the C library, then rounded: the same on every machine
        let r = x.powf(y);
        if r.is_nan() && !x.is_nan() && !y.is_nan() {
            return terr_h("a negative number can only be raised to whole-number powers",
                          "the result would not be a real number");
        }
        return Ok(round_f(dt, r));
    }
    if dt == F64 {
        return Ok(match op {
            "+" => x + y,
            "-" => x - y,
            "*" => x * y,
            "/" => x / y,
            _ => py_mod(x, y),
        });
    }
    let (a, b) = (x as f32, y as f32);
    let r = match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => a / b,
        _ => py_mod32(a, b),
    };
    Ok(round_f(dt, r as f64))
}

/// Whole numbers, worked out exactly: a result that does not fit in dt is a mistake.
fn int_op(op: &str, dt: DType, x: i64, y: i64) -> TRes<i64> {
    let (a, b) = (x as i128, y as i128);
    fits(dt, match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "%" => {
            if y == 0 {
                return terr("division by zero inside a tensor");
            }
            let m = x.wrapping_rem(y);
            (if m != 0 && ((m < 0) != (y < 0)) { m + y } else { m }) as i128
        }
        _ => {
            // beyond +-1, a power of 64 or more is past every type
            let e = if x.abs_diff(0) > 1 { y.min(64) as u32 } else { (y % 2) as u32 + 2 * (y > 1) as u32 };
            match a.checked_pow(e) {
                Some(r) if fits(dt, r).is_ok() => r,
                _ => return no_fit(dt, "the result"),
            }
        }
    })
}

/// One side of a quick elementwise operation: a float tensor's own values, or a number.
enum Side<'a> {
    F64(std::cell::Ref<'a, [f64]>, Vec<usize>),
    F32(std::cell::Ref<'a, [f32]>, Vec<usize>),
    Num(Num),
}

fn quick_side<'a>(r: &'a Option<std::cell::Ref<'_, Tensor>>, v: &Value, dt: DType) -> Option<Side<'a>> {
    match r {
        Some(t) => {
            if t.scale.is_some() || t.rows.is_some() || t.dtype != dt {
                return None;
            }
            let (from, to) = (t.offset, t.offset + t.size());
            let shape = t.shape.clone();
            if dt == F64 {
                std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                    Data::F64(v) => Some(&v[from..to]),
                    _ => None,
                }).ok().map(|r| Side::F64(r, shape))
            } else {
                std::cell::Ref::filter_map(t.store.borrow(), |d| match d {
                    Data::F32(v) => Some(&v[from..to]),
                    _ => None,
                }).ok().map(|r| Side::F32(r, shape))
            }
        }
        None => num_of(v).map(Side::Num),
    }
}

/// elementwise() for + - * / when every tensor side is plain (not quantized) f64, or
/// every one plain f32: the same results, read straight from the storage instead of
/// value by value (decision 121: training and inference spend their time here).
fn quick_elementwise(op: &str, a: &Value, b: &Value) -> Option<TRes<Value>> {
    if !matches!(op, "+" | "-" | "*" | "/") {
        return None;
    }
    let ra = match a { Value::Tensor(t) => Some(t.borrow()), _ => None };
    let rb = match b { Value::Tensor(t) => Some(t.borrow()), _ => None };
    let dt = match (&ra, &rb) {
        (Some(x), Some(y)) if x.dtype == y.dtype => x.dtype,
        (Some(x), None) | (None, Some(x)) => x.dtype,
        _ => return None,
    };
    if dt != F64 && dt != F32 {
        return None;
    }
    let (sa, sb) = (quick_side(&ra, a, dt)?, quick_side(&rb, b, dt)?);
    let shape_of = |s: &Side| match s {
        Side::F64(_, sh) | Side::F32(_, sh) => sh.clone(),
        Side::Num(_) => vec![],
    };
    let (sha, shb) = (shape_of(&sa), shape_of(&sb));
    let out = broadcast(&sha, &shb)?;
    let total: usize = out.iter().product();
    // where each side's value k comes from: None when it is read in order
    let place = |sh: &[usize], s: &Side| -> Option<Vec<usize>> {
        if matches!(s, Side::Num(_)) || sh == &out[..] { None } else { Some(positions(sh, &out)) }
    };
    let (pa, pb) = (place(&sha, &sa), place(&shb, &sb));
    macro_rules! run {
        ($t:ty, $variant:ident, $wrap:ident) => {{
            let get = |s: &Side, p: &Option<Vec<usize>>, k: usize| -> $t {
                match s {
                    Side::$variant(v, _) => match p { Some(p) => v[p[k]], None => v[k] },
                    Side::Num(n) => n.f() as $t,
                    _ => unreachable!(),
                }
            };
            let mut vals: Vec<$t> = Vec::with_capacity(total);
            for k in 0..total {
                let (x, y) = (get(&sa, &pa, k), get(&sb, &pb, k));
                vals.push(match op {
                    "+" => x + y,
                    "-" => x - y,
                    "*" => x * y,
                    _ => {
                        if y == 0.0 {
                            return Some(terr("division by zero inside a tensor"));
                        }
                        x / y
                    }
                });
            }
            Data::$wrap(vals)
        }};
    }
    let data = if dt == F64 { run!(f64, F64, F64) } else { run!(f32, F32, F32) };
    Some(Ok(wrap(Tensor::from_data(dt, out, data))))
}

/// a (op) b where at least one side is a tensor and the other a tensor or a number.
pub fn elementwise(op: &str, a: &Value, b: &Value) -> TRes<Value> {
    if let Some(r) = quick_elementwise(op, a, b) {
        return r;
    }
    let side = |v: &Value| -> (Option<Tensor>, Option<Num>) {
        match v {
            Value::Tensor(t) => (Some(t.borrow().real()), None),
            other => (None, num_of(other)),
        }
    };
    let (ta, na) = side(a);
    let (tb, nb) = side(b);
    let sa = ta.as_ref().map(|t| t.shape.clone()).unwrap_or_default();
    let sb = tb.as_ref().map(|t| t.shape.clone()).unwrap_or_default();
    let Some(out) = broadcast(&sa, &sb) else {
        return terr_h(format!("cannot use '{}' on shapes {} and {}", op, shape_text(&sa), shape_text(&sb)),
                      "shapes must match, or one side must be a single number or a row that repeats");
    };
    // numpy 2: a plain number takes the tensor's type, unless a decimal meets whole numbers
    let ty = |t: &Option<Tensor>, n: &Option<Num>, other: &Option<Tensor>| -> DType {
        match (t, n) {
            (Some(t), _) => t.dtype,
            (None, Some(Num::F(_))) => {
                let o = other.as_ref().unwrap().dtype;
                if o.is_float() { o } else { F64 }
            }
            (None, _) => other.as_ref().unwrap().dtype,
        }
    };
    let (da, db) = (ty(&ta, &na, &tb), ty(&tb, &nb, &ta));
    for (n, t) in [(&na, &tb), (&nb, &ta)] {
        if let (Some(Num::I(i)), Some(t)) = (n, t) {
            check_num(t.dtype, Num::I(*i))?;
        }
    }
    let mut dt = promote(da, db);
    if op == "/" && !dt.is_float() {
        dt = F64;
    }
    let pa = ta.as_ref().map(|t| positions(&t.shape, &out));
    let pb = tb.as_ref().map(|t| positions(&t.shape, &out));
    let total: usize = out.iter().product();
    let at = |t: &Option<Tensor>, n: &Option<Num>, p: &Option<Vec<usize>>, k: usize| -> Num {
        match (t, p) {
            (Some(t), Some(p)) => t.get(p[k]),
            _ => n.unwrap(),
        }
    };
    if op == "^" {
        // these come before a value that does not fit or is not a real number, wherever they stand
        for k in 0..total {
            let (x, y) = (at(&ta, &na, &pa, k), at(&tb, &nb, &pb, k));
            if y.f() < 0.0 && !dt.is_float() {
                return terr_h("whole numbers in a tensor cannot be raised to a negative power",
                              "make it decimal first, e.g. tensor(t, \"f64\")");
            }
            if x.f() == 0.0 && y.f() < 0.0 {
                return terr("division by zero inside a tensor");
            }
        }
    }
    let mut vals = Vec::with_capacity(total);
    for k in 0..total {
        let (x, y) = (at(&ta, &na, &pa, k), at(&tb, &nb, &pb, k));
        if dt.is_float() {
            // each side is first brought to the result type, as numpy's loops do
            let (fx, fy) = (round_f(dt, x.f()), round_f(dt, y.f()));
            vals.push(Num::F(float_op(op, dt, fx, fy)?));
        } else {
            let (Num::I(ix), Num::I(iy)) = (x, y) else { unreachable!() };
            vals.push(Num::I(int_op(op, dt, wrap_i(dt, ix), wrap_i(dt, iy))?));
        }
    }
    Ok(wrap(Tensor::new(dt, out, vals)))
}

/// -t
pub fn negate(t: &Tensor) -> TRes<Value> {
    let r = t.real();
    let vals: TRes<Vec<Num>> = r.nums().into_iter().map(|v| Ok(match v {
        Num::I(i) => Num::I(fits(r.dtype, -(i as i128))?),
        Num::F(f) => Num::F(-f),
    })).collect();
    Ok(wrap(Tensor::new(r.dtype, r.shape.clone(), vals?)))
}


/// R rows (each k values) times columns j0..j0+M of b ([k, m], row-major): their R x M
/// sums side by side, so that each addition need not wait for the one before it; every
/// sum still adds its products over p in order, so each result is the same to the last
/// bit however many rows and columns a product has (one alone included: speculative
/// decoding and batches rely on that). out holds the R rows' results, m to a row.
fn block<const R: usize, const M: usize>(rs: &[&[f32]], b: &[f32], m: usize, j0: usize, out: &mut [f32]) {
    let rs: [&[f32]; R] = std::array::from_fn(|r| rs[r]);
    let k = rs[0].len();
    let mut s = [[0f32; M]; R];
    for p in 0..k {
        let bp: &[f32; M] = b[p * m + j0..p * m + j0 + M].try_into().unwrap();
        for r in 0..R {
            let w = rs[r][p];
            for j in 0..M {
                s[r][j] = s[r][j] + w * bp[j];
            }
        }
    }
    for r in 0..R {
        out[r * m + j0..r * m + j0 + M].copy_from_slice(&s[r]);
    }
}

/// How many rows go side by side for a product with m columns (at most 16 sums in
/// flight; measured best): 8 for 2 columns, 4 for 3 or 4, 2 for 5 to 8, and four rows at a
/// time in blocks of 8 columns for wider products (in_strips keeps b in the cache; without
/// it more rows were slower than one).
fn rows_for(m: usize) -> usize {
    match m {
        2 => 8,
        3 | 4 => 4,
        5..=8 => 2,
        _ => 4,
    }
}

/// Rows rs times all m columns of b, into out (m to a row): up to 8 columns in one block,
/// wider products in blocks of 8 columns.
fn rows_times(rs: &[&[f32]], b: &[f32], m: usize, out: &mut [f32]) {
    macro_rules! go {
        ($j0:expr, $w:expr; $(($r:literal, $c:literal)),*) => {
            match (rs.len(), $w) {
                $(($r, $c) => block::<$r, $c>(rs, b, m, $j0, out),)*
                _ => unreachable!(),
            }
        };
    }
    let mut j0 = 0;
    while j0 < m {
        let w = (m - j0).min(8);
        go!(j0, w; (8, 2), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8),
            (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8));
        j0 += w;
    }
}

/// How many threads a large product may use: NUNN_THREADS if set, else every core.
/// Each result is worked out by one thread exactly as by one alone, so the number of
/// threads never changes a result.
pub fn threads() -> usize {
    use std::sync::atomic::Ordering;
    let n = THREADS.load(Ordering::Relaxed);
    if n > 0 {
        return n;
    }
    let n = match std::env::var("NUNN_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.max(1),
        None => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    };
    THREADS.store(n, Ordering::Relaxed);
    n
}

/// threads(n): from now on, large products use n threads.
pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The result rows 0..n of a product, `f(lo, hi)` giving rows lo..hi: split among the
/// threads when there is enough work (`work` multiply-adds per row), in order.
fn par_rows<T: Send, F>(n: usize, work: usize, f: F) -> Vec<T>
where
    F: Fn(usize, usize) -> Vec<T> + Sync,
{
    let t = threads().min(n / 4).max(1);
    if t == 1 || n * work < (1 << 18) {
        return f(0, n);
    }
    let chunk = n.div_ceil(t).div_ceil(4) * 4;
    std::thread::scope(|sc| {
        let f = &f;
        let parts: Vec<_> = (0..n).step_by(chunk).map(|lo| sc.spawn(move || f(lo, (lo + chunk).min(n)))).collect();
        parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Rows lo..hi of W · x for W quantized per row (k values a row, `rows` its scales), or
/// with one scale for each group of g values (g divides k; g = k: one a row).
fn quant_times_vector(q: QView, rows: &[f32], k: usize, g: usize, rb: &[f32], lo: usize, hi: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(hi - lo);
    if let QView::B2(_, _) = q {
        if g % 4 == 0 && k % g == 0 {
            return ternary_times(q, rows, k, g, rb, 1, lo, hi);
        }
    }
    if let QView::B2(bytes, o) = q {
        if g % 4 == 0 && k % g == 0 && o % 4 == 0 {
            // 2-bit codes straight from their bytes: per group, code c's value (c - 1) ×
            // scale from a table of four (the same products real() makes)
            let (nb, gb) = (k / 4, g / 4);
            let row_bytes = |i: usize| &bytes[(o + i * k) / 4..(o + i * k) / 4 + nb];
            let table = |sc: f32| [-1.0f32 * sc, 0.0 * sc, 1.0 * sc, 2.0 * sc];
            let mut i = lo;
            // R rows at a time with their sums interleaved value by value (each row's
            // sum still in order), so the additions of different rows overlap
            const R: usize = 8;
            while i + R <= hi {
                let mut s = [0f32; R];
                let rbs: [&[u8]; R] = std::array::from_fn(|r| row_bytes(i + r));
                for gi in 0..k / g {
                    let t: [[f32; 4]; R] = std::array::from_fn(|r| table(rows[(i + r) * (k / g) + gi]));
                    let x = &rb[gi * g..(gi + 1) * g];
                    let base = gi * gb;
                    for j in 0..gb {
                        let c: [u8; R] = std::array::from_fn(|r| rbs[r][base + j]);
                        for v in 0..4 {
                            let xv = x[4 * j + v];
                            for r in 0..R {
                                s[r] = s[r] + t[r][((c[r] >> (2 * v)) & 3) as usize] * xv;
                            }
                        }
                    }
                }
                out.extend_from_slice(&s);
                i += R;
            }
            while i < hi {
                let n = (hi - i).min(4);
                let mut s = [0f32; 4];
                for gi in 0..k / g {
                    for r in 0..n {
                        let t = table(rows[(i + r) * (k / g) + gi]);
                        let b = &row_bytes(i + r)[gi * gb..(gi + 1) * gb];
                        let x = &rb[gi * g..(gi + 1) * g];
                        let mut acc = s[r];
                        for (j, c) in b.iter().enumerate() {
                            acc = acc + t[(c & 3) as usize] * x[4 * j];
                            acc = acc + t[((c >> 2) & 3) as usize] * x[4 * j + 1];
                            acc = acc + t[((c >> 4) & 3) as usize] * x[4 * j + 2];
                            acc = acc + t[(c >> 6) as usize] * x[4 * j + 3];
                        }
                        s[r] = acc;
                    }
                }
                out.extend_from_slice(&s[..n]);
                i += n;
            }
            return out;
        }
    }
    if g != k {
        let mut buf = Vec::with_capacity(k);
        for i in lo..hi {
            let row = q.row(i * k, k, &mut buf);
            let mut s = 0.0f32;
            for (gi, (vals, xs)) in row.chunks_exact(g).zip(rb[..k].chunks_exact(g)).enumerate() {
                let sc = rows[i * (k / g) + gi];
                for (v, x) in vals.iter().zip(xs) {
                    s = s + (*v as f32 * sc) * x;
                }
            }
            out.push(s);
        }
        return out;
    }
    // (four rows at a time, as for f32, measured slower for 8-bit rows)
    let mut buf = Vec::with_capacity(k);
    let mut i = lo;
    // 4-bit rows that fill whole bytes: four rows' sums side by side (each still in
    // order), which hides the time each addition waits for the last
    while k % 2 == 0 && i + 4 <= hi && q.packed(i * k, 4 * k).is_some() {
        let (b0, b1) = (q.packed(i * k, k).unwrap(), q.packed((i + 1) * k, k).unwrap());
        let (b2, b3) = (q.packed((i + 2) * k, k).unwrap(), q.packed((i + 3) * k, k).unwrap());
        let sc = [rows[i], rows[i + 1], rows[i + 2], rows[i + 3]];
        let mut s = [0f32; 4];
        let x = &rb[..k];
        for j in 0..k / 2 {
            let (x0, x1) = (x[2 * j], x[2 * j + 1]);
            for (r, b) in [b0[j], b1[j], b2[j], b3[j]].iter().enumerate() {
                s[r] = s[r] + ((((b << 4) as i8) >> 4) as f32 * sc[r]) * x0;
                s[r] = s[r] + (((*b as i8) >> 4) as f32 * sc[r]) * x1;
            }
        }
        out.extend_from_slice(&s);
        i += 4;
    }
    for i in i..hi {
        let sc = rows[i];
        let mut s = 0.0f32;
        if let Some(bytes) = q.packed(i * k, k) {
            // 4-bit values straight from their bytes, still in order
            for (b, x) in bytes.iter().zip(rb[..k].chunks_exact(2)) {
                s = s + ((((b << 4) as i8) >> 4) as f32 * sc) * x[0];
                s = s + (((*b as i8) >> 4) as f32 * sc) * x[1];
            }
        } else {
            let row = q.row(i * k, k, &mut buf);
            for p in 0..k {
                s = s + (row[p] as f32 * sc) * rb[p];
            }
        }
        out.push(s);
    }
    out
}

/// SIMD for the products a model's decoding spends its time in (decision 148): four rows
/// in four lanes, a lane a row, so each row's sum is still 0 + w0·x0 + w1·x1 + ... in
/// order, each product and each sum rounded on its own (no fused multiply-add): the same
/// bits as the scalar loops. Four rows' next four values are loaded and transposed in
/// registers, so the lanes read along their rows. SSE2 (every x86-64) and NEON (every
/// ARM64); elsewhere ON is false and the scalar loops run.
mod simd {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub const ON: bool = true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub const ON: bool = false;

    /// The four rows' sums with x going on from `init` (0 + ... for a fresh sum), each
    /// value first times its row's scale when `scaled`.
    #[cfg(target_arch = "x86_64")]
    pub fn dot4(init: [f32; 4], r: [&[f32]; 4], x: &[f32], sc: [f32; 4], scaled: bool) -> [f32; 4] {
        use std::arch::x86_64::*;
        let k = x.len();
        let mut out = [0f32; 4];
        let mut p = 0;
        unsafe {
            let mut s = _mm_loadu_ps(init.as_ptr());
            let scv = _mm_loadu_ps(sc.as_ptr());
            while p + 4 <= k {
                let a0 = _mm_loadu_ps(r[0].as_ptr().add(p));
                let a1 = _mm_loadu_ps(r[1].as_ptr().add(p));
                let a2 = _mm_loadu_ps(r[2].as_ptr().add(p));
                let a3 = _mm_loadu_ps(r[3].as_ptr().add(p));
                let (t0, t1) = (_mm_unpacklo_ps(a0, a1), _mm_unpacklo_ps(a2, a3));
                let (t2, t3) = (_mm_unpackhi_ps(a0, a1), _mm_unpackhi_ps(a2, a3));
                let c = [_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)];
                for (j, cj) in c.iter().enumerate() {
                    let w = if scaled { _mm_mul_ps(*cj, scv) } else { *cj };
                    s = _mm_add_ps(s, _mm_mul_ps(w, _mm_set1_ps(x[p + j])));
                }
                p += 4;
            }
            _mm_storeu_ps(out.as_mut_ptr(), s);
        }
        tail(out, r, x, sc, scaled, p)
    }

    #[cfg(target_arch = "aarch64")]
    pub fn dot4(init: [f32; 4], r: [&[f32]; 4], x: &[f32], sc: [f32; 4], scaled: bool) -> [f32; 4] {
        use std::arch::aarch64::*;
        let k = x.len();
        let mut out = [0f32; 4];
        let mut p = 0;
        unsafe {
            let mut s = vld1q_f32(init.as_ptr());
            let scv = vld1q_f32(sc.as_ptr());
            while p + 4 <= k {
                let a0 = vld1q_f32(r[0].as_ptr().add(p));
                let a1 = vld1q_f32(r[1].as_ptr().add(p));
                let a2 = vld1q_f32(r[2].as_ptr().add(p));
                let a3 = vld1q_f32(r[3].as_ptr().add(p));
                // 4 x 4 transpose: zip pairs of rows, then pairs of 64-bit halves
                let t0 = vreinterpretq_f64_f32(vzip1q_f32(a0, a1)); // a0_0 a1_0 a0_1 a1_1
                let t1 = vreinterpretq_f64_f32(vzip1q_f32(a2, a3)); // a2_0 a3_0 a2_1 a3_1
                let t2 = vreinterpretq_f64_f32(vzip2q_f32(a0, a1)); // a0_2 a1_2 a0_3 a1_3
                let t3 = vreinterpretq_f64_f32(vzip2q_f32(a2, a3)); // a2_2 a3_2 a2_3 a3_3
                let c = [
                    vreinterpretq_f32_f64(vzip1q_f64(t0, t1)),
                    vreinterpretq_f32_f64(vzip2q_f64(t0, t1)),
                    vreinterpretq_f32_f64(vzip1q_f64(t2, t3)),
                    vreinterpretq_f32_f64(vzip2q_f64(t2, t3)),
                ];
                for (j, cj) in c.iter().enumerate() {
                    let w = if scaled { vmulq_f32(*cj, scv) } else { *cj };
                    s = vaddq_f32(s, vmulq_f32(w, vdupq_n_f32(x[p + j])));
                }
                p += 4;
            }
            vst1q_f32(out.as_mut_ptr(), s);
        }
        tail(out, r, x, sc, scaled, p)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn dot4(init: [f32; 4], r: [&[f32]; 4], x: &[f32], sc: [f32; 4], scaled: bool) -> [f32; 4] {
        tail(init, r, x, sc, scaled, 0)
    }

    /// The values from p on, one at a time, as the scalar loops add them.
    fn tail(mut out: [f32; 4], r: [&[f32]; 4], x: &[f32], sc: [f32; 4], scaled: bool, p: usize) -> [f32; 4] {
        for q in p..x.len() {
            for l in 0..4 {
                let w = if scaled { r[l][q] * sc[l] } else { r[l][q] };
                out[l] = out[l] + w * x[q];
            }
        }
        out
    }

    /// Each byte's four 2-bit codes as the values c - 1, as f32 (decision 149).
    fn code_table() -> &'static [[f32; 4]; 256] {
        static T: std::sync::OnceLock<[[f32; 4]; 256]> = std::sync::OnceLock::new();
        T.get_or_init(|| std::array::from_fn(|b| std::array::from_fn(|v| ((b >> (2 * v)) & 3) as f32 - 1.0)))
    }

    /// Four rows' folds over one group (ternary_times): lane l of a row adds the
    /// products of its values l, l + 4, ... with x in order, then ((L0 + L1) + L2) + L3.
    #[cfg(target_arch = "x86_64")]
    pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
        use std::arch::x86_64::*;
        let t = code_table();
        let mut out = [0f32; 4];
        unsafe {
            let mut acc = [_mm_setzero_ps(); 4];
            for j in 0..b[0].len() {
                let xv = _mm_loadu_ps(x.as_ptr().add(4 * j));
                for r in 0..4 {
                    acc[r] = _mm_add_ps(acc[r], _mm_mul_ps(_mm_loadu_ps(t[b[r][j] as usize].as_ptr()), xv));
                }
            }
            for r in 0..4 {
                let mut l = [0f32; 4];
                _mm_storeu_ps(l.as_mut_ptr(), acc[r]);
                out[r] = ((l[0] + l[1]) + l[2]) + l[3];
            }
        }
        out
    }

    #[cfg(target_arch = "aarch64")]
    pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
        use std::arch::aarch64::*;
        let t = code_table();
        let mut out = [0f32; 4];
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); 4];
            for j in 0..b[0].len() {
                let xv = vld1q_f32(x.as_ptr().add(4 * j));
                for r in 0..4 {
                    acc[r] = vaddq_f32(acc[r], vmulq_f32(vld1q_f32(t[b[r][j] as usize].as_ptr()), xv));
                }
            }
            for r in 0..4 {
                let mut l = [0f32; 4];
                vst1q_f32(l.as_mut_ptr(), acc[r]);
                out[r] = ((l[0] + l[1]) + l[2]) + l[3];
            }
        }
        out
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
        let t = code_table();
        let mut out = [0f32; 4];
        for r in 0..4 {
            let mut l = [0f32; 4];
            for j in 0..b[r].len() {
                for v in 0..4 {
                    l[v] = l[v] + t[b[r][j] as usize][v] * x[4 * j + v];
                }
            }
            out[r] = ((l[0] + l[1]) + l[2]) + l[3];
        }
        out
    }

    /// Rows lo..hi of W · x for W in 8 bits with one scale a row: (q × scale) × x added
    /// in order, as quant_times_vector does; four rows at a time, their values made f32
    /// (exactly) a block at a time and the sums going on block after block.
    pub fn quant8_rows(q: &[i8], rows: &[f32], k: usize, x: &[f32], lo: usize, hi: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(hi - lo);
        const B: usize = 512;
        let mut buf = vec![[0f32; B]; 4];
        let mut i = lo;
        while i + 4 <= hi {
            let sc = [rows[i], rows[i + 1], rows[i + 2], rows[i + 3]];
            let mut acc = [0f32; 4];
            let mut p0 = 0;
            while p0 < k {
                let w = (k - p0).min(B);
                for (l, b) in buf.iter_mut().enumerate() {
                    for (d, v) in b[..w].iter_mut().zip(&q[(i + l) * k + p0..(i + l) * k + p0 + w]) {
                        *d = *v as f32;
                    }
                }
                acc = dot4(acc, [&buf[0][..w], &buf[1][..w], &buf[2][..w], &buf[3][..w]], &x[p0..p0 + w], sc, true);
                p0 += w;
            }
            out.extend_from_slice(&acc);
            i += 4;
        }
        for r in i..hi {
            let (row, sc) = (&q[r * k..(r + 1) * k], rows[r]);
            let mut s = 0.0f32;
            for p in 0..k {
                s = s + (row[p] as f32 * sc) * x[p];
            }
            out.push(s);
        }
        out
    }
}

/// Rows lo..hi of W · B for W ternary (2-bit codes c, values (c - 1) × one scale a group
/// of g values, g a multiple of 4) and B [k, m] (decision 149). Each result is, group by
/// group in order, s = s + fold × scale, where fold = ((L0 + L1) + L2) + L3 and lane L_l
/// is 0 + the products (c - 1) · b of the group's values l, l + 4, l + 8, ... in order:
/// products of -1, 0, 1 or 2 with b are exact, so a lane holds only rounded sums, and
/// four lanes let SIMD registers add a row's four next values at once. The interpreter
/// (tensors.py, ternary_matmul) adds in the same order, so the bits are the same
/// everywhere; one column or many, a row's result is the same.
fn ternary_times(q: QView, rows: &[f32], k: usize, g: usize, rb: &[f32], m: usize, lo: usize, hi: usize) -> Vec<f32> {
    let groups = k / g;
    let mut out = vec![0f32; (hi - lo) * m];
    if let QView::B2(bytes, o) = q {
        if o % 4 == 0 {
            // codes straight from their bytes, four rows at a time, a column at a time (a
            // prompt's columns copied out of B first): each result as the loop below
            let nb = k / 4;
            let row_bytes = |i: usize| &bytes[(o + i * k) / 4..(o + i * k) / 4 + nb];
            let mut col = vec![0f32; k];
            for j in 0..m {
                let x: &[f32] = if m == 1 {
                    &rb[..k]
                } else {
                    for (p, c) in col.iter_mut().enumerate() {
                        *c = rb[p * m + j];
                    }
                    &col
                };
                let mut i = lo;
                while i < hi {
                    let n = (hi - i).min(4);
                    let rbs: [&[u8]; 4] = std::array::from_fn(|r| row_bytes(i + r.min(n - 1)));
                    let mut s = [0f32; 4];
                    for gi in 0..groups {
                        let sc: [f32; 4] = std::array::from_fn(|r| rows[(i + r.min(n - 1)) * groups + gi]);
                        let b: [&[u8]; 4] = std::array::from_fn(|r| &rbs[r][gi * g / 4..(gi + 1) * g / 4]);
                        let f = simd::ternary_folds(b, &x[gi * g..(gi + 1) * g]);
                        for r in 0..4 {
                            s[r] = s[r] + f[r] * sc[r];
                        }
                    }
                    for r in 0..n {
                        out[(i - lo + r) * m + j] = s[r];
                    }
                    i += n;
                }
            }
            return out;
        }
    }
    let mut buf = Vec::with_capacity(k);
    let mut acc = vec![0f32; 4 * m];
    for i in lo..hi {
        let codes = q.row(i * k, k, &mut buf);
        let s = &mut out[(i - lo) * m..(i - lo + 1) * m];
        for gi in 0..groups {
            acc.iter_mut().for_each(|a| *a = 0.0);
            for t in 0..g / 4 {
                for l in 0..4 {
                    let p = gi * g + 4 * t + l;
                    let v = codes[p] as f32;
                    let (a, b) = (&mut acc[l * m..(l + 1) * m], &rb[p * m..(p + 1) * m]);
                    for (aj, bj) in a.iter_mut().zip(b) {
                        *aj = *aj + v * *bj;
                    }
                }
            }
            let sc = rows[i * groups + gi];
            for j in 0..m {
                let fold = ((acc[j] + acc[m + j]) + acc[2 * m + j]) + acc[3 * m + j];
                s[j] = s[j] + fold * sc;
            }
        }
    }
    out
}

/// The width a product of m columns is worked out at: `to` lists (m, wider) pairs.
fn padded_width(m: usize, to: &[(usize, usize)]) -> usize {
    to.iter().find(|(a, _)| *a == m).map(|(_, b)| *b).unwrap_or(m)
}

/// B [k, m] with zero columns after its own, to `wide` columns.
fn pad_columns(rb: &[f32], k: usize, m: usize, wide: usize) -> Vec<f32> {
    let mut out = vec![0f32; k * wide];
    for p in 0..k {
        out[p * wide..p * wide + m].copy_from_slice(&rb[p * m..(p + 1) * m]);
    }
    out
}

/// Rows lo..hi of W · B for W quantized per row and B [k, m] (a whole prompt at once):
/// each result row adds up its sums side by side, every sum still over p in order.
fn quant_times_matrix(q: QView, rows: &[f32], k: usize, g: usize, rb: &[f32], m: usize, lo: usize, hi: usize)
    -> Vec<f32> {
    if let QView::B2(_, _) = q {
        if g % 4 == 0 && k % g == 0 {
            return ternary_times(q, rows, k, g, rb, m, lo, hi);
        }
    }
    let mut out = Vec::with_capacity((hi - lo) * m);
    let mut buf = Vec::with_capacity(k);
    // the row's real values (q × its scale), once for all m columns
    let mut real_row = |i: usize, wrow: &mut [f32]| {
        let row = q.row(i * k, k, &mut buf);
        if k % g == 0 {
            for (gi, (w, v)) in wrow.chunks_exact_mut(g).zip(row.chunks_exact(g)).enumerate() {
                let sc = rows[i * (k / g) + gi];
                for (w, v) in w.iter_mut().zip(v) {
                    *w = *v as f32 * sc;
                }
            }
        } else {
            for p in 0..k {
                wrow[p] = row[p] as f32 * rows[(i * k + p) / g];
            }
        }
    };
    out.resize((hi - lo) * m, 0.0);
    let g = rows_for(m);
    let mut wrows = vec![vec![0f32; k]; g];
    let mut i = lo;
    while i < hi {
        let r = if i + g <= hi { g } else { 1 };
        for (x, w) in wrows.iter_mut().take(r).enumerate() {
            real_row(i + x, w);
        }
        let rs: Vec<&[f32]> = wrows.iter().take(r).map(|w| &w[..]).collect();
        rows_times(&rs, rb, m, &mut out[(i - lo) * m..(i - lo + r) * m]);
        i += r;
    }
    out
}

/// Rows lo..hi of A · x for f32 values: four rows at a time, four sums side by side,
/// each still in order.
fn f32_times_vector(ra: &[f32], k: usize, rb: &[f32], lo: usize, hi: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(hi - lo);
    let mut i = lo;
    // four rows at once in SIMD lanes, a lane a row (decision 148): the same sums
    while simd::ON && i + 4 <= hi {
        let rows = [&ra[i * k..(i + 1) * k], &ra[(i + 1) * k..(i + 2) * k], &ra[(i + 2) * k..(i + 3) * k], &ra[(i + 3) * k..(i + 4) * k]];
        out.extend_from_slice(&simd::dot4([0.0; 4], rows, &rb[..k], [1.0; 4], false));
        i += 4;
    }
    while i + 4 <= hi {
        let (r0, r1) = (&ra[i * k..(i + 1) * k], &ra[(i + 1) * k..(i + 2) * k]);
        let (r2, r3) = (&ra[(i + 2) * k..(i + 3) * k], &ra[(i + 3) * k..(i + 4) * k]);
        let x = &rb[..k];
        let mut s = [0f32; 4];
        for p in 0..k {
            s[0] = s[0] + r0[p] * x[p];
            s[1] = s[1] + r1[p] * x[p];
            s[2] = s[2] + r2[p] * x[p];
            s[3] = s[3] + r3[p] * x[p];
        }
        out.extend_from_slice(&s);
        i += 4;
    }
    while i < hi {
        let row = &ra[i * k..(i + 1) * k];
        let mut s = 0.0f32;
        for p in 0..k {
            s = s + row[p] * rb[p];
        }
        out.push(s);
        i += 1;
    }
    out
}

/// Rows lo..hi of A · B for f32 values: each result row's sums side by side, every sum
/// still over p in order.
fn f32_times_matrix(ra: &[f32], k: usize, rb: &[f32], m: usize, lo: usize, hi: usize) -> Vec<f32> {
    let mut out = vec![0f32; (hi - lo) * m];
    let g = rows_for(m);
    let mut i = lo;
    while i < hi {
        let r = if i + g <= hi { g } else { 1 };
        let rows: Vec<&[f32]> = (i..i + r).map(|x| &ra[x * k..(x + 1) * k]).collect();
        rows_times(&rows, rb, m, &mut out[(i - lo) * m..(i - lo + r) * m]);
        i += r;
    }
    out
}

/// Rows lo..hi of a · b for b quantized (k rows of m values, one scale for each g values):
/// each result the plain f32 sum of its products in order, b's values as real() gives
/// them, worked out a row of b at a time (dequantized once for every row of a).
fn f32_times_quant(ra: &[f32], k: usize, q: QView, rows: &[f32], g: usize, m: usize, lo: usize, hi: usize) -> Vec<f32> {
    let mut out = vec![0f32; (hi - lo) * m];
    let mut buf = Vec::new();
    let mut deq = vec![0f32; m];
    for p in 0..k {
        let codes = q.row(p * m, m, &mut buf);
        for (j, d) in deq.iter_mut().enumerate() {
            *d = codes[j] as f32 * rows[(p * m + j) / g];
        }
        for i in lo..hi {
            let x = ra[i * k + p];
            for (oj, dj) in out[(i - lo) * m..(i - lo + 1) * m].iter_mut().zip(&deq) {
                *oj = *oj + x * *dj;
            }
        }
    }
    out
}

/// Rows lo..hi of a · b in f64: each result is the plain sum of its products in order
/// (0 + a0·b0 + a1·b1 + ...), as the loop over one result at a time gives it, but worked
/// out a row at a time so b is read along its rows (decision 121: training in f64).
fn f64_times(ra: &[f64], k: usize, rb: &[f64], m: usize, lo: usize, hi: usize) -> Vec<f64> {
    let mut out = vec![0f64; (hi - lo) * m];
    for i in lo..hi {
        let o = &mut out[(i - lo) * m..(i - lo + 1) * m];
        let row = &ra[i * k..(i + 1) * k];
        for p in 0..k {
            let x = row[p];
            let br = &rb[p * m..(p + 1) * m];
            for (oj, bj) in o.iter_mut().zip(br) {
                *oj = *oj + x * *bj;
            }
        }
    }
    out
}

/// `rows` rows of a product with b [k, m], a strip of WIDE columns of b at a time, copied
/// together (not a power of two, whose rows would all want the same places in the cache): a wide b does not stay in the processor's cache from one row to the next (up
/// to twice as slow). Every column's sum is its own, in order, so the bits are the same.
fn in_strips(b: &[f32], k: usize, m: usize, rows: usize, product: impl Fn(&[f32], usize) -> Vec<f32>) -> Vec<f32> {
    const WIDE: usize = 112;
    if m < 2 * WIDE || rows < 16 {
        return product(b, m);
    }
    let mut out = vec![0f32; rows * m];
    let mut strip = Vec::with_capacity(k * WIDE);
    for from in (0..m).step_by(WIDE) {
        let w = WIDE.min(m - from);
        strip.clear();
        for p in 0..k {
            strip.extend_from_slice(&b[p * m + from..p * m + from + w]);
        }
        for (i, r) in product(&strip, w).chunks_exact(w).enumerate() {
            out[i * m + from..i * m + from + w].copy_from_slice(r);
        }
    }
    out
}

/// a · b with the inner sizes checked.
pub fn matmul(a: &Tensor, b: &Tensor) -> TRes<Value> {
    let (sa, sb) = (a.shape.clone(), b.shape.clone());
    if sa.len() > 2 || sb.len() > 2 {
        return terr("· works on vectors and matrices; use matmul over batches later");
    }
    let (inner_a, inner_b) = (*sa.last().unwrap_or(&0), *sb.first().unwrap_or(&0));
    if inner_a != inner_b {
        let hint = if (sa.len() == 2 && sa[0] == inner_b) || (sb.len() == 2 && sb[sb.len() - 1] == inner_a) {
            "transpose one side with .T"
        } else {
            "the last size on the left must equal the first size on the right"
        };
        return terr_h(format!("cannot multiply shapes {} · {}: inner sizes {} and {} differ", shape_text(&sa),
                              shape_text(&sb), inner_a, inner_b), hint);
    }
    let dt = promote(a.dtype_after_real(), b.dtype_after_real());
    let (n, k) = if sa.len() == 2 { (sa[0], sa[1]) } else { (1, sa[0]) };
    let m = if sb.len() == 2 { sb[1] } else { 1 };
    let shape = match (sa.len(), sb.len()) {
        (2, 2) => vec![n, m],
        (2, _) => vec![n],
        (_, 2) => vec![m],
        _ => vec![],
    };
    if dt == F32 && m > 1 {
        // the two products a model spends its time in, straight into the result's storage
        let (xa, xb) = (f32_src(a), f32_src(b));
        let got = match (&xa, &xb) {
            (F32Src::Shared(ra), F32Src::Shared(rb)) if k > 1 && m > 7 => {
                let (ra, rb): (&[f32], &[f32]) = (ra, rb);
                Some(par_rows(n, k * m, |lo, hi| in_strips(rb, k, m, hi - lo, |b, w| f32_times_matrix(ra, k, b, w, lo, hi))))
            }
            (F32Src::QuantRows(qa, rows, g), F32Src::Shared(rb)) if k % *g == 0 && m > 7 => {
                let (q, rows, g, rb): (QView, &[f32], usize, &[f32]) = (qa.view(), rows, *g, rb);
                Some(par_rows(n, k * m, |lo, hi| in_strips(rb, k, m, hi - lo, |b, w| quant_times_matrix(q, rows, k, g, b, w, lo, hi))))
            }
            _ => None,
        };
        if let Some(v) = got {
            return Ok(wrap(Tensor::from_data(F32, shape, Data::F32(v))));
        }
    }
    let mut vals = Vec::with_capacity(n * m);
    if dt == F32 {
        // a plain sum of products in order, in f32: no fused multiply-add, no reordering
        let (xa, xb) = (f32_src(a), f32_src(b));
        if let (1, F32Src::Shared(ra), F32Src::Shared(rb)) = (k, &xa, &xb) {
            // an outer product (a column times a row, as a delta net's state update
            // makes): each result is 0 + a·b, one product and one sum, as below
            let (ra, rb): (&[f32], &[f32]) = (ra, rb);
            for ai in &ra[..n] {
                vals.extend(rb[..m].iter().map(|bj| Num::F((0.0f32 + ai * bj) as f64)));
            }
        } else if let (F32Src::QuantRows(qa, rows, cols), F32Src::Shared(rb)) = (&xa, &xb) {
            // a matrix quantized per row (model weights) times f32 values: each row's
            // values are q × its scale, as real() gives them
            let (q, rows, rb): (QView, &[f32], &[f32]) = (qa.view(), rows, rb);
            // cols: values a scale covers (k: one a row; less: one a group of a row)
            let g = *cols;
            // (8-bit rows: one column, or three, go through the two- or four-column
            // kernel with zero columns beside them, measured faster; each column's sum is
            // its own, in order, so the bits are the same)
            let wide = if matches!(q, QView::B8(_)) && k % g == 0 { padded_width(m, &[(1, 2), (3, 4)]) } else { m };
            if let (true, 1, true, QView::B8(q8)) = (simd::ON, m, g == k, q) {
                // 8-bit rows with one scale each, one column: four rows in SIMD lanes
                // (decision 148), each value (q × scale) × x added in order, as below
                vals.extend(par_rows(n, k, |lo, hi| simd::quant8_rows(q8, rows, k, rb, lo, hi)).into_iter()
                    .map(|v| Num::F(v as f64)));
            } else if wide != m {
                let rp = pad_columns(rb, k, m, wide);
                let got = par_rows(n, k * wide, |lo, hi| quant_times_matrix(q, rows, k, g, &rp, wide, lo, hi));
                vals.extend(got.chunks_exact(wide).flat_map(|r| r[..m].iter()).map(|v| Num::F(*v as f64)));
            } else if k % g == 0 && m == 1 {
                vals.extend(par_rows(n, k, |lo, hi| quant_times_vector(q, rows, k, g, rb, lo, hi)).into_iter()
                    .map(|v| Num::F(v as f64)));
            } else if k % g == 0 {
                vals.extend(par_rows(n, k * m, |lo, hi| quant_times_matrix(q, rows, k, g, rb, m, lo, hi)).into_iter()
                    .map(|v| Num::F(v as f64)));
            } else {
                for i in 0..n {
                    for j in 0..m {
                        let mut s = 0.0f32;
                        for p in 0..k {
                            s = s + xa.at(i * k + p) * rb[p * m + j];
                        }
                        vals.push(Num::F(s as f64));
                    }
                }
            }
        } else if let (F32Src::Shared(ra), F32Src::QuantRows(qb, rows, cols)) = (&xa, &xb) {
            // f32 values times a matrix quantized per row (a frozen weight on the right:
            // the backward pass of LoRA training on 8-bit weights, decision 127)
            let (ra, q, rows, g): (&[f32], QView, &[f32], usize) = (ra, qb.view(), rows, *cols);
            vals.extend(par_rows(n, k * m, |lo, hi| f32_times_quant(ra, k, q, rows, g, m, lo, hi)).into_iter()
                .map(|v| Num::F(v as f64)));
        } else if let (F32Src::Shared(ra), F32Src::Shared(rb)) = (&xa, &xb) {
            let (ra, rb): (&[f32], &[f32]) = (ra, rb);
            // (three columns go through the four-column kernel, five to seven through the
            // eight-column one, with zero columns beside them: measured faster, the same bits)
            let wide = padded_width(m, &[(3, 4), (5, 8), (6, 8), (7, 8)]);
            if wide != m {
                let rp = pad_columns(rb, k, m, wide);
                let got = par_rows(n, k * wide, |lo, hi| f32_times_matrix(ra, k, &rp, wide, lo, hi));
                vals.extend(got.chunks_exact(wide).flat_map(|r| r[..m].iter()).map(|v| Num::F(*v as f64)));
            } else if m == 1 {
                vals.extend(par_rows(n, k, |lo, hi| f32_times_vector(ra, k, rb, lo, hi)).into_iter()
                    .map(|v| Num::F(v as f64)));
            } else {
                vals.extend(par_rows(n, k * m, |lo, hi| f32_times_matrix(ra, k, rb, m, lo, hi)).into_iter()
                    .map(|v| Num::F(v as f64)));
            }
        } else {
            for i in 0..n {
                for j in 0..m {
                    let mut s = 0.0f32;
                    for p in 0..k {
                        s = s + xa.at(i * k + p) * xb.at(p * m + j);
                    }
                    vals.push(Num::F(s as f64));
                }
            }
        }
    } else if dt.is_float() {
        // a plain sum of products in order: no fused multiply-add, no reordering
        let (xa, xb) = (floats_as(a, dt), floats_as(b, dt));
        if dt == F64 {
            let (fa, fb): (&[f64], &[f64]) = (&xa[..], &xb[..]);
            vals.extend(par_rows(n, k * m, |lo, hi| f64_times(fa, k, fb, m, lo, hi)).into_iter().map(Num::F));
        }
        for i in (if dt == F64 { n } else { 0 })..n {
            let row = &xa[i * k..(i + 1) * k];
            for j in 0..m {
                let s = match dt {
                    F64 => {
                        let mut s = 0.0f64;
                        for p in 0..k {
                            s = s + row[p] * xb[p * m + j];
                        }
                        s
                    }
                    F32 => {
                        let mut s = 0.0f32;
                        for p in 0..k {
                            s = s + row[p] as f32 * xb[p * m + j] as f32;
                        }
                        s as f64
                    }
                    _ => {
                        // f16: added in f32, rounded once at the end
                        let s = (0..k).fold(0.0f32, |s, p| s + row[p] as f32 * xb[p * m + j] as f32);
                        round_f(dt, s as f64)
                    }
                };
                vals.push(Num::F(s));
            }
        }
    } else {
        let (ra, rb) = (a.real(), b.real());
        for i in 0..n {
            for j in 0..m {
                let v = (0..k).try_fold(0i128, |s, p| {
                    let (Num::I(u), Num::I(w)) = (ra.get(i * k + p), rb.get(p * m + j)) else { unreachable!() };
                    s.checked_add(u as i128 * w as i128)
                });
                let Some(v) = v else { return no_fit(dt, "the result") };
                vals.push(Num::I(fits(dt, v)?));
            }
        }
    }
    Ok(wrap(Tensor::new(dt, shape, vals)))
}

// ------------------------------------------------------------------ indexing and fields

pub fn index(t: &Tensor, i: &Value) -> TRes<Value> {
    let Value::Int(i) = i else { return terr("tensor positions must be whole numbers") };
    let n = t.shape.first().copied().unwrap_or(0) as i64;
    if !(-n <= *i && *i < n) {
        return terr_h(format!("position {} is outside the tensor (its first size is {})", i, n),
                      format!("positions start at 0, so the last one is {}", n - 1));
    }
    Ok(t.row(if *i < 0 { (*i + n) as usize } else { *i as usize }))
}

pub fn set_index(t: &mut Tensor, i: &Value, v: &Value) -> TRes<()> {
    if t.scale.is_some() {
        index(t, i)?; // a wrong position is the first mistake, as the checker reports it
        if t.rows.is_none() || t.shape.len() < 2 {
            return terr_h("a quantized tensor cannot be changed in place", "dequantize() it first");
        }
        return set_quantized_row(t, i, v);
    }
    index(t, i)?;
    let Value::Int(i) = i else { unreachable!() };
    let n = t.shape[0] as i64;
    let i = if *i < 0 { (*i + n) as usize } else { *i as usize };
    let target: Vec<usize> = t.shape[1..].to_vec();
    let (vs, vals): (Vec<usize>, Vec<Num>) = match v {
        Value::Tensor(x) => {
            let r = x.borrow().real();
            (r.shape.clone(), r.nums())
        }
        Value::Bool(b) => (vec![], vec![Num::I(*b as i64)]),
        other => match num_of(other) {
            Some(x) => (vec![], vec![x]),
            None => return terr("a tensor can only hold numbers"),
        },
    };
    if vs != target {
        return terr(format!("cannot put shape {} where shape {} goes", shape_text(&vs), shape_text(&target)));
    }
    vals.iter().try_for_each(|x| check_num(t.dtype, *x))?;
    let w = vals.len();
    let row = Tensor::new(t.dtype, target, vals);
    let at = t.offset + i * w;
    let new = row.store.borrow();
    match (&mut *t.store.borrow_mut(), &*new) {
        (Data::F64(d), Data::F64(r)) => d[at..at + w].copy_from_slice(r),
        (Data::F32(d), Data::F32(r)) => d[at..at + w].copy_from_slice(r),
        (Data::I64(d), Data::I64(r)) => d[at..at + w].copy_from_slice(r),
        (Data::I32(d), Data::I32(r)) => d[at..at + w].copy_from_slice(r),
        (Data::I8(d), Data::I8(r)) => d[at..at + w].copy_from_slice(r),
        _ => unreachable!(),
    }
    Ok(())
}

fn transposed(t: &Tensor) -> Tensor {
    let r = t.real();
    let shape: Vec<usize> = r.shape.iter().rev().cloned().collect();
    let total = r.size();
    let rank = r.shape.len();
    if let (2, F32, Data::F32(v)) = (rank, r.dtype, &*r.store.borrow()) {
        // (r is a copy of its own, so it starts at 0; in blocks, so that both sides stay
        // in the processor's cache)
        let (h, w) = (r.shape[0], r.shape[1]);
        let mut out = vec![0f32; total];
        for i0 in (0..h).step_by(32) {
            for j0 in (0..w).step_by(32) {
                for i in i0..(i0 + 32).min(h) {
                    for j in j0..(j0 + 32).min(w) {
                        out[j * h + i] = v[i * w + j];
                    }
                }
            }
        }
        return Tensor::from_data(F32, shape, Data::F32(out));
    }
    let mut strides = vec![1; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * r.shape[d + 1];
    }
    let mut vals = Vec::with_capacity(total);
    let mut idx = vec![0usize; rank];
    for _ in 0..total {
        // idx is a position in the new shape; the old position reverses it
        let p: usize = (0..rank).map(|d| idx[d] * strides[rank - 1 - d]).sum();
        vals.push(r.get(p));
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Tensor::new(r.dtype, shape, vals)
}

pub fn field(t: &Tensor, name: &str) -> TRes<Value> {
    Ok(match name {
        "shape" => Value::list(t.shape.iter().map(|d| Value::Int(*d as i64)).collect()),
        "rank" => Value::Int(t.shape.len() as i64),
        "size" => Value::Int(t.size() as i64),
        "dtype" => Value::text(t.dtype_name()),
        "T" => {
            if t.shape.len() != 2 {
                return terr_h(".T transposes a matrix (2 dimensions)",
                              format!("this tensor has {}; use transpose()", t.shape.len()));
            }
            wrap(transposed(t))
        }
        _ => return terr_h(format!("a tensor has no field '{}'", name), "fields: shape, rank, size, dtype, T"),
    })
}

pub fn show_tensor(t: &Tensor) -> String {
    if t.size() > 64 {
        return format!("tensor<{}, {}>", t.dtype_name(), shape_text(&t.shape));
    }
    fn rec(t: &Tensor, dim: usize, start: usize, out: &mut String) {
        if dim == t.shape.len() {
            out.push_str(&show(&t.get(start).value()));
            return;
        }
        let inner: usize = t.shape[dim + 1..].iter().product();
        out.push('[');
        for i in 0..t.shape[dim] {
            if i > 0 {
                out.push_str(", ");
            }
            rec(t, dim + 1, start + i * inner, out);
        }
        out.push(']');
    }
    let mut body = String::new();
    rec(t, 0, 0, &mut body);
    if let Some(rows) = &t.rows {
        let r: Vec<String> = rows.iter().map(|x| show(&Value::Float(*x as f64))).collect();
        return format!("{} ({}, row scales [{}])", body, t.dtype_name(), r.join(", "));
    }
    match t.scale {
        Some(s) => format!("{} ({}, scale {})", body, t.dtype_name(), show(&Value::Float(s))),
        None => body,
    }
}

pub fn equal(a: &Tensor, b: &Tensor) -> bool {
    a.shape == b.shape && a.real().floats() == b.real().floats()
}

// ------------------------------------------------------------------ functions used by models

/// numpy's pairwise summation (the order its sums add in), in f64 or f32.
fn pairwise(a: &[f64], f32acc: bool) -> f64 {
    let add = |x: f64, y: f64| if f32acc { (x as f32 + y as f32) as f64 } else { x + y };
    let n = a.len();
    if n < 8 {
        let mut res = if f32acc { -0.0f32 as f64 } else { -0.0 };
        for &x in a {
            res = add(res, x);
        }
        res
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = add(r[j], a[i + j]);
            }
            i += 8;
        }
        let mut res = add(add(add(r[0], r[1]), add(r[2], r[3])), add(add(r[4], r[5]), add(r[6], r[7])));
        while i < n {
            res = add(res, a[i]);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        add(pairwise(&a[..n2], f32acc), pairwise(&a[n2..], f32acc))
    }
}

/// sum, mean, max, min, norm, argmax of a whole tensor. Sums are added in f64 whatever
/// the tensor's type.
pub fn reduce(name: &str, t: &Tensor) -> TRes<Value> {
    let r = t.real();
    let dt = r.dtype;
    let v = r.floats();
    let n = v.len();
    if n == 0 && !matches!(name, "sum" | "norm") {
        return terr("this tensor is empty");
    }
    let whole = |x: &Num| if let Num::I(i) = x { *i as i128 } else { 0 };
    let total = || r.nums().iter().map(whole).sum::<i128>(); // whole numbers are added exactly
    Ok(match name {
        "sum" if dt.is_float() => Value::Float(pairwise(&v, false)),
        "sum" => Value::Int(fits(I64, total())?),
        "mean" if !dt.is_float() => Value::Float(total() as f64 / n as f64),
        "mean" => Value::Float(pairwise(&v, false) / n as f64),
        "max" | "min" => {
            let pick = |a: Num, b: Num| -> Num {
                match (a, b) {
                    (Num::I(x), Num::I(y)) => Num::I(if name == "max" { x.max(y) } else { x.min(y) }),
                    (x, y) => {
                        let (x, y) = (x.f(), y.f());
                        Num::F(if x.is_nan() || y.is_nan() {
                            f64::NAN
                        } else if name == "max" {
                            if y > x { y } else { x }
                        } else if y < x {
                            y
                        } else {
                            x
                        })
                    }
                }
            };
            let nums = r.nums();
            match nums.into_iter().reduce(pick) {
                Some(x) => x.value(),
                None => Value::None,
            }
        }
        "norm" => Value::Float(crate::runtime::root_of_squares(&v, pairwise_sum)),
        _ if !dt.is_float() => {
            // argmax, exactly: as decimals, neighbours past 2^53 would be equal
            let nums: Vec<i128> = r.nums().iter().map(whole).collect();
            Value::Int((1..n).fold(0, |best, i| if nums[i] > nums[best] { i } else { best }) as i64)
        }
        _ => {
            // argmax: the first largest (a NaN counts as largest)
            let mut best = 0;
            for i in 1..n {
                if v[best].is_nan() {
                    break;
                }
                if v[i].is_nan() || v[i] > v[best] {
                    best = i;
                }
            }
            Value::Int(best as i64)
        }
    })
}

/// exp, log, sqrt: worked out in f64 by the C library and rounded to the type,
/// so every machine gives the same answer.
fn unary(dt: DType, x: f64, f: fn(f64) -> f64) -> f64 {
    round_f(dt, f(x))
}

/// sqrt, exp, log, abs, relu, softmax applied to every value.
pub fn apply(name: &str, t: &Tensor) -> TRes<Value> {
    let r = t.real();
    // an f32 tensor straight from its storage: the same numbers (worked out in f64, then
    // rounded), without a tagged copy of 16 bytes for each
    if let (F32, Data::F32(v)) = (r.dtype, &*r.store.borrow()) {
        let each = |f: fn(f64) -> f64| -> TRes<Value> {
            // (split among the threads as a product is; one value costs about eight sums)
            let v: &[f32] = v;
            let out = par_rows(v.len(), 8, |lo, hi| v[lo..hi].iter().map(|x| f(*x as f64) as f32).collect());
            Ok(wrap(Tensor::from_data(F32, r.shape.clone(), Data::F32(out))))
        };
        match name {
            "exp" => return each(f64::exp),
            "sqrt" if !v.iter().any(|x| *x < 0.0) => return each(f64::sqrt),
            "log" if !v.iter().any(|x| *x <= 0.0) => return each(f64::ln),
            "abs" => return each(f64::abs),
            "relu" => return each(|x| if x < 0.0 { 0.0 } else { x }),
            _ => {}
        }
    }
    let v = r.floats();
    let fdt = r.dtype.float_of();
    let shape = r.shape.clone();
    let floats = |f: fn(f64) -> f64| -> Vec<Num> { v.iter().map(|x| Num::F(unary(fdt, *x, f))).collect() };
    Ok(wrap(match name {
        "sqrt" => {
            if v.iter().any(|x| *x < 0.0) {
                return terr("square root of a negative number in a tensor");
            }
            // numpy: f16 square roots are taken in f32 (exact for f32 and f64)
            let vals = v.iter().map(|x| Num::F(round_f(fdt, if fdt == F16 { (*x as f32).sqrt() as f64 } else { x.sqrt() })));
            Tensor::new(fdt, shape, vals.collect())
        }
        "exp" => Tensor::new(fdt, shape, floats(f64::exp)),
        "log" => {
            if v.iter().any(|x| *x <= 0.0) {
                return terr("log of zero or a negative number in a tensor");
            }
            Tensor::new(fdt, shape, floats(f64::ln))
        }
        "abs" => {
            let vals: TRes<Vec<Num>> = r.nums().into_iter().map(|x| Ok(match x {
                Num::I(i) => Num::I(fits(r.dtype, (i as i128).abs())?),
                Num::F(f) => Num::F(f.abs()),
            })).collect();
            Tensor::new(r.dtype, shape, vals?)
        }
        "relu" => {
            let vals = r.nums().into_iter().map(|x| match x {
                Num::I(i) => Num::I(i.max(0)),
                Num::F(f) => Num::F(if f.is_nan() { f } else if f < 0.0 { 0.0 } else { f }),
            }).collect();
            Tensor::new(r.dtype, shape, vals)
        }
        _ => {
            // softmax along the last axis: e = exp(A - max), e / sum(e)
            let w = *shape.last().unwrap_or(&1);
            let rows = if w == 0 { 0 } else { r.size() / w };
            let mut out: Vec<f64> = Vec::with_capacity(r.size());
            for i in 0..rows {
                let row = &v[i * w..(i + 1) * w];
                let top = row.iter().copied().reduce(|x, y| if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) }).unwrap();
                let e: Vec<f64> = row.iter()
                    .map(|x| unary(fdt, float_op("-", fdt, *x, top).unwrap_or(f64::NAN), f64::exp)).collect();
                let s = round_f(fdt, pairwise(&e, fdt != F64));
                for x in e {
                    out.push(float_op("/", fdt, x, s).unwrap_or(f64::NAN));
                }
            }
            match fdt {
                F32 => Tensor::from_data(F32, shape, Data::F32(out.into_iter().map(|x| x as f32).collect())),
                _ => Tensor::from_floats(fdt, shape, out),
            }
        }
    }))
}

pub fn reshape(t: &Tensor, shape: &Value) -> TRes<Value> {
    let bad = || terr("reshape() needs a list of sizes, e.g. reshape(t, [2, 3])");
    let Value::List(l) = shape else { return bad() };
    let mut dims: Vec<i64> = vec![];
    for d in l.borrow().iter() {
        match d {
            Value::Int(i) => dims.push(*i),
            _ => return bad(),
        }
    }
    let want: i64 = dims.iter().product();
    if want != t.size() as i64 || dims.iter().any(|d| *d < 0) {
        let dims_text = format!("[{}]", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "));
        return terr(format!("cannot reshape {} ({} values) to {} ({} values)", shape_text(&t.shape), t.size(),
                            dims_text, want));
    }
    let r = t.real();
    Ok(wrap(Tensor { shape: dims.iter().map(|d| *d as usize).collect(), ..r }))  // real() is a fresh copy
}

/// quantize(t, bits, per_row: b): with per_row true, one scale for each row (each t[i]).
pub fn quantize_rows(t: &Tensor, bits: &Value, per_row: &Value) -> TRes<Value> {
    let bits = match bits {
        Value::Int(8) => 8,
        Value::Int(4) => 4,
        Value::Float(f) if *f == 8.0 => 8,
        Value::Float(f) if *f == 4.0 => 4,
        _ => return terr("quantize() supports 8 or 4 bits"),
    };
    let per_row = match per_row {
        Value::Bool(b) => *b,
        _ => return terr("per_row must be true or false"),
    };
    if !per_row {
        return quantize(t, &Value::Int(bits));
    }
    if t.shape.len() < 2 {
        return terr_h("per_row needs a matrix or more dimensions", "a vector has one scale: quantize(v, 8)");
    }
    // the values as f32 (as real().astype(F32) gives them), read in place when the
    // tensor already holds f32
    let src = f32_src(t);
    let cols: usize = t.shape[1..].iter().product();
    let q = quantize_rows_with(t.shape.clone(), bits as u8, |r, row| {
        for (c, x) in row.iter_mut().enumerate() {
            *x = src.at(r * cols + c);
        }
        Ok(())
    })?;
    Ok(wrap(q))
}

/// The tensor quantize(t, bits, per_row: true) gives for a tensor of `shape` whose rows
/// `fill` writes as f32 values one at a time, so the full-width values never need to be
/// in memory together (weights.rs reads model files this way).
pub fn quantize_rows_with<E>(shape: Vec<usize>, bits: u8, mut fill: impl FnMut(usize, &mut [f32]) -> Result<(), E>)
                             -> Result<Tensor, E> {
    let top: i64 = if bits == 8 { 127 } else { 7 };
    let nrows = shape[0];
    let cols: usize = shape[1..].iter().product();
    let mut scales = Vec::with_capacity(nrows);
    let mut vals: Vec<i8> = Vec::with_capacity(nrows * cols);
    let mut row = vec![0f32; cols];
    for r in 0..nrows {
        fill(r, &mut row)?;
        // numpy's max: a NaN anywhere makes the maximum NaN
        let big = row.iter().fold(0f64, |m, x| {
            let x = *x as f64;
            if m.is_nan() { m } else if x.is_nan() || x.abs() > m { x.abs() } else { m }
        });
        let mut scale = big / top as f64;
        if scale == 0.0 {
            scale = 1.0;
        }
        let s32 = scale as f32;
        scales.push(s32);
        for x in &row {
            let q = (*x / s32).round_ties_even();
            vals.push(if q.is_nan() { 0 } else { q.clamp((-top - 1) as f32, top as f32) as i8 });
        }
    }
    let data = if bits == 4 { Data::I4(pack4(&vals)) } else { Data::I8(vals) };
    let mut q = Tensor::from_data(I8, shape, data);
    q.bits = Some(bits);
    q.scale = Some(1.0);
    q.rows = Some(Rc::new(scales));
    Ok(q)
}

/// t[i] = v for a matrix quantized per row: that row alone is quantized again, with its
/// own scale, exactly as quantize(t, bits, per_row: true) gives it (a KV cache in 8 or 4
/// bits is written a token at a time this way).
fn set_quantized_row(t: &mut Tensor, i: &Value, v: &Value) -> TRes<()> {
    index(t, i)?;
    if t.bits == Some(2) {
        // ternary weights keep the values they were published with
        return terr_h("a quantized tensor cannot be changed in place", "dequantize() it first");
    }
    let Value::Int(i) = i else { unreachable!() };
    let n = t.shape[0] as i64;
    let i = if *i < 0 { (*i + n) as usize } else { *i as usize };
    let target: Vec<usize> = t.shape[1..].to_vec();
    let (vs, vals): (Vec<usize>, Vec<f64>) = match v {
        Value::Tensor(x) => {
            let r = x.borrow().real().astype(F32);
            (r.shape.clone(), r.floats().to_vec())
        }
        _ => (vec![], vec![]),
    };
    if vs != target {
        return terr(format!("cannot put shape {} where shape {} goes", shape_text(&vs), shape_text(&target)));
    }
    let bits = t.bits.unwrap_or(8);
    let one = quantize_rows_with(vec![1, vals.len()], bits, |_, row: &mut [f32]| {
        for (x, y) in row.iter_mut().zip(&vals) {
            *x = *y as f32;
        }
        Ok::<(), ()>(())
    }).unwrap();
    let w = vals.len();
    let at = t.offset + i * w;
    let new: Vec<i8> = (0..w).map(|k| match &*one.store.borrow() {
        Data::I8(d) => d[k],
        Data::I4(d) => nib(d, k),
        _ => 0,
    }).collect();
    match &mut *t.store.borrow_mut() {
        Data::I8(d) => d[at..at + w].copy_from_slice(&new),
        Data::I4(d) => {
            for (k, x) in new.iter().enumerate() {
                let p = at + k;
                let nb = (*x as u8) & 0x0f;
                d[p >> 1] = if p & 1 == 0 { (d[p >> 1] & 0xf0) | nb } else { (d[p >> 1] & 0x0f) | (nb << 4) };
            }
        }
        _ => return terr("a quantized tensor cannot be changed in place"),
    }
    let scale = one.rows.as_ref().unwrap()[0];
    Rc::make_mut(t.rows.as_mut().unwrap())[i] = scale;
    Ok(())
}

/// Store as 8-bit or 4-bit integers with one scale.
pub fn quantize(t: &Tensor, bits: &Value) -> TRes<Value> {
    let bits = match bits {
        Value::Int(8) => 8,
        Value::Int(4) => 4,
        Value::Float(f) if *f == 8.0 => 8,
        Value::Float(f) if *f == 4.0 => 4,
        _ => return terr("quantize() supports 8 or 4 bits"),
    };
    let a = t.real().astype(F32).floats();
    let top: i64 = if bits == 8 { 127 } else { 7 };
    let big = a.iter().fold(0f64, |m, x| if x.abs() > m || x.is_nan() { x.abs() } else { m });
    let mut scale = big / top as f64;
    if scale == 0.0 {
        scale = 1.0;
    }
    let s32 = scale as f32;
    let vals = a.iter().map(|x| {
        let q = ((*x as f32) / s32).round_ties_even() as f64;
        Num::I((q.clamp((-top - 1) as f64, top as f64)) as i64)
    }).collect();
    let mut q = Tensor::new(I8, t.shape.clone(), vals);
    if bits == 4 {
        // 4 bits are stored two to a byte
        let packed = match &*q.store.borrow() {
            Data::I8(v) => pack4(v),
            _ => unreachable!(),
        };
        q.store = Rc::new(RefCell::new(Data::I4(packed)));
    }
    q.bits = Some(bits);
    q.scale = Some(scale);
    Ok(wrap(q))
}

pub fn dequantize(t: &Tensor) -> Value {
    wrap(if t.scale.is_some() { t.real().astype(F32) } else { t.real() })
}

/// hadamard(t, n): each run of n values along t's last size (n a power of two) through
/// the normalized Walsh-Hadamard transform, (1/sqrt(n)) H x with H Sylvester's Hadamard
/// matrix, in n log n steps: stage by stage (pairs 1 apart, then 2, 4...), each pair
/// (x, y) becoming (x + y, x - y) in f32, then every value times 1/sqrt(n). f32 values.
pub fn hadamard(t: &Tensor, n: &Value) -> TRes<Value> {
    let n = match n {
        Value::Int(i) if *i >= 1 && (*i as u64).is_power_of_two() => *i as usize,
        _ => return terr("the block size must be a power of two, e.g. hadamard(t, 128)"),
    };
    let last = t.shape.last().copied().unwrap_or(0);
    if t.shape.is_empty() || last % n != 0 {
        return terr(format!("the last size of {} is not a whole number of blocks of {}",
                            shape_text(&t.shape), n));
    }
    let mut v: Vec<f32> = match (&*t.store.borrow(), t.scale.is_none() && t.rows.is_none()) {
        (Data::F32(d), true) => d[t.offset..t.offset + t.size()].to_vec(),
        _ => t.real().floats().into_iter().map(|x| x as f32).collect(),
    };
    for b in v.chunks_mut(n) {
        let mut h = 1;
        while h < n {
            for i in (0..n).step_by(2 * h) {
                for j in i..i + h {
                    let (x, y) = (b[j], b[j + h]);
                    b[j] = x + y;
                    b[j + h] = x - y;
                }
            }
            h *= 2;
        }
    }
    let s = (1.0 / (n as f64).sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= s;
    }
    Ok(wrap(Tensor::from_data(F32, t.shape.clone(), Data::F32(v))))
}

pub fn transpose(t: &Tensor) -> Value {
    wrap(transposed(t))
}

/// Type annotations: Vector<f32, 3>, Matrix<f64, n, n>, Tensor<f16, [2, 3, 4]>.
/// Gives back the tensor stored as the declared number type when that differs.
pub fn check_shape(t: &Tensor, base: &str, args: &[String]) -> TRes<Option<Tensor>> {
    if args.is_empty() {
        return Ok(None);
    }
    let dtype = &args[0];
    let mut dims: Vec<String> = args[1..].to_vec();
    if dims.first().map(|d| d.as_str()) == Some("[") {
        dims = dims[1..].iter().filter(|d| *d != "]").cloned().collect();
    }
    let want_rank = match base {
        "Vector" => 1,
        "Matrix" => 2,
        _ => dims.len(),
    };
    if t.shape.len() != want_rank {
        return terr(format!("expected a {} with {} dimension(s) but got shape {}", base, want_rank,
                            shape_text(&t.shape)));
    }
    let mut names: Vec<(String, usize)> = vec![];
    for (i, (d, actual)) in dims.iter().zip(&t.shape).enumerate() {
        if !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()) {
            if d.parse::<usize>().ok() != Some(*actual) {
                return terr_h(format!("expected shape [{}] but got {}", dims.join(", "), shape_text(&t.shape)),
                              format!("dimension {} should be {}, not {}", i, d, actual));
            }
        } else if d != "_" {
            match names.iter().find(|(n, _)| n == d) {
                Some((_, first)) if first != actual => {
                    return terr(format!("'{}' must be the same size everywhere, but got {} and {} in shape {}", d,
                                        first, actual, shape_text(&t.shape)));
                }
                Some(_) => {}
                None => names.push((d.clone(), *actual)),
            }
        }
    }
    if let Some(dt) = DType::parse(dtype) {
        if t.scale.is_none() && t.dtype_name() != dtype {
            return Ok(Some(t.cast(dt)?));
        }
    }
    Ok(None)
}

/// A list of whole numbers of the given length (conv() and pool() geometry).
fn ints_of(v: &Value, n: usize, what: &str) -> TRes<Vec<usize>> {
    let bad = || terr(format!("{} is a list of {} whole numbers of at least 0", what, n));
    let Value::List(l) = v else { return bad() };
    let mut out = vec![];
    for x in l.borrow().iter() {
        match x {
            Value::Int(i) if *i >= 0 => out.push(*i as usize),
            _ => return bad(),
        }
    }
    if out.len() != n { return bad() }
    Ok(out)
}

/// Output size of a window sliding over `size` values (padded by `pad` in all), or none.
fn window_out(size: usize, pad: usize, k: usize, stride: usize, dil: usize) -> Option<usize> {
    let span = dil * (k - 1) + 1;
    if stride == 0 || k == 0 || dil == 0 || size + pad < span { return None }
    Some((size + pad - span) / stride + 1)
}

/// The values of a [C, H, W] float tensor in f32 or f64, padded with `fill` around.
fn padded<T: Copy>(vals: &[T], c: usize, h: usize, w: usize, p: &[usize], fill: T) -> (Vec<T>, usize, usize) {
    let (hp, wp) = (h + p[0] + p[2], w + p[1] + p[3]);
    let mut out = vec![fill; c * hp * wp];
    for ch in 0..c {
        for y in 0..h {
            let src = (ch * h + y) * w;
            let dst = (ch * hp + y + p[0]) * wp + p[1];
            out[dst..dst + w].copy_from_slice(&vals[src..src + w]);
        }
    }
    (out, hp, wp)
}

fn conv_with<T>(x: &[T], wt: &[T], c: usize, h: usize, w: usize, m: usize, cg: usize, k: (usize, usize),
                s: &[usize], p: &[usize], d: &[usize], groups: usize, zero: T) -> (Vec<T>, usize, usize)
where T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T> {
    let (xp, hp, wp) = padded(x, c, h, w, p, zero);
    let ho = window_out(h, p[0] + p[2], k.0, s[0], d[0]).unwrap();
    let wo = window_out(w, p[1] + p[3], k.1, s[1], d[1]).unwrap();
    let mg = m / groups;
    let mut out = vec![zero; m * ho * wo];
    for mo in 0..m {
        let g = mo / mg;
        let acc = &mut out[mo * ho * wo..(mo + 1) * ho * wo];
        // the products added in the order channel, kernel row, kernel column, each
        // rounded to the type (no fused multiply-add): the same bits everywhere
        for ci in 0..cg {
            let plane = &xp[(g * cg + ci) * hp * wp..(g * cg + ci + 1) * hp * wp];
            for ky in 0..k.0 {
                for kx in 0..k.1 {
                    let wv = wt[((mo * cg + ci) * k.0 + ky) * k.1 + kx];
                    for oy in 0..ho {
                        let row = &plane[(oy * s[0] + ky * d[0]) * wp..];
                        let a = &mut acc[oy * wo..(oy + 1) * wo];
                        for (ox, slot) in a.iter_mut().enumerate() {
                            *slot = *slot + wv * row[ox * s[1] + kx * d[1]];
                        }
                    }
                }
            }
        }
    }
    (out, ho, wo)
}

/// conv(x, w, stride, pads, dilations, groups): a 2-d convolution (ONNX's Conv without the
/// bias, which is added after) of x [C, H, W] by w [M, C / groups, kh, kw], stride [sh, sw],
/// pads [top, left, bottom, right] of zeros, dilations [dh, dw]; gives [M, Ho, Wo]. f32 when
/// both are f32, else f64.
pub fn conv(x: &Tensor, w: &Tensor, stride: &Value, pads: &Value, dil: &Value, groups: &Value) -> TRes<Value> {
    let s = ints_of(stride, 2, "the stride")?;
    let p = ints_of(pads, 4, "the pads")?;
    let d = ints_of(dil, 2, "the dilations")?;
    let groups = match groups { Value::Int(g) if *g >= 1 => *g as usize, _ => return terr("groups is a whole number of at least 1") };
    if x.shape.len() != 3 || w.shape.len() != 4 {
        return terr(format!("conv() takes x [C, H, W] and w [M, C / groups, kh, kw], not {} and {}",
                            shape_text(&x.shape), shape_text(&w.shape)));
    }
    let (c, h, wd) = (x.shape[0], x.shape[1], x.shape[2]);
    let (m, cg, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if c % groups != 0 || m % groups != 0 || cg * groups != c {
        return terr(format!("{} groups do not fit {} channels in and {} out with w {}", groups, c, m,
                            shape_text(&w.shape)));
    }
    if window_out(h, p[0] + p[2], kh, s[0], d[0]).is_none() || window_out(wd, p[1] + p[3], kw, s[1], d[1]).is_none() {
        return terr(format!("the kernel {}x{} does not fit in {} with those pads, strides and dilations", kh, kw,
                            shape_text(&x.shape)));
    }
    if x.dtype == F32 && w.dtype == F32 {
        let (xv, wv) = (x.floats32(), w.floats32());
        let (o, ho, wo) = conv_with(&xv, &wv, c, h, wd, m, cg, (kh, kw), &s, &p, &d, groups, 0.0f32);
        return Ok(wrap(Tensor::from_data(F32, vec![m, ho, wo], Data::F32(o))));
    }
    let (o, ho, wo) = conv_with(&x.real().floats(), &w.real().floats(), c, h, wd, m, cg, (kh, kw), &s, &p, &d, groups, 0.0f64);
    Ok(wrap(Tensor::from_data(F64, vec![m, ho, wo], Data::F64(o))))
}

fn pool_with<T>(x: &[T], c: usize, h: usize, w: usize, kind: &str, k: &[usize], s: &[usize], p: &[usize],
                lowest: T, zero: T, one: T) -> (Vec<T>, usize, usize)
where T: Copy + PartialOrd + std::ops::Add<Output = T> + std::ops::Div<Output = T> {
    let fill = if kind == "max" { lowest } else { zero };
    let (xp, hp, wp) = padded(x, c, h, w, p, fill);
    let ho = window_out(h, p[0] + p[2], k[0], s[0], 1).unwrap();
    let wo = window_out(w, p[1] + p[3], k[1], s[1], 1).unwrap();
    let mut out = Vec::with_capacity(c * ho * wo);
    for ch in 0..c {
        for oy in 0..ho {
            for ox in 0..wo {
                let mut acc = fill;
                let mut n = zero;
                for ky in 0..k[0] {
                    let y = oy * s[0] + ky;
                    for kx in 0..k[1] {
                        let xx = ox * s[1] + kx;
                        let v = xp[(ch * hp + y) * wp + xx];
                        if kind == "max" {
                            if v > acc { acc = v }
                        } else {
                            acc = acc + v;
                        }
                        let inside = y >= p[0] && y < p[0] + h && xx >= p[1] && xx < p[1] + w;
                        if inside || kind == "avg_pad" { n = n + one }
                    }
                }
                out.push(if kind == "max" { acc } else { acc / n });
            }
        }
    }
    (out, ho, wo)
}

/// pool(x, kind, kernel, stride, pads): over x [C, H, W], each window's largest value
/// ("max"), or its mean over the values inside x ("avg") or over the whole window, pads
/// counted as zeros ("avg_pad"); kernel [kh, kw], stride [sh, sw], pads [top, left,
/// bottom, right]. Gives [C, Ho, Wo], f32 for f32 x, else f64.
pub fn pool(x: &Tensor, kind: &Value, kernel: &Value, stride: &Value, pads: &Value) -> TRes<Value> {
    let kind = match kind {
        Value::Text(k) if ["max", "avg", "avg_pad"].contains(&&**k) => k.to_string(),
        _ => return terr("the kind of pool is \"max\", \"avg\" or \"avg_pad\""),
    };
    let k = ints_of(kernel, 2, "the kernel")?;
    let s = ints_of(stride, 2, "the stride")?;
    let p = ints_of(pads, 4, "the pads")?;
    if x.shape.len() != 3 {
        return terr(format!("pool() takes x [C, H, W], not {}", shape_text(&x.shape)));
    }
    let (c, h, w) = (x.shape[0], x.shape[1], x.shape[2]);
    if window_out(h, p[0] + p[2], k[0], s[0], 1).is_none() || window_out(w, p[1] + p[3], k[1], s[1], 1).is_none()
        || p[0] >= k[0] || p[2] >= k[0] || p[1] >= k[1] || p[3] >= k[1] {
        return terr(format!("the window {}x{} does not fit in {} with those pads and strides (pads must be smaller than the window)",
                            k[0], k[1], shape_text(&x.shape)));
    }
    if x.dtype == F32 {
        let xv: Vec<f32> = x.real().floats().into_iter().map(|v| v as f32).collect();
        let (o, ho, wo) = pool_with(&xv, c, h, w, &kind, &k, &s, &p, f32::NEG_INFINITY, 0.0, 1.0);
        return Ok(wrap(Tensor::from_data(F32, vec![c, ho, wo], Data::F32(o))));
    }
    let (o, ho, wo) = pool_with(&x.real().floats(), c, h, w, &kind, &k, &s, &p, f64::NEG_INFINITY, 0.0, 1.0);
    Ok(wrap(Tensor::from_data(F64, vec![c, ho, wo], Data::F64(o))))
}

/// concat(ts, axis): the tensors of the list joined along size `axis` (all other sizes
/// equal). f32 when every one is f32, else f64.
pub fn concat(ts: &Value, axis: &Value) -> TRes<Value> {
    let bad = || terr("concat() joins a list of tensors, e.g. concat([a, b], 0)");
    let Value::List(l) = ts else { return bad() };
    let l = l.borrow();
    let mut parts: Vec<Tensor> = vec![];
    for v in l.iter() {
        match v {
            Value::Tensor(t) => parts.push(t.borrow().real()),
            _ => return bad(),
        }
    }
    if parts.is_empty() { return bad() }
    let rank = parts[0].shape.len();
    let axis = match axis {
        Value::Int(a) if *a >= 0 && (*a as usize) < rank => *a as usize,
        _ => return terr(format!("the axis is a whole number from 0 to {}", rank as i64 - 1)),
    };
    for t in &parts {
        if t.shape.len() != rank || (0..rank).any(|i| i != axis && t.shape[i] != parts[0].shape[i]) {
            return terr(format!("cannot join {} and {} along size {}", shape_text(&parts[0].shape),
                                shape_text(&t.shape), axis));
        }
    }
    let outer: usize = parts[0].shape[..axis].iter().product();
    if parts.iter().all(|t| t.dtype == F32) {
        let mut out = Vec::with_capacity(parts.iter().map(|t| t.size()).sum());
        for o in 0..outer {
            for t in &parts {
                let inner: usize = t.shape[axis..].iter().product();
                match &*t.store.borrow() {
                    Data::F32(v) => out.extend_from_slice(&v[t.offset + o * inner..t.offset + (o + 1) * inner]),
                    _ => unreachable!("real() of an f32 tensor holds f32"),
                }
            }
        }
        let mut shape = parts[0].shape.clone();
        shape[axis] = parts.iter().map(|t| t.shape[axis]).sum();
        return Ok(wrap(Tensor::from_data(F32, shape, Data::F32(out))));
    }
    let vals: Vec<Vec<f64>> = parts.iter().map(|t| t.floats()).collect();
    let mut out = Vec::with_capacity(vals.iter().map(|v| v.len()).sum());
    for o in 0..outer {
        for (t, v) in parts.iter().zip(&vals) {
            let inner: usize = t.shape[axis..].iter().product();
            out.extend_from_slice(&v[o * inner..(o + 1) * inner]);
        }
    }
    let mut shape = parts[0].shape.clone();
    shape[axis] = parts.iter().map(|t| t.shape[axis]).sum();
    Ok(wrap(Tensor::from_data(F64, shape, Data::F64(out))))
}

/// permute(t, perm): t with its sizes in the order perm gives (size i of the result is
/// size perm[i] of t), ONNX's Transpose and numpy's transpose(t, perm).
pub fn permute(t: &Tensor, perm: &Value) -> TRes<Value> {
    let rank = t.shape.len();
    let p = ints_of(perm, rank, "the order")?;
    let mut seen = vec![false; rank];
    for &a in &p {
        if a >= rank || seen[a] { return terr(format!("{:?} is not an order of the {} sizes", p, rank)) }
        seen[a] = true;
    }
    let r = t.real();
    let shape: Vec<usize> = p.iter().map(|&a| r.shape[a]).collect();
    let mut strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() { strides[i] = strides[i + 1] * r.shape[i + 1] }
    let n = r.size();
    let mut idx = vec![0usize; rank];
    let mut src = Vec::with_capacity(n);
    for _ in 0..n {
        src.push(p.iter().zip(&idx).map(|(&a, &i)| i * strides[a]).sum::<usize>());
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] { break }
            idx[d] = 0;
        }
    }
    Ok(wrap(gathered(&r, &src, shape)))
}

/// take(t, indices, axis): the slices of t at the given positions along size `axis`, in
/// that order (ONNX's Gather with a list of positions; -1 counts from the end).
pub fn take(t: &Tensor, indices: &Value, axis: &Value) -> TRes<Value> {
    let rank = t.shape.len();
    let axis = match axis {
        Value::Int(a) if *a >= 0 && (*a as usize) < rank => *a as usize,
        _ => return terr(format!("the axis is a whole number from 0 to {}", rank as i64 - 1)),
    };
    let size = t.shape[axis] as i64;
    let Value::List(l) = indices else { return terr("take() needs a list of positions, e.g. take(t, [0, 2], 0)") };
    let mut pos = vec![];
    for v in l.borrow().iter() {
        match v {
            Value::Int(i) if *i >= -size && *i < size => pos.push(if *i < 0 { (*i + size) as usize } else { *i as usize }),
            Value::Int(i) => return terr(format!("position {} is outside size {} ({})", i, axis, size)),
            _ => return terr("take() needs a list of positions, e.g. take(t, [0, 2], 0)"),
        }
    }
    let r = t.real();
    let outer: usize = r.shape[..axis].iter().product();
    let inner: usize = r.shape[axis + 1..].iter().product();
    let mut src = Vec::with_capacity(outer * pos.len() * inner);
    for o in 0..outer {
        for &p in &pos {
            let base = (o * r.shape[axis] + p) * inner;
            src.extend(base..base + inner);
        }
    }
    let mut shape = r.shape.clone();
    shape[axis] = pos.len();
    Ok(wrap(gathered(&r, &src, shape)))
}

/// The values of a plain tensor at the positions `src`, as a tensor of `shape` and the same type.
fn gathered(t: &Tensor, src: &[usize], shape: Vec<usize>) -> Tensor {
    // (from its own storage where that holds plain numbers: a tagged copy of every value
    // of t, for a few of them, took 16 bytes a value and most of the time)
    let at = t.offset;
    let data = match &*t.store.borrow() {
        Data::F64(v) => Data::F64(src.iter().map(|&i| v[at + i]).collect()),
        Data::F32(v) => Data::F32(src.iter().map(|&i| v[at + i]).collect()),
        Data::I64(v) => Data::I64(src.iter().map(|&i| v[at + i]).collect()),
        Data::I32(v) => Data::I32(src.iter().map(|&i| v[at + i]).collect()),
        Data::I8(v) => Data::I8(src.iter().map(|&i| v[at + i]).collect()),
        _ => return Tensor::new(t.dtype, shape, src.iter().map(|&i| t.get(i)).collect()),
    };
    Tensor::from_data(t.dtype, shape, data)
}

#[cfg(test)]
mod simd_tests {
    // The SIMD products (decision 148) give the scalar loops' bits: lengths not a whole
    // number of 4 or of quant8_rows' 512-value blocks, row counts not a whole number of 4.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n).map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.0
        }).collect()
    }

    #[test]
    fn ternary_products_follow_their_definition() {
        // decision 149: the fast path (aligned bytes, any number of columns) and the
        // general one (codes unpacked) against the definition written out plainly
        let (rows, k, g) = (7usize, 256usize, 64usize);
        let codes: Vec<i8> = values(rows * k, 3).iter().map(|v| ((v + 1.5) * 1.33) as i8 - 1).map(|c| c.clamp(-1, 2)).collect();
        let packed = super::pack2(&codes);
        let mut shifted = vec![0i8; 1];
        shifted.extend(&codes);
        let packed1 = super::pack2(&shifted);
        let sc: Vec<f32> = values(rows * k / g, 11).iter().map(|v| v * 0.02).collect();
        for &m in &[1usize, 3] {
            let b = values(k * m, 5 + m as u64);
            let want: Vec<f32> = (0..rows * m).map(|ij| {
                let (i, j) = (ij / m, ij % m);
                let mut s = 0.0f32;
                for gi in 0..k / g {
                    let mut l = [0f32; 4];
                    for t in 0..g / 4 {
                        for (lane, lv) in l.iter_mut().enumerate() {
                            let p = gi * g + 4 * t + lane;
                            *lv = *lv + codes[i * k + p] as f32 * b[p * m + j];
                        }
                    }
                    s = s + (((l[0] + l[1]) + l[2]) + l[3]) * sc[i * (k / g) + gi];
                }
                s
            }).collect();
            for (name, q) in [("aligned", super::QView::B2(&packed, 0)), ("unaligned", super::QView::B2(&packed1, 1))] {
                let got = super::ternary_times(q, &sc, k, g, &b, m, 0, rows);
                for (x, y) in got.iter().zip(&want) {
                    assert_eq!(x.to_bits(), y.to_bits(), "{} m = {}", name, m);
                }
            }
        }
    }

    #[test]
    fn wide_products_are_the_plain_sums() {
        // four rows at a time, eight columns at a time, in strips of columns (decision
        // 321): every place where a row, a column or a strip is left over
        for &(n, k, m) in &[(5, 3, 8), (17, 9, 224), (18, 31, 225), (19, 64, 337), (16, 40, 1000), (15, 7, 500), (4, 5, 9), (7, 2, 23), (6, 1, 30)] {
            let (a, b) = (values(n * k, 1 + k as u64), values(k * m, 3 + m as u64));
            let sc: Vec<f32> = values(n, 99).iter().map(|v| v.abs() * 0.01 + 0.001).collect();
            let q: Vec<i8> = a.iter().map(|v| (v * 40.0) as i8).collect();
            let real: Vec<f32> = q.iter().enumerate().map(|(i, v)| *v as f32 * sc[i / k]).collect();
            let t = |v: &[f32], s: &[usize]| super::Tensor::from_data(super::F32, s.to_vec(), super::Data::F32(v.to_vec()));
            let mut quant = super::Tensor::from_data(super::I8, vec![n, k], super::Data::I8(q));
            (quant.bits, quant.scale, quant.rows) = (Some(8), Some(1.0), Some(std::rc::Rc::new(sc)));
            for (left, w) in [(t(&a, &[n, k]), &a), (quant, &real)] {
                let Ok(super::Value::Tensor(got)) = super::matmul(&left, &t(&b, &[k, m])) else { panic!("no product") };
                let got = got.borrow().floats32();
                for i in 0..n {
                    for j in 0..m {
                        let s = (0..k).fold(0.0f32, |s, p| s + w[i * k + p] * b[p * m + j]);
                        assert_eq!(got[i * m + j].to_bits(), s.to_bits(), "{}x{}x{} at {}, {}", n, k, m, i, j);
                    }
                }
            }
        }
    }

    #[test]
    fn simd_products_are_the_scalar_ones() {
        for &(rows, k) in &[(4, 4), (5, 7), (8, 513), (11, 1030), (3, 9)] {
            let w = values(rows * k, 1 + k as u64);
            let x = values(k, 7 + rows as u64);
            let got = super::f32_times_vector(&w, k, &x, 0, rows);
            for r in 0..rows {
                let mut s = 0.0f32;
                for p in 0..k {
                    s = s + w[r * k + p] * x[p];
                }
                assert_eq!(got[r].to_bits(), s.to_bits(), "f32 row {} of {}x{}", r, rows, k);
            }
            let q: Vec<i8> = w.iter().map(|v| (v * 40.0) as i8).collect();
            let sc: Vec<f32> = values(rows, 99).iter().map(|v| v.abs() * 0.01 + 0.001).collect();
            let got8 = super::simd::quant8_rows(&q, &sc, k, &x, 0, rows);
            for r in 0..rows {
                let mut s = 0.0f32;
                for p in 0..k {
                    s = s + (q[r * k + p] as f32 * sc[r]) * x[p];
                }
                assert_eq!(got8[r].to_bits(), s.to_bits(), "8-bit row {} of {}x{}", r, rows, k);
            }
        }
    }
}
