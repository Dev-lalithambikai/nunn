//! Tensors for compiled Nunn programs: n-dimensional arrays of numbers with
//! numpy's number types and rules. The interpreter (interpreter/tensors.py) uses
//! numpy; this follows it exactly (same results, same printing, same messages):
//! type promotion, f32 and f16 arithmetic, wrapping whole numbers, pairwise
//! summation, broadcasting, 8-bit and 4-bit quantization.

use crate::runtime::{show, Value};
use crate::simd;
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
    for (two, b) in buf[at..].chunks_exact_mut(2).zip(&q[k / 2..k / 2 + pairs]) {
        two[0] = ((b << 4) as i8) >> 4;
        two[1] = (*b as i8) >> 4;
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
        let (a, b) = (self.offset, self.offset + self.size());
        match &*self.store.borrow() {
            Data::F64(v) => v[a..b].iter().map(|x| Num::F(*x)).collect(),
            Data::F32(v) => v[a..b].iter().map(|x| Num::F(*x as f64)).collect(),
            Data::I64(v) => v[a..b].iter().map(|x| Num::I(*x)).collect(),
            _ => (0..b - a).map(|i| self.get(i)).collect(),
        }
    }
    /// The values of an f32 tensor, or of one rounded to f32, without going through f64.
    fn floats32(&self) -> Vec<f32> {
        if let (None, None, Data::F32(v)) = (self.scale, &self.rows, &*self.store.borrow()) {
            return v[self.offset..self.offset + self.size()].to_vec();
        }
        self.real().floats().into_iter().map(|v| v as f32).collect()
    }
    pub fn floats(&self) -> Vec<f64> {
        let (a, b) = (self.offset, self.offset + self.size());
        match &*self.store.borrow() {
            Data::F64(v) => v[a..b].to_vec(),
            Data::F32(v) => v[a..b].iter().map(|x| *x as f64).collect(),
            _ => (0..b - a).map(|i| self.get(i).f()).collect(),
        }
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
        "zeros" if dt == F64 => Tensor::from_data(dt, dims, Data::F64(vec![0.0; n])),
        "zeros" if dt == F32 => Tensor::from_data(dt, dims, Data::F32(vec![0.0; n])),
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
    // a row of the result (its last size, or all of it when nothing repeats) at a time: from
    // each side a row starting at its own place, or one number for the whole row
    let plain = |sh: &[usize], s: &Side| matches!(s, Side::Num(_)) || sh == &out[..];
    let w = if plain(&sha, &sa) && plain(&shb, &sb) { total } else { *out.last().unwrap() };
    let outer = &out[..out.len().saturating_sub(1)];
    let place = |sh: &[usize], s: &Side| -> (usize, Vec<usize>) {
        match sh.split_last() {
            _ if plain(sh, s) => (if matches!(s, Side::Num(_)) { 1 } else { w }, vec![]),
            None => (1, vec![0; total / w.max(1)]),
            Some((last, rest)) => (*last, positions(rest, outer).into_iter().map(|p| p * last).collect()),
        }
    };
    let ((wa, pa), (wb, pb)) = (place(&sha, &sa), place(&shb, &sb));
    macro_rules! run {
        ($t:ty, $variant:ident, $wrap:ident) => {{
            fn both<T: Copy>(out: &mut Vec<T>, x: &[T], y: &[T], f: impl Fn(T, T) -> T) {
                match (x, y) {
                    (_, [y]) => out.extend(x.iter().map(|x| f(*x, *y))),
                    ([x], _) => out.extend(y.iter().map(|y| f(*x, *y))),
                    _ => out.extend(x.iter().zip(y).map(|(x, y)| f(*x, *y))),
                }
            }
            let num = |s: &Side| [if let Side::Num(n) = s { n.f() as $t } else { 0.0 }];
            let (na, nb) = (num(&sa), num(&sb));
            fn row<'r>(s: &'r Side, one: &'r [$t], p: &[usize], len: usize, at: usize) -> &'r [$t] {
                match s {
                    Side::$variant(v, _) => {
                        let from = p.get(at).copied().unwrap_or(at * len);
                        &v[from..from + len]
                    }
                    _ => one,
                }
            }
            let mut vals: Vec<$t> = Vec::with_capacity(total);
            for i in 0..if w == 0 { 0 } else { total / w } {
                let (x, y) = (row(&sa, &na, &pa, wa, i), row(&sb, &nb, &pb, wb, i));
                match op {
                    "+" => both(&mut vals, x, y, |x, y| x + y),
                    "-" => both(&mut vals, x, y, |x, y| x - y),
                    "*" => both(&mut vals, x, y, |x, y| x * y),
                    _ if y.contains(&0.0) => return Some(terr("division by zero inside a tensor")),
                    _ => both(&mut vals, x, y, |x, y| x / y),
                }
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

/// f(0), ..., f(n - 1), each on a thread of its own, f(0) on this one. The threads stay for
/// the next product: a model makes hundreds a token, and starting a thread takes as long as
/// a small one (decision 342).
fn in_parallel(n: usize, f: &(dyn Fn(usize) + Sync)) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc, Mutex};
    struct Job {
        f: &'static (dyn Fn(usize) + Sync),
        part: usize,
        left: &'static AtomicUsize,
        caller: std::thread::Thread,
    }
    /// Says that a job is done, also when it stops with a mistake.
    struct Done(&'static AtomicUsize, std::thread::Thread);
    impl Drop for Done {
        fn drop(&mut self) {
            // (the caller may go on, and `left` be gone, as soon as this is 0)
            if self.0.fetch_sub(1, Ordering::Release) == 1 {
                self.1.unpark();
            }
        }
    }
    /// Waits for all jobs, also when f(0) stops with a mistake: they use the caller's values.
    struct Wait<'a>(&'a AtomicUsize);
    impl Drop for Wait<'_> {
        fn drop(&mut self) {
            let mut turns = 0;
            while self.0.load(Ordering::Acquire) > 0 {
                turns += 1;
                if turns < LOOKS { std::hint::spin_loop() } else { std::thread::park() }
            }
        }
    }
    // how often to look before sleeping: some 20 microseconds, the pause between two products
    const LOOKS: usize = 1000;
    static WORKERS: Mutex<Vec<mpsc::Sender<Job>>> = Mutex::new(Vec::new());
    let left = AtomicUsize::new(0);
    let _wait = Wait(&left); // keeps f and left alive until every job is done, whatever happens
    let mut sent = 1;
    {
        let mut workers = WORKERS.lock().unwrap();
        for part in 1..n {
            if workers.len() < part {
                let (to, jobs) = mpsc::channel::<Job>();
                let work = move || loop {
                    let mut job = jobs.try_recv();
                    for _ in 0..LOOKS {
                        if job.is_ok() { break }
                        std::hint::spin_loop();
                        job = jobs.try_recv();
                    }
                    let Ok(job) = job.or_else(|_| jobs.recv()) else { return };
                    let _done = Done(job.left, job.caller);
                    (job.f)(job.part);
                };
                if std::thread::Builder::new().spawn(work).is_err() {
                    break; // no more threads to be had: this one does the parts left
                }
                workers.push(to);
            }
            left.fetch_add(1, Ordering::Relaxed);
            // (Wait: the borrow outlives every use)
            let (f, left) = unsafe {
                (std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f), &*(&left as *const AtomicUsize))
            };
            // (a worker ends only with the program, so the job is always taken)
            workers[part - 1].send(Job { f, part, left, caller: std::thread::current() }).unwrap();
            sent = part + 1;
        }
    }
    f(0);
    (sent..n).for_each(f);
}

/// The n result rows of m values of a product, `f(lo, hi, rows)` adding rows lo..hi to
/// zeros: split among the threads when there is enough work (`work` multiply-adds per row).
fn par_rows<T: Send + Default + Clone, F>(n: usize, m: usize, work: usize, f: F) -> Vec<T>
where
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    let mut out = vec![T::default(); n * m];
    let t = threads().min(n / 4).max(1);
    if t == 1 || m == 0 || n * work < (1 << 18) {
        f(0, n, &mut out);
        return out;
    }
    // (whole groups of rows for the widest vectors, unless there are few rows)
    let group = if n >= 64 * t { 32 } else { 4 };
    let chunk = n.div_ceil(t).div_ceil(group) * group;
    // each part is taken once, by the thread that works it out
    let parts: Vec<_> = out.chunks_mut(chunk * m).map(|rows| std::sync::Mutex::new(rows)).collect();
    in_parallel(parts.len(), &|i| {
        let mut rows = parts[i].lock().unwrap();
        let n = rows.len() / m;
        f(i * chunk, i * chunk + n, &mut rows);
    });
    drop(parts);
    out
}

/// A matrix an f32 product reads, as plain slices that several threads can read at once:
/// f32 values, or stored integers with one scale for each `per` of them.
#[derive(Clone, Copy)]
enum Side32<'a> {
    Real(&'a [f32]),
    Quant(QView<'a>, &'a [f32], usize),
}

impl Side32<'_> {
    /// Rows lo..hi of k values, their values from..to: where they are, or in `buf`; and how
    /// far they are apart.
    fn rows<'b>(&'b self, k: usize, lo: usize, hi: usize, from: usize, to: usize, buf: &'b mut Vec<f32>) -> (&'b [f32], usize) {
        let (q, scales, per) = match self {
            Side32::Real(v) => return (&v[lo * k + from..], k),
            Side32::Quant(q, scales, per) => (q, scales, *per),
        };
        let w = to - from;
        buf.resize((hi - lo) * w, 0.0);
        let mut codes = Vec::new();
        for (i, row) in (lo..hi).zip(buf.chunks_exact_mut(w)) {
            let (mut at, end) = (i * k + from, i * k + to);
            let mut row = row;
            while at < end {
                let n = (per - at % per).min(end - at);
                let (now, rest) = row.split_at_mut(n);
                simd::scaled(simd::Width::best(), q.row(at, n, &mut codes), scales[at / per], now);
                (row, at) = (rest, at + n);
            }
        }
        (buf, w)
    }
}

/// Rows lo..hi of a [n, k] · b [k, m], added to out: every sum over p in order, for a few
/// hundred p at a time (a panel of b then stays in the cache) and `rows` rows of a.
fn f32_product(w: simd::Width, a: Side32, b: Side32, k: usize, m: usize, lo: usize, hi: usize, out: &mut [f32]) {
    let (mut abuf, mut bbuf) = (Vec::new(), Vec::new());
    if let (true, Side32::Quant(q, scales, per)) = (m <= simd::FEW, a) {
        // weights times a few columns, 32 rows at a time, from end to end: straight from
        // where they are stored if simd::stored can, through abuf if not
        let bs = b.rows(m, 0, k, 0, m, &mut bbuf).0;
        for i in (lo..hi).step_by(32) {
            let end = (i + 32).min(hi);
            let out = &mut out[(i - lo) * m..(end - lo) * m];
            let mut p = 0;
            while p < k {
                // (a stretch in which every row has one scale)
                let to = if k % per == 0 { p + per } else { k };
                let mut done = p;
                if k % per == 0 || per % k == 0 {
                    let mut sc = [0.0; 32];
                    for (r, sc) in sc[..end - i].iter_mut().enumerate() {
                        *sc = scales[((i + r) * k + p) / per];
                    }
                    done += match q {
                        QView::B8(q) => simd::stored(w, 8, simd::bytes(&q[i * k + p..]), k, end - i, to - p, &sc, &bs[p * m..], m, out),
                        QView::B4(q, o) if (o + i * k + p) % 2 == 0 && k % 2 == 0 =>
                            2 * simd::stored(w, 4, &q[(o + i * k + p) / 2..], k / 2, end - i, (to - p) / 2, &sc, &bs[p * m..], m, out),
                        _ => 0,
                    };
                }
                if done < to {
                    let (rows, sa) = a.rows(k, i, end, done, to, &mut abuf);
                    simd::Real::add_product(w, rows, sa, end - i, to - done, &bs[done * m..], m, m, out);
                }
                p = to;
            }
        }
        return;
    }
    // (rows of f32 for a few columns are read from one end to the other)
    let (step, rows) = if m <= simd::FEW { (k.max(1), 32) } else { (simd::KC, 256) };
    for p in (0..k).step_by(step) {
        let to = (p + step).min(k);
        let (bs, sb) = b.rows(m, p, to, 0, m, &mut bbuf);
        for i in (lo..hi).step_by(rows) {
            let end = (i + rows).min(hi);
            let (as_, sa) = a.rows(k, i, end, p, to, &mut abuf);
            simd::Real::add_product(w, as_, sa, end - i, to - p, bs, sb, m, &mut out[(i - lo) * m..(end - lo) * m]);
        }
    }
}

/// The same for f64 values.
fn f64_product(w: simd::Width, a: &[f64], b: &[f64], k: usize, m: usize, lo: usize, hi: usize, out: &mut [f64]) {
    let step = if m <= simd::FEW { k.max(1) } else { simd::KC };
    for p in (0..k).step_by(step) {
        for i in (lo..hi).step_by(256) {
            let end = (i + 256).min(hi);
            simd::Real::add_product(w, &a[i * k + p..], k, end - i, step.min(k - p), &b[p * m..], m, m, &mut out[(i - lo) * m..(end - lo) * m]);
        }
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
fn ternary_times(q: QView, rows: &[f32], k: usize, g: usize, rb: &[f32], m: usize, lo: usize, hi: usize, out: &mut [f32]) {
    let groups = k / g;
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
            return;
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
}

/// The one scale of a tensor quantized as a whole.
fn scale_of(x: &F32Src) -> [f32; 1] {
    [if let F32Src::Quant(_, s) = x { *s } else { 1.0 }]
}

/// What a product reads of x (`one`: its scale_of).
fn side<'a>(x: &'a F32Src, one: &'a [f32]) -> Side32<'a> {
    match x {
        F32Src::Shared(v) => Side32::Real(v),
        F32Src::Own(v) => Side32::Real(v),
        F32Src::Quant(q, _) => Side32::Quant(q.view(), one, usize::MAX),
        F32Src::QuantRows(q, rows, per) => Side32::Quant(q.view(), rows, *per),
    }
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
    if dt == F32 {
        // a plain sum of products in order, in f32: no fused multiply-add, no reordering
        let (xa, xb) = (f32_src(a), f32_src(b));
        let (one_a, one_b) = (scale_of(&xa), scale_of(&xb));
        let (sa, sb) = (side(&xa, &one_a), side(&xb, &one_b));
        let v = match (sa, sb, &xa, &xb) {
            // ternary weights add in an order of their own (decision 149)
            (Side32::Quant(q @ QView::B2(..), rows, g), Side32::Real(rb), F32Src::QuantRows(..), F32Src::Shared(_)) if g % 4 == 0 && k % g == 0 =>
                par_rows(n, m, k * m, |lo, hi, out| ternary_times(q, rows, k, g, rb, m, lo, hi, out)),
            _ => par_rows(n, m, k * m, |lo, hi, out| f32_product(simd::Width::best(), sa, sb, k, m, lo, hi, out)),
        };
        return Ok(wrap(Tensor::from_data(F32, shape, Data::F32(v))));
    }
    let mut vals = Vec::with_capacity(n * m);
    if dt.is_float() {
        // a plain sum of products in order: no fused multiply-add, no reordering
        let (xa, xb) = (floats_as(a, dt), floats_as(b, dt));
        if dt == F64 {
            let (fa, fb): (&[f64], &[f64]) = (&xa[..], &xb[..]);
            let v = par_rows(n, m, k * m, |lo, hi, out| f64_product(simd::Width::best(), fa, fb, k, m, lo, hi, out));
            return Ok(wrap(Tensor::from_data(F64, shape, Data::F64(v))));
        }
        // f16: every product and sum in f32, in order, as the f32 kernels add them; rounded
        // to f16 once, at the end
        let narrow = |x: &[f64]| x.iter().map(|v| *v as f32).collect::<Vec<f32>>();
        let (fa, fb) = (narrow(&xa), narrow(&xb));
        let v = par_rows(n, m, k * m, |lo, hi, out| f32_product(simd::Width::best(), Side32::Real(&fa), Side32::Real(&fb), k, m, lo, hi, out));
        vals.extend(v.into_iter().map(|s| Num::F(round_f(dt, s as f64))));
    } else {
        let (ia, ib) = (a.real().ints(), b.real().ints());
        let largest = |x: &[i64]| x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) as u128;
        if largest(&ia) * largest(&ib) <= i64::MAX as u128 / k.max(1) as u128 {
            // no sum can leave i64: plain additions, row of b after row of b, not down its columns
            let v: Vec<i64> = par_rows(n, m, k * m, |lo, hi, out| {
                for (i, sums) in (lo..hi).zip(out.chunks_mut(m.max(1))) {
                    for (p, u) in ia[i * k..(i + 1) * k].iter().enumerate() {
                        sums.iter_mut().zip(&ib[p * m..(p + 1) * m]).for_each(|(s, w)| *s += u * w);
                    }
                }
            });
            for s in v {
                vals.push(Num::I(fits(dt, s as i128)?));
            }
        } else {
            for i in 0..n {
                for j in 0..m {
                    let v = (0..k).try_fold(0i128, |s, p| s.checked_add(ia[i * k + p] as i128 * ib[p * m + j] as i128));
                    let Some(v) = v else { return no_fit(dt, "the result") };
                    vals.push(Num::I(fits(dt, v)?));
                }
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
    if let Value::Tensor(x) = v {
        // decimals of the same type: from storage to storage (which may be the same one)
        let x = x.borrow();
        if x.dtype == t.dtype && x.scale.is_none() && x.shape == target {
            let w = x.size();
            let (from, at) = (x.offset, t.offset + i * w);
            if Rc::ptr_eq(&x.store, &t.store) {
                match &mut *t.store.borrow_mut() {
                    Data::F64(d) => return Ok(d.copy_within(from..from + w, at)),
                    Data::F32(d) => return Ok(d.copy_within(from..from + w, at)),
                    _ => {}
                }
            } else {
                match (&mut *t.store.borrow_mut(), &*x.store.borrow()) {
                    (Data::F64(d), Data::F64(r)) => return Ok(d[at..at + w].copy_from_slice(&r[from..from + w])),
                    (Data::F32(d), Data::F32(r)) => return Ok(d[at..at + w].copy_from_slice(&r[from..from + w])),
                    _ => {}
                }
            }
        }
    }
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
            let out = par_rows(v.len(), 1, 8, |lo, hi, out| for (o, x) in out.iter_mut().zip(&v[lo..hi]) { *o = f(*x as f64) as f32 });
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
                if fdt == F32 {
                    // (the same, without asking for each value what is to be done)
                    let e: Vec<f64> = row.iter().map(|x| ((*x as f32 - top as f32) as f64).exp() as f32 as f64).collect();
                    let s = pairwise(&e, true) as f32;
                    out.extend(e.iter().map(|x| if s == 0.0 { f64::NAN } else { (*x as f32 / s) as f64 }));
                    continue;
                }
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
    use super::*;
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
                let mut got = vec![0f32; rows * m];
                super::ternary_times(q, &sc, k, g, &b, m, 0, rows, &mut got);
                for (x, y) in got.iter().zip(&want) {
                    assert_eq!(x.to_bits(), y.to_bits(), "{} m = {}", name, m);
                }
            }
        }
    }

    #[test]
    fn stored_weights_give_the_plain_sums() {
        // 8 and 4 bits, a scale a row, a group or one in all, at every vector width; scales
        // that are zero, negative, infinite, NaN, subnormal or nearly so
        use super::{simd, QView, Side32};
        let strange = [0.0, -0.0, f32::INFINITY, f32::NAN, 1e-40, 1e-30, -1e-27, 3e37, -0.5];
        for w in simd::Width::all() {
            for &(n, k) in &[(1, 40), (3, 64), (4, 16), (5, 17), (8, 96), (15, 32), (16, 48), (17, 34), (31, 100), (32, 128), (33, 250), (70, 160)] {
                for per in [k, 32, n * k, 24, 7] {
                    for (m, odd) in [(1, false), (1, true), (2, false), (3, true), (4, false), (5, false), (8, false), (9, false)] {
                        let q: Vec<i8> = values(n * k, 1 + k as u64).iter().map(|v| (v * 85.0) as i8).collect();
                        let q4: Vec<i8> = q.iter().map(|v| v >> 4).collect();
                        let mut sc: Vec<f32> = values((n * k).div_ceil(per), 99).iter().map(|v| v * 0.01).collect();
                        if odd {
                            for (i, s) in sc.iter_mut().enumerate().filter(|(i, _)| i % 3 == 1) {
                                *s = strange[i / 3 % strange.len()];
                            }
                        }
                        let b = values(k * m, 3 + m as u64);
                        let mut shifted = vec![3i8];
                        shifted.extend(&q4);
                        let (even, uneven) = (super::pack4(&q4), super::pack4(&shifted));
                        for (what, view, vals) in [("8 bits", QView::B8(&q), &q), ("4 bits", QView::B4(&even, 0), &q4), ("4 bits, uneven", QView::B4(&uneven, 1), &q4)] {
                            let (lo, hi) = (n / 3, n);
                            let mut got = vec![0f32; (hi - lo) * m];
                            super::f32_product(w, Side32::Quant(view, &sc, per), Side32::Real(&b), k, m, lo, hi, &mut got);
                            for (at, g) in got.iter().enumerate() {
                                let (i, j) = (lo + at / m, at % m);
                                let s = (0..k).fold(0.0f32, |s, p| s + (vals[i * k + p] as f32 * sc[(i * k + p) / per]) * b[p * m + j]);
                                assert!(g.to_bits() == s.to_bits() || (g.is_nan() && s.is_nan()), "{:?} {} {}x{}x{} a scale for {}: {}, {}", w, what, n, k, m, per, i, j);
                            }
                        }
                    }
                }
            }
        }
    }

    /// cargo test --release stored_speeds -- --ignored --nocapture
    #[test]
    #[ignore]
    fn stored_speeds() {
        use super::{simd, QView, Side32};
        const BIG: usize = 600_000; // more than the largest cache holds
        let (q8, q4) = (vec![5i8; BIG * 576], vec![0x35u8; BIG * 288]);
        for (what, view, per) in [("8 bits", QView::B8(&q8), 576), ("4 bits", QView::B4(&q4, 0), 576), ("8 bits, groups of 32", QView::B8(&q8), 32), ("4 bits, groups of 32", QView::B4(&q4, 0), 32)] {
            let sc = vec![0.01f32; BIG * 576 / per];
            for (n, m) in [(BIG, 1), (128, 1), (128, 4)] {
                let b = values(576 * m, 3);
                print!("{:22} {:5} x 576 x {}", what, n, m);
                for w in simd::Width::all() {
                    let mut out = vec![0f32; n * m];
                    let (mut best, times) = (f64::MAX, 20_000_000 / (n * m * 576) + 1);
                    for _ in 0..5 {
                        let t = std::time::Instant::now();
                        for _ in 0..times {
                            super::f32_product(w, Side32::Quant(view, &sc, per), Side32::Real(&b), 576, m, 0, n, std::hint::black_box(&mut out));
                        }
                        best = best.min(t.elapsed().as_secs_f64() / times as f64);
                    }
                    print!("  {:?} {:.1}", w, (n * m * 576) as f64 / best / 1e9);
                }
                println!();
            }
        }
    }

    #[test]
    fn f16_and_integer_products_are_the_plain_sums() {
        // (sizes with more than one thread's work, one column, and integers near i64's end)
        for &(n, k, m) in &[(1, 7, 1), (9, 5, 3), (70, 300, 65), (300, 513, 1)] {
            for (dt, scale) in [(F16, 3.0), (I64, 100.0), (I64, 3e8), (I32, 9.0)] {
                let make = |len: usize, seed| values(len, seed).into_iter()
                    .map(|v| if v.is_finite() { (v as f64 * scale).clamp(-scale, scale) } else { 1.0 });
                let num = |v: f64| if dt == F16 { Num::F(round_to(F16, v)) } else { Num::I(v as i64) };
                let a = Tensor::new(dt, vec![n, k], make(n * k, 1).map(num).collect());
                let b = Tensor::new(dt, vec![k, m], make(k * m, 2).map(num).collect());
                let want: Result<Vec<f64>, ()> = (0..n * m).map(|x| {
                    let (i, j) = (x / m, x % m);
                    if dt == F16 {
                        let s = (0..k).fold(0.0f32, |s, p| s + a.get(i * k + p).f() as f32 * b.get(p * m + j).f() as f32);
                        Ok(round_to(F16, s as f64))
                    } else {
                        let s: i128 = (0..k).map(|p| {
                            let (Num::I(u), Num::I(w)) = (a.get(i * k + p), b.get(p * m + j)) else { unreachable!() };
                            u as i128 * w as i128
                        }).sum();
                        fits(dt, s).map(|v| v as f64).map_err(|_| ())
                    }
                }).collect();
                match (matmul(&a, &b), want) {
                    (Ok(Value::Tensor(c)), Ok(want)) => {
                        let got = c.borrow().floats();
                        assert!(got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()), "{dt:?} {n} {k} {m}");
                    }
                    (got, want) => assert!(got.is_err() && want.is_err(), "{dt:?} {n} {k} {m}"),
                }
            }
        }
    }

    #[test]
    fn products_are_the_plain_sums() {
        // through matmul: blocks of rows and of 256 values of a row, one thread and more
        // (decisions 321 and 340); f32, 8 and 4 bits with a scale a row, a group or one in all
        for &(n, k, m) in &[(5, 3, 8), (17, 9, 224), (259, 257, 50), (20, 300, 270), (16, 40, 1000), (4, 6, 9), (7, 2, 23), (6, 1, 30),
                            (33, 514, 1), (140, 300, 1), (37, 260, 2), (9, 512, 3), (70, 258, 4), (1, 600, 1), (3, 600, 70), (128, 576, 64)] {
            let (a, b) = (values(n * k, 1 + k as u64), values(k * m, 3 + m as u64));
            let t = |v: &[f32], s: &[usize]| super::Tensor::from_data(super::F32, s.to_vec(), super::Data::F32(v.to_vec()));
            let check = |left: &super::Tensor, right: &super::Tensor, w: &[f32], x: &[f32], what: &str| {
                let Ok(super::Value::Tensor(got)) = super::matmul(left, right) else { panic!("no product") };
                let got = got.borrow().floats32();
                for i in 0..n {
                    for j in 0..m {
                        let s = (0..k).fold(0.0f32, |s, p| s + w[i * k + p] * x[p * m + j]);
                        assert_eq!(got[i * m + j].to_bits(), s.to_bits(), "{} {}x{}x{} at {}, {}", what, n, k, m, i, j);
                    }
                }
            };
            check(&t(&a, &[n, k]), &t(&b, &[k, m]), &a, &b, "f32");
            let quant = |v: &[f32], shape: [usize; 2], bits: u8, per: usize| {
                let q: Vec<i8> = v.iter().map(|v| if bits == 8 { (v * 40.0) as i8 } else { (v * 5.0) as i8 }).collect();
                let sc: Vec<f32> = values(v.len().div_ceil(per), 99).iter().map(|v| v.abs() * 0.01 + 0.001).collect();
                let real: Vec<f32> = q.iter().enumerate().map(|(i, v)| *v as f32 * sc[i / per]).collect();
                let data = if bits == 8 { super::Data::I8(q) } else { super::Data::I4(super::pack4(&q)) };
                let mut t = super::Tensor::from_data(super::I8, shape.to_vec(), data);
                (t.bits, t.scale) = (Some(bits), Some(sc[0] as f64));
                if per < v.len() {
                    t.rows = Some(std::rc::Rc::new(sc));
                }
                (t, real)
            };
            for bits in [8, 4] {
                for per in [k, if k % 2 == 0 { k / 2 } else { k }, n * k] {
                    let (q, real) = quant(&a, [n, k], bits, per);
                    check(&q, &t(&b, &[k, m]), &real, &b, &format!("{} bits, a scale for {}", bits, per));
                }
                let (q, real) = quant(&b, [k, m], bits, m);
                check(&t(&a, &[n, k]), &q, &a, &real, &format!("{} bits on the right", bits));
            }
        }
    }
}
