//! Model weights: the safetensors format, read and written without outside crates,
//! exactly as interpreter/weights.py does (same maps, same messages, same bytes).
//!
//! read("model.safetensors") gives a map from each tensor's name to the tensor, in
//! the file's order; write("model.safetensors", map) saves a map of tensors. The file
//! is a little-endian u64 header length, a JSON header (dtype, shape and byte range of
//! each tensor), then the raw values. BF16 loads as f32, I16, U8 and U16 as i32.

use crate::runtime::Value;
use crate::tensor::{wrap, DType, Data, TErr, Tensor};

const BAD: &str = "this is not a safetensors file";
const BAD_HINT: &str = "a .safetensors file starts with its header's length and a JSON header";

fn bad<T>() -> Result<T, TErr> {
    Err((BAD.into(), Some(BAD_HINT.into())))
}

// ------------------------------------------------------------------ a small JSON reader

enum J {
    Obj(Vec<(String, J)>),
    Arr(Vec<J>),
    Str(String),
    Num(f64),
    Other,
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Option<()> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Some(())
        } else {
            None
        }
    }
    fn value(&mut self) -> Option<J> {
        self.ws();
        match *self.s.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut out: Vec<(String, J)> = vec![];
                if self.eat(b'}').is_some() {
                    return Some(J::Obj(out));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.eat(b':')?;
                    let v = self.value()?;
                    // a repeated key keeps its first place and its last value (Python's dict)
                    match out.iter_mut().find(|(x, _)| *x == k) {
                        Some(slot) => slot.1 = v,
                        None => out.push((k, v)),
                    }
                    if self.eat(b',').is_some() {
                        continue;
                    }
                    self.eat(b'}')?;
                    return Some(J::Obj(out));
                }
            }
            b'[' => {
                self.i += 1;
                let mut out = vec![];
                if self.eat(b']').is_some() {
                    return Some(J::Arr(out));
                }
                loop {
                    out.push(self.value()?);
                    if self.eat(b',').is_some() {
                        continue;
                    }
                    self.eat(b']')?;
                    return Some(J::Arr(out));
                }
            }
            b'"' => Some(J::Str(self.string()?)),
            b't' | b'f' | b'n' => {
                for w in [&b"true"[..], b"false", b"null"] {
                    if self.s[self.i..].starts_with(w) {
                        self.i += w.len();
                        return Some(J::Other);
                    }
                }
                None
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                std::str::from_utf8(&self.s[start..self.i]).ok()?.parse::<f64>().ok().map(J::Num)
            }
        }
    }
    fn string(&mut self) -> Option<String> {
        if self.s.get(self.i) != Some(&b'"') {
            return None;
        }
        self.i += 1;
        let mut buf: Vec<u8> = vec![];
        loop {
            let c = *self.s.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(buf).ok(),
                b'\\' => {
                    let e = *self.s.get(self.i)?;
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code) && self.s[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                code = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                            }
                            char::from_u32(code)?
                        }
                        _ => return None,
                    };
                    buf.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                }
                _ => buf.push(c),
            }
        }
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }
}

// ------------------------------------------------------------------ number formats

fn f16_to_f64(h: u16) -> f64 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f64;
    sign * match exp {
        0 => frac * 2f64.powi(-24),
        31 => {
            if frac == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + frac / 1024.0) * 2f64.powi(exp - 15),
    }
}

/// An f16 value (already rounded to f16) as its bits.
fn f64_to_f16(x: f64) -> u16 {
    let sign: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7e00;
    }
    if a.is_infinite() {
        return sign | 0x7c00;
    }
    if a == 0.0 {
        return sign;
    }
    if a < 2f64.powi(-14) {
        return sign | (a / 2f64.powi(-24)).round() as u16;
    }
    let mut e = a.log2().floor() as i32;
    if 2f64.powi(e) > a {
        e -= 1;
    }
    if 2f64.powi(e + 1) <= a {
        e += 1;
    }
    let frac = ((a / 2f64.powi(e) - 1.0) * 1024.0).round() as u16;
    sign | (((e + 15) as u16) << 10) | frac
}

/// (width in bytes, the Nunn type it loads as)
fn load_type(dt: &str) -> Option<(usize, DType)> {
    Some(match dt {
        "F64" => (8, DType::F64),
        "F32" => (4, DType::F32),
        "F16" => (2, DType::F16),
        "BF16" => (2, DType::F32),
        "I64" => (8, DType::I64),
        "I32" => (4, DType::I32),
        "I8" => (1, DType::I8),
        "I16" => (2, DType::I32),
        "U8" => (1, DType::I32),
        "U16" => (2, DType::I32),
        _ => return None,
    })
}

// ------------------------------------------------------------------ read and write

/// (quantize: 2 keeps a GGUF file's ternary matrices in their 2 bits and reads every other
/// tensor as it is.)
/// read("model.safetensors"), or with `quantize` (8 or 4) read(path, quantize: 8): every
/// decimal tensor with two or more dimensions is quantized per row as it is read, so a
/// model never needs its full-width weights in memory. Tensors are read from the file
/// one at a time, not the whole file at once.
/// A file read with read(path, sha512: h): every byte the reader is given goes through
/// SHA-512 in order, and finish() reads the rest of the file and compares the hash, so
/// what was loaded is exactly the bytes that were checked (a file changed between its
/// signature check and its loading is refused). The readers go through a file's parts
/// in order for this: a seek forward reads the bytes between (and hashes them), a seek
/// back makes the check fail. Without a hash it is the file itself.
pub struct Checked<R> {
    r: R,
    h: Option<crate::sha512::Hasher>,
    pos: u64,
    back: bool,
}

impl<R: std::io::Read + std::io::Seek> Checked<R> {
    pub fn new(r: R, checked: bool) -> Self {
        Checked { r, h: checked.then(crate::sha512::Hasher::default), pos: 0, back: false }
    }
    /// The SHA-512 of the whole file as it was read, or None when it was not read in order.
    pub fn finish(mut self) -> std::io::Result<Option<[u8; 64]>> {
        if self.h.is_none() {
            return Ok(None);
        }
        std::io::copy(&mut self, &mut std::io::sink())?;
        if self.back {
            return Ok(None);
        }
        Ok(self.h.take().map(|h| h.finish()))
    }
}

impl<R: std::io::Read> std::io::Read for Checked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.r.read(buf)?;
        if let Some(h) = &mut self.h {
            h.update(&buf[..n]);
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: std::io::Read + std::io::Seek> std::io::Seek for Checked<R> {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        use std::io::Read;
        match to {
            std::io::SeekFrom::Start(p) if self.h.is_some() && p >= self.pos => {
                let skip = p - self.pos;
                std::io::copy(&mut self.by_ref().take(skip), &mut std::io::sink())?;
                Ok(self.pos)
            }
            _ => {
                if self.h.is_some() {
                    self.back = true;
                }
                self.pos = self.r.seek(to)?;
                Ok(self.pos)
            }
        }
    }
}

pub const NOT_CHECKED: (&str, &str) = ("this file is not the one that was checked (its SHA-512 differs)",
                                   "it changed after its hash was taken: check its signature again");

/// The result of reading a Checked file, after the rest of it has been hashed.
fn checked_result<R: std::io::Read + std::io::Seek>(file: Checked<R>, expect: Option<&[u8; 64]>, name: &str,
                                                    v: Result<Value, TErr>) -> Result<Value, TErr> {
    let Some(want) = expect else { return v };
    let got = file.finish().map_err(|e| (format!("could not read {} ({})", name, e), None))?;
    if got.as_ref() != Some(want) {
        return Err((NOT_CHECKED.0.into(), Some(NOT_CHECKED.1.into())));
    }
    v
}

pub fn read(path: &std::path::Path, name: &str, quantize: Option<u8>, expect: Option<&[u8; 64]>)
            -> Result<Value, TErr> {
    let ioerr = |e: std::io::Error| (format!("could not read {} ({})", name, e), None);
    let file = std::fs::File::open(path).map_err(ioerr)?;
    let size = file.metadata().map_err(ioerr)?.len();
    let mut file = Checked::new(std::io::BufReader::new(file), expect.is_some());
    let v = read_from(&mut file, size, name, quantize);
    checked_result(file, expect, name, v)
}

/// A .safetensors file from anything that reads and seeks (a file, or the bytes of a
/// sealed file in memory).
pub fn read_from<R: std::io::Read + std::io::Seek>(file: &mut R, size: u64, name: &str, quantize: Option<u8>)
                                                   -> Result<Value, TErr> {
    use std::io::SeekFrom;
    let ioerr = |e: std::io::Error| (format!("could not read {} ({})", name, e), None);
    if size < 8 {
        return bad();
    }
    let mut len8 = [0u8; 8];
    file.read_exact(&mut len8).map_err(ioerr)?;
    let n = u64::from_le_bytes(len8);
    if n > size - 8 {
        return bad();
    }
    let n = n as usize;
    let mut head = vec![0u8; n];
    file.read_exact(&mut head).map_err(ioerr)?;
    let body_len = (size - 8) as usize - n;
    let Some(J::Obj(header)) = (|| {
        let text = std::str::from_utf8(&head).ok()?;
        let mut p = P { s: text.as_bytes(), i: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.s.len() {
            return None;
        }
        Some(v)
    })() else {
        return bad();
    };
    // first every entry is checked, in the header's order; then the tensors are read in
    // the order of their bytes (one pass through the file, which read(path, sha512: h)
    // needs), and given back in the header's order
    let mut plan = vec![];
    for (key, info) in header {
        if key == "__metadata__" {
            continue;
        }
        let missing = || -> Result<Value, TErr> {
            Err((format!("tensor '{}' in {} has no dtype, shape or data_offsets", key, name), Some(BAD_HINT.into())))
        };
        let J::Obj(fields) = info else { return missing() };
        let get = |f: &str| fields.iter().find(|(k, _)| k == f).map(|(_, v)| v);
        let (Some(dt), Some(shape), Some(offs)) = (get("dtype"), get("shape"), get("data_offsets")) else {
            return missing();
        };
        let (J::Str(dt), J::Arr(shape), J::Arr(offs)) = (dt, shape, offs) else { return bad() };
        let Some((width, ntype)) = load_type(dt) else {
            return Err((format!("tensor '{}' in {} has number type {}, which Nunn cannot load", key, name, dt),
                        Some("Nunn loads F64, F32, F16, BF16, I64, I32, I16, I8, U16 and U8".into())));
        };
        let mut dims = vec![];
        for d in shape {
            match d {
                J::Num(x) if *x >= 0.0 && x.fract() == 0.0 => dims.push(*x as usize),
                _ => return bad(),
            }
        }
        let [J::Num(start), J::Num(end)] = offs.as_slice() else { return bad() };
        let count: usize = dims.iter().product();
        let (start, end) = (*start, *end);
        if !(0.0 <= start && start <= end && end <= body_len as f64) || (end - start) as usize != count * width {
            return Err((format!("tensor '{}' in {} does not fit its shape {}", key, name,
                                crate::tensor::shape_text(&dims)), Some("its data_offsets must hold exactly as many values as its shape".into())));
        }
        plan.push((plan.len(), key, dt.clone(), dims, width, ntype, start as u64));
    }
    let mut order: Vec<usize> = (0..plan.len()).collect();
    order.sort_by_key(|&i| plan[i].6);
    let mut out: Vec<(usize, (Value, Value))> = vec![];
    for i in order {
        let (slot, key, dt, dims, width, ntype, start) = plan[i].clone();
        let count: usize = dims.iter().product();
        file.seek(SeekFrom::Start(8 + n as u64 + start)).map_err(ioerr)?;
        if let (Some(bits @ (8 | 4)), true, true) = (quantize, dims.len() >= 2, ntype.is_float()) {
            // quantized as it is read, one row at a time: the full-width values are never
            // all in memory
            let cols: usize = dims[1..].iter().product();
            let mut raw = vec![0u8; cols * width];
            let dt = dt.clone();
            let t = crate::tensor::quantize_rows_with(dims, bits, |_, row: &mut [f32]| {
                file.read_exact(&mut raw).map_err(ioerr)?;
                for (c, x) in row.iter_mut().enumerate() {
                    let b = &raw[c * width..(c + 1) * width];
                    *x = match dt.as_str() {
                        "F64" => f64::from_le_bytes(b.try_into().unwrap()) as f32,
                        "F32" => f32::from_le_bytes(b.try_into().unwrap()),
                        "BF16" => f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16),
                        _ => f16_to_f64(u16::from_le_bytes(b.try_into().unwrap())) as f32,
                    };
                }
                Ok(())
            })?;
            out.push((slot, (Value::text(&key), wrap(t))));
            continue;
        }
        let mut bytes = vec![0u8; count * width];
        file.read_exact(&mut bytes).map_err(ioerr)?;
        let at = |i: usize| &bytes[i * width..(i + 1) * width];
        let u16_at = |i: usize| u16::from_le_bytes(at(i).try_into().unwrap());
        let data = match dt.as_str() {
            "F64" => Data::F64((0..count).map(|i| f64::from_le_bytes(at(i).try_into().unwrap())).collect()),
            "F32" => Data::F32((0..count).map(|i| f32::from_le_bytes(at(i).try_into().unwrap())).collect()),
            "BF16" => Data::F32((0..count).map(|i| f32::from_bits((u16_at(i) as u32) << 16)).collect()),
            "F16" => Data::F32((0..count).map(|i| f16_to_f64(u16_at(i)) as f32).collect()),
            "I64" => Data::I64((0..count).map(|i| i64::from_le_bytes(at(i).try_into().unwrap())).collect()),
            "I32" => Data::I32((0..count).map(|i| i32::from_le_bytes(at(i).try_into().unwrap())).collect()),
            "I16" => Data::I32((0..count).map(|i| i16::from_le_bytes(at(i).try_into().unwrap()) as i32).collect()),
            "U16" => Data::I32((0..count).map(|i| u16_at(i) as i32).collect()),
            "U8" => Data::I32((0..count).map(|i| at(i)[0] as i32).collect()),
            _ => Data::I8((0..count).map(|i| at(i)[0] as i8).collect()),
        };
        drop(bytes);
        out.push((slot, (Value::text(&key), wrap(Tensor::from_data(ntype, dims, data)))));
    }
    out.sort_by_key(|x| x.0);
    Ok(Value::map(out.into_iter().map(|x| x.1).collect()))
}

fn json_text(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The bytes of a .safetensors file holding a map of tensors.
pub fn to_bytes(v: &Value) -> Result<Vec<u8>, TErr> {
    let not_map = || -> Result<Vec<u8>, TErr> {
        Err(("a .safetensors file holds a map of tensors".into(),
             Some("e.g. write(\"model.safetensors\", {\"w\": w, \"b\": b})".into())))
    };
    let Value::Map(m) = v else { return not_map() };
    let m = m.borrow();
    if !m.iter().all(|(_, t)| matches!(t, Value::Tensor(_))) {
        return not_map();
    }
    if !m.iter().all(|(k, _)| matches!(k, Value::Text(_))) {
        return Err(("the names in a .safetensors file must be text".into(), None));
    }
    let mut header = String::from("{");
    let mut body: Vec<u8> = vec![];
    for (i, (k, t)) in m.iter().enumerate() {
        let (Value::Text(k), Value::Tensor(t)) = (k, t) else { unreachable!() };
        let t = t.borrow();
        if t.scale.is_some() {
            return Err((format!("tensor '{}' is quantized", k), Some("dequantize() it first".into())));
        }
        let start = body.len();
        let tag = match t.dtype {
            DType::F64 => { t.floats().iter().for_each(|x| body.extend_from_slice(&x.to_le_bytes())); "F64" }
            DType::F32 => { t.floats().iter().for_each(|x| body.extend_from_slice(&(*x as f32).to_le_bytes())); "F32" }
            DType::F16 => { t.floats().iter().for_each(|x| body.extend_from_slice(&f64_to_f16(*x).to_le_bytes())); "F16" }
            DType::I64 => { t.ints().iter().for_each(|x| body.extend_from_slice(&x.to_le_bytes())); "I64" }
            DType::I32 => { t.ints().iter().for_each(|x| body.extend_from_slice(&(*x as i32).to_le_bytes())); "I32" }
            DType::I8 => { t.ints().iter().for_each(|x| body.push(*x as i8 as u8)); "I8" }
        };
        if i > 0 {
            header.push(',');
        }
        json_text(k, &mut header);
        header.push_str(&format!(":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", tag,
                                 t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                                 start, body.len()));
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&body);
    Ok(file)
}

// ------------------------------------------------------------------ GGUF (llama.cpp's format)
//
// read("model.gguf") gives {"metadata": {...}, "tensors": {...}}, exactly as
// interpreter/weights.py read_gguf does: the metadata (numbers, text, true/false and
// lists of them) and the tensors by name in the file's order, each shaped as its GGUF
// sizes in reverse. Q8_0 and Q4_0 blocks are expanded to f32 (the block's f16 scale
// times each whole number, one f32 multiplication). The header is read through a
// buffer; each tensor is read on its own, so the file is never all in memory.

const GGUF_BAD: &str = "this is not a GGUF file";
const GGUF_BAD_HINT: &str = "a .gguf file starts with GGUF, its version, and its tensor and metadata counts";

fn gguf_bad<T>() -> Result<T, TErr> {
    Err((GGUF_BAD.into(), Some(GGUF_BAD_HINT.into())))
}

fn ggml_name(t: u32) -> String {
    let names = [(0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"), (9, "Q8_1"),
                 (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"), (15, "Q8_K"), (16, "IQ2_XXS"),
                 (17, "IQ2_XS"), (18, "IQ3_XXS"), (19, "IQ1_S"), (20, "IQ4_NL"), (21, "IQ3_S"), (22, "IQ2_S"),
                 (23, "IQ4_XS"), (24, "I8"), (25, "I16"), (26, "I32"), (27, "I64"), (28, "F64"), (29, "IQ1_M"),
                 (30, "BF16"), (42, "Q2_0"), (142, "PQ2_0"), (143, "PTQ1_0")];
    names.iter().find(|(k, _)| *k == t).map(|(_, n)| n.to_string()).unwrap_or_else(|| t.to_string())
}

/// (bytes per block, values per block) of the GGUF types Nunn loads
fn ggml_size(t: u32) -> Option<(usize, usize)> {
    Some(match t {
        0 => (4, 1),
        1 | 30 | 25 => (2, 1),
        28 | 27 => (8, 1),
        24 => (1, 1),
        26 => (4, 1),
        8 => (34, 32),
        2 => (18, 32),
        12 => (144, 256),
        13 => (176, 256),
        14 => (210, 256),
        42 => (18, 64),
        142 => (34, 128),
        143 => (28, 128),
        _ => return None,
    })
}

struct GReader<R: std::io::Read> {
    r: R,
    at: u64,
}

impl<R: std::io::Read> GReader<R> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>, TErr> {
        let mut b = vec![0u8; n];
        if self.r.read_exact(&mut b).is_err() {
            return gguf_bad();
        }
        self.at += n as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, TErr> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, TErr> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn text(&mut self) -> Result<String, TErr> {
        let n = self.u64()?;
        if n > 1 << 32 {
            return gguf_bad();
        }
        String::from_utf8(self.take(n as usize)?).or_else(|_| gguf_bad())
    }
    fn value(&mut self, t: u32) -> Result<Value, TErr> {
        let b = |s: &mut Self, n: usize| s.take(n);
        Ok(match t {
            0 => Value::Int(b(self, 1)?[0] as i64),
            1 => Value::Int(b(self, 1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(b(self, 2)?.try_into().unwrap()) as i64),
            3 => Value::Int(i16::from_le_bytes(b(self, 2)?.try_into().unwrap()) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(b(self, 4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(b(self, 1)?[0] != 0),
            8 => Value::text(&self.text()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                let mut items = vec![];
                for _ in 0..n {
                    items.push(self.value(et)?);
                }
                Value::list(items)
            }
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(b(self, 8)?.try_into().unwrap())),
            _ => return gguf_bad(),
        })
    }
}

/// The 6-bit scale and min of sub-block j (0..7) from a K-quant block's 12 bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The f32 values of Q4_K (12), Q5_K (13) or Q6_K (14) blocks of 256 values, as ggml's
/// dequantize_row_q4_K/q5_K/q6_K give them: every product and difference in f32.
fn k_quants(t: u32, raw: &[u8], out: &mut Vec<f32>) {
    let size = ggml_size(t).unwrap().0;
    let f16 = |b: &[u8]| f16_to_f64(u16::from_le_bytes([b[0], b[1]])) as f32;
    for b in raw.chunks_exact(size) {
        let at = out.len();
        out.resize(at + 256, 0.0);
        let y = &mut out[at..];
        if t == 14 {
            let (ql, qh, sc, d) = (&b[0..128], &b[128..192], &b[192..208], f16(&b[208..210]));
            for n in 0..2 {
                let (l_, h_, s_) = (&ql[64 * n..64 * n + 64], &qh[32 * n..32 * n + 32], &sc[8 * n..8 * n + 8]);
                for l in 0..32 {
                    let i = l / 16;
                    let qs = [
                        ((l_[l] & 0xf) | ((h_[l] & 3) << 4)) as i32 - 32,
                        ((l_[l + 32] & 0xf) | (((h_[l] >> 2) & 3) << 4)) as i32 - 32,
                        ((l_[l] >> 4) | (((h_[l] >> 4) & 3) << 4)) as i32 - 32,
                        ((l_[l + 32] >> 4) | (((h_[l] >> 6) & 3) << 4)) as i32 - 32,
                    ];
                    for k in 0..4 {
                        y[128 * n + l + 32 * k] = (d * (s_[i + 2 * k] as i8) as f32) * qs[k] as f32;
                    }
                }
            }
            continue;
        }
        let (d, dmin, scales) = (f16(&b[0..2]), f16(&b[2..4]), &b[4..16]);
        let (qh, qs) = if t == 13 { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
        for c in 0..4 {
            let (sc1, m1) = scale_min_k4(2 * c, scales);
            let (sc2, m2) = scale_min_k4(2 * c + 1, scales);
            let (d1, mm1, d2, mm2) = (d * sc1 as f32, dmin * m1 as f32, d * sc2 as f32, dmin * m2 as f32);
            let q = &qs[32 * c..32 * c + 32];
            for l in 0..32 {
                let (mut lo, mut hi) = ((q[l] & 0xf) as u32, (q[l] >> 4) as u32);
                if t == 13 {
                    if qh[l] & (1 << (2 * c)) != 0 {
                        lo += 16;
                    }
                    if qh[l] & (2 << (2 * c)) != 0 {
                        hi += 16;
                    }
                }
                y[64 * c + l] = d1 * lo as f32 - mm1;
                y[64 * c + 32 + l] = d2 * hi as f32 - mm2;
            }
        }
    }
}

/// Q2_0 (type 42) is 64 values to an 18-byte block; PrismML's first Bonsai files used the
/// same type for 128 values in 34 bytes (their PQ2_0). The 128-value layout is taken
/// when the 64-value one does not fit in the room the tensor has and it does.
fn q2_0_is_g128(ne: &[usize], room: u64) -> bool {
    let count: usize = ne.iter().product();
    if ne.is_empty() || ne[0] % 128 != 0 || count % 128 != 0 {
        return false;
    }
    let (g64, g128) = ((count / 64 * 18) as u64, (count / 128 * 34) as u64);
    g64 > room && room >= g128
}

/// Ternary blocks kept in 2 bits (read(path, quantize: 2)): each value's code c (value
/// c - 1, as in Q2_0) four to a byte, and one f32 scale a block in `rows`; real() gives
/// exactly what ternary_blocks() gives.
fn ternary_tensor(t: u32, raw: &[u8], dims: Vec<usize>) -> crate::tensor::Tensor {
    let (size, per) = ggml_size(t).unwrap();
    let mut codes = Vec::with_capacity(raw.len() / size * per / 4);
    let mut scales = Vec::with_capacity(raw.len() / size);
    let mut vals = vec![0f32; per];
    for b in raw.chunks_exact(size) {
        if t == 143 {
            // trits to 2-bit codes, through their values with a scale of 1
            let mut one = b.to_vec();
            one[26..28].copy_from_slice(&0x3c00u16.to_le_bytes());
            vals.clear();
            ternary_blocks(t, &one, &mut vals);
            codes.extend(crate::tensor::pack2(&vals.iter().map(|v| *v as i8).collect::<Vec<_>>()));
            scales.push(f16_to_f64(u16::from_le_bytes([b[26], b[27]])) as f32);
        } else {
            codes.extend_from_slice(&b[2..]);
            scales.push(f16_to_f64(u16::from_le_bytes([b[0], b[1]])) as f32);
        }
    }
    let mut q = crate::tensor::Tensor::from_data(crate::tensor::DType::I8, dims, Data::I2(codes));
    q.bits = Some(2);
    q.scale = Some(1.0);
    q.rows = Some(std::rc::Rc::new(scales));
    q
}

/// The f32 values of ternary blocks (Bonsai models): Q2_0 (64 values) and PQ2_0 (128) are
/// an f16 scale d and 2-bit codes, value j in bits 2*(j%4) of byte j/4, code q meaning
/// (q - 1) * d. PTQ1_0 (128 values, 28 bytes) packs trits five to a byte (byte b of the
/// first 16 holds values b, 16+b, .. 64+b; of the next 8, 80+b, 88+b, .. 112+b) and four
/// to a byte in the last two (value 120 + 2n + h), then d; digit n of a byte x is
/// ((x * 3^n mod 256) * 3) >> 8, and the value (digit - 1) * d.
fn ternary_blocks(t: u32, raw: &[u8], out: &mut Vec<f32>) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let trit = |x: u8, n: usize| ((((x.wrapping_mul(POW3[n])) as u16) * 3) >> 8) as f32 - 1.0;
    let size = ggml_size(t).unwrap().0;
    for b in raw.chunks_exact(size) {
        if t == 143 {
            let d = f16_to_f64(u16::from_le_bytes([b[26], b[27]])) as f32;
            let mut y = [0f32; 128];
            for m in 0..16 {
                for n in 0..5 {
                    y[16 * n + m] = trit(b[m], n) * d;
                }
            }
            for m in 0..8 {
                for n in 0..5 {
                    y[80 + 8 * n + m] = trit(b[16 + m], n) * d;
                }
            }
            for h in 0..2 {
                for n in 0..4 {
                    y[120 + 2 * n + h] = trit(b[24 + h], n) * d;
                }
            }
            out.extend_from_slice(&y);
        } else {
            let d = f16_to_f64(u16::from_le_bytes([b[0], b[1]])) as f32;
            out.extend(b[2..].iter().flat_map(|q| (0..4).map(move |k| ((q >> (2 * k)) & 3) as f32 - 1.0)).map(|v| v * d));
        }
    }
}

/// The f32 values of a block-quantized tensor's bytes (Q8_0, Q4_0, a K-quant or ternary).
fn gguf_blocks(t: u32, raw: &[u8], out: &mut Vec<f32>) {
    if matches!(t, 12 | 13 | 14) {
        return k_quants(t, raw, out);
    }
    if matches!(t, 42 | 142 | 143) {
        return ternary_blocks(t, raw, out);
    }
    let size = if t == 8 { 34 } else { 18 };
    for blk in raw.chunks_exact(size) {
        let d = f16_to_f64(u16::from_le_bytes([blk[0], blk[1]])) as f32;
        if t == 8 {
            out.extend(blk[2..].iter().map(|q| d * (*q as i8) as f32));
        } else {
            out.extend(blk[2..].iter().map(|q| d * ((q & 0x0f) as f32 - 8.0)));
            out.extend(blk[2..].iter().map(|q| d * ((q >> 4) as f32 - 8.0)));
        }
    }
}

pub fn read_gguf(path: &std::path::Path, name: &str, quantize: Option<u8>, expect: Option<&[u8; 64]>)
                 -> Result<Value, TErr> {
    let ioerr = |e: std::io::Error| (format!("could not read {} ({})", name, e), None);
    let file = std::fs::File::open(path).map_err(ioerr)?;
    let size = file.metadata().map_err(ioerr)?.len();
    let mut file = Checked::new(std::io::BufReader::new(file), expect.is_some());
    let v = gguf_from(&mut file, size, name, quantize);
    checked_result(file, expect, name, v)
}

fn gguf_from<R: std::io::Read + std::io::Seek>(file: &mut R, size: u64, name: &str, quantize: Option<u8>)
                                               -> Result<Value, TErr> {
    use std::io::SeekFrom;
    let ioerr = |e: std::io::Error| (format!("could not read {} ({})", name, e), None);
    let mut r = GReader { r: &mut *file, at: 0 };
    if r.take(4)? != b"GGUF" {
        return gguf_bad();
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err((format!("GGUF version {} is not read", version), Some("Nunn reads GGUF versions 2 and 3".into())));
    }
    let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
    let mut meta: Vec<(Value, Value)> = vec![];
    for _ in 0..n_kv {
        let key = r.text()?;
        let t = r.u32()?;
        let v = r.value(t)?;
        let k = Value::text(&key);
        match meta.iter_mut().find(|(x, _)| *x == k) {
            Some(slot) => slot.1 = v,
            None => meta.push((k, v)),
        }
    }
    let mut infos = vec![];
    for _ in 0..n_tensors {
        let tname = r.text()?;
        let nd = r.u32()?;
        let mut ne = vec![];
        for _ in 0..nd {
            ne.push(r.u64()? as usize);
        }
        let t = r.u32()?;
        let off = r.u64()?;
        infos.push((tname, ne, t, off));
    }
    let align = match meta.iter().find(|(k, _)| *k == Value::text("general.alignment")) {
        Some((_, Value::Int(a))) if *a > 0 => *a as u64,
        _ => 32,
    };
    let start = r.at + (align - r.at % align) % align;
    let mut tensors: Vec<(usize, (Value, Value))> = vec![];
    // where each tensor's bytes must end: the next tensor's start (or the file's end)
    let mut starts: Vec<u64> = infos.iter().map(|i| i.3).collect();
    starts.sort();
    starts.dedup();
    let room = |off: u64| -> u64 {
        match starts.iter().find(|s| **s > off) {
            Some(next) => next - off,
            None => size.saturating_sub(start + off),
        }
    };
    // every tensor is checked first, in the file's order; then they are read in the order
    // of their bytes (one pass, as read(path, sha512: h) needs) and given back in order
    let mut plan = vec![];
    for (tname, ne, t, off) in infos {
        let t = if t == 42 && q2_0_is_g128(&ne, room(off)) { 142 } else { t };
        let dims: Vec<usize> = ne.iter().rev().cloned().collect();
        let Some((bsize, per)) = ggml_size(t) else {
            return Err((format!("tensor '{}' in {} has GGUF type {}, which Nunn cannot load yet", tname, name, ggml_name(t)),
                        Some("Nunn loads F32, F16, BF16, F64, I8, I16, I32, I64, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q2_0, PQ2_0 and PTQ1_0 tensors".into())));
        };
        let count: usize = ne.iter().product();
        let shape_err = |hint: &str| -> Result<Value, TErr> {
            Err((format!("tensor '{}' in {} does not fit its shape {}", tname, name,
                         format!("[{}]", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))),
                 Some(hint.into())))
        };
        if count % per != 0 || ne.first().map(|d| d % per != 0).unwrap_or(false) {
            return shape_err("its first GGUF size must be a whole number of blocks");
        }
        let nbytes = count / per * bsize;
        if start + off + nbytes as u64 > size {
            return shape_err("the file ends before the tensor's values do");
        }
        plan.push((plan.len(), tname, ne, t, off, dims, count, nbytes));
    }
    let mut order: Vec<usize> = (0..plan.len()).collect();
    order.sort_by_key(|&i| plan[i].4);
    for i in order {
        let (at, tname, _ne, t, off, dims, count, nbytes) = plan[i].clone();
        file.seek(SeekFrom::Start(start + off)).map_err(ioerr)?;
        let mut raw = vec![0u8; nbytes];
        file.read_exact(&mut raw).map_err(ioerr)?;
        if quantize == Some(2) && matches!(t, 42 | 142 | 143) && dims.len() >= 2 {
            // ternary weights stay as they are: 2-bit codes and one scale a block
            tensors.push((at, (Value::text(&tname), wrap(ternary_tensor(t, &raw, dims)))));
            continue;
        }
        let u16_at = |i: usize| u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let (ntype, data) = match t {
            0 => (DType::F32, Data::F32(raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())),
            1 => (DType::F16, Data::F32((0..count).map(|i| f16_to_f64(u16_at(i)) as f32).collect())),
            30 => (DType::F32, Data::F32((0..count).map(|i| f32::from_bits((u16_at(i) as u32) << 16)).collect())),
            28 => (DType::F64, Data::F64(raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())),
            24 => (DType::I8, Data::I8(raw.iter().map(|b| *b as i8).collect())),
            25 => (DType::I32, Data::I32((0..count).map(|i| u16_at(i) as i16 as i32).collect())),
            26 => (DType::I32, Data::I32(raw.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())),
            27 => (DType::I64, Data::I64(raw.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())),
            _ => {
                let mut vals = Vec::with_capacity(count);
                gguf_blocks(t, &raw, &mut vals);
                (DType::F32, Data::F32(vals))
            }
        };
        drop(raw);
        let tensor = Tensor::from_data(ntype, dims.clone(), data);
        if let (Some(bits @ (8 | 4)), true, true) = (quantize, dims.len() >= 2, ntype.is_float()) {
            let cols: usize = dims[1..].iter().product();
            let vals = tensor.floats();
            let q = crate::tensor::quantize_rows_with(dims, bits, |r, row: &mut [f32]| -> Result<(), TErr> {
                for (c, x) in row.iter_mut().enumerate() {
                    *x = vals[r * cols + c] as f32;
                }
                Ok(())
            })?;
            tensors.push((at, (Value::text(&tname), wrap(q))));
        } else {
            tensors.push((at, (Value::text(&tname), wrap(tensor))));
        }
    }
    tensors.sort_by_key(|x| x.0);
    let tensors = tensors.into_iter().map(|x| x.1).collect();
    Ok(Value::map(vec![(Value::text("metadata"), Value::map(meta)), (Value::text("tensors"), Value::map(tensors))]))
}
