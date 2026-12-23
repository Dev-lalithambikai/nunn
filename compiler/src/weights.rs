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
        3 => (20, 32),
        6 => (22, 32),
        7 => (24, 32),
        20 => (18, 32),
        23 => (136, 256),
        10 => (84, 256),
        11 => (110, 256),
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
        if t == 10 {
            // Q2_K: scales[16] (scale low, min high), qs[64] (2-bit values), d, dmin
            let (d, dmin) = (f16(&b[80..82]), f16(&b[82..84]));
            for n in 0..2 {
                let q = &b[16 + 32 * n..48 + 32 * n];
                for j in 0..4 {
                    for half in 0..2 {
                        let sc = b[8 * n + 2 * j + half];
                        let (dl, ml) = (d * (sc & 0xf) as f32, dmin * (sc >> 4) as f32);
                        for l in 0..16 {
                            y[128 * n + 32 * j + 16 * half + l] = dl * ((q[l + 16 * half] >> (2 * j)) & 3) as f32 - ml;
                        }
                    }
                }
            }
            continue;
        }
        if t == 11 {
            // Q3_K: hmask[32], qs[64], scales[12] (16 six-bit scales less 32), d
            let (hm, q, d) = (&b[0..32], &b[32..96], f16(&b[108..110]));
            let w = |i: usize| u32::from_le_bytes(b[96 + 4 * i..100 + 4 * i].try_into().unwrap());
            let (a0, a1, tmp) = (w(0), w(1), w(2));
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let aux = [(a0 & k2) | ((tmp & k1) << 4), (a1 & k2) | (((tmp >> 2) & k1) << 4),
                       ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4)];
            let scale = |i: usize| (aux[i / 4] >> (8 * (i % 4))) as u8 as i8 as i32;
            for n in 0..2 {
                let qq = &q[32 * n..32 * n + 32];
                for j in 0..4 {
                    let m = 1u8 << (4 * n + j);
                    for half in 0..2 {
                        let dl = d * (scale(8 * n + 2 * j + half) - 32) as f32;
                        for l in 0..16 {
                            let i = l + 16 * half;
                            let v = ((qq[i] >> (2 * j)) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                            y[128 * n + 32 * j + 16 * half + l] = dl * v as f32;
                        }
                    }
                }
            }
            continue;
        }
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

/// The f32 values of a block-quantized tensor's bytes (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, a
/// K-quant or ternary).
fn gguf_blocks(t: u32, raw: &[u8], out: &mut Vec<f32>) {
    if matches!(t, 10 | 11 | 12 | 13 | 14) {
        return k_quants(t, raw, out);
    }
    if matches!(t, 42 | 142 | 143) {
        return ternary_blocks(t, raw, out);
    }
    if matches!(t, 20 | 23) {
        // IQ4_NL and IQ4_XS (as interpreter/weights.py _iq4): (d * scale) * level
        const LEVELS: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
        let f16 = |b: &[u8]| f16_to_f64(u16::from_le_bytes([b[0], b[1]])) as f32;
        if t == 20 {
            for blk in raw.chunks_exact(18) {
                let d = f16(&blk[0..2]);
                out.extend(blk[2..].iter().map(|q| d * LEVELS[(q & 0x0f) as usize]));
                out.extend(blk[2..].iter().map(|q| d * LEVELS[(q >> 4) as usize]));
            }
        } else {
            for blk in raw.chunks_exact(136) {
                let d = f16(&blk[0..2]);
                let h = u16::from_le_bytes([blk[2], blk[3]]);
                for ib in 0..8 {
                    let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32 | (((h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * (ls - 32) as f32;
                    let qs = &blk[8 + 16 * ib..24 + 16 * ib];
                    out.extend(qs.iter().map(|q| dl * LEVELS[(q & 0x0f) as usize]));
                    out.extend(qs.iter().map(|q| dl * LEVELS[(q >> 4) as usize]));
                }
            }
        }
        return;
    }
    if matches!(t, 3 | 6 | 7) {
        // Q4_1, Q5_0, Q5_1 (as interpreter/weights.py _q4_1_q5): value j's and j + 16's
        // low bits share byte j, Q5's fifth bits are bit j of a 32-bit word
        let (size, qs) = match t { 3 => (20, 4), 6 => (22, 6), _ => (24, 8) };
        for blk in raw.chunks_exact(size) {
            let d = f16_to_f64(u16::from_le_bytes([blk[0], blk[1]])) as f32;
            let m = if t == 6 { 0.0 } else { f16_to_f64(u16::from_le_bytes([blk[2], blk[3]])) as f32 };
            let h = if t == 3 { 0 } else { u32::from_le_bytes(blk[qs - 4..qs].try_into().unwrap()) };
            for half in 0..2 {
                for j in 0..16 {
                    let i = j + 16 * half;
                    let q = if half == 0 { blk[qs + j] & 0x0f } else { blk[qs + j] >> 4 } as u32 | ((h >> i) & 1) << 4;
                    out.push(if t == 6 { d * (q as f32 - 16.0) } else { d * q as f32 + m });
                }
            }
        }
        return;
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
                        Some("Nunn loads F32, F16, BF16, F64, I8, I16, I32, I64, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q2_0, PQ2_0 and PTQ1_0 tensors".into())));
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

// ---------------------------------------------------------------------------- ONNX
// read("model.onnx"): an ONNX ModelProto (onnx.proto) in protobuf's encoding, read with a
// reader written here from protobuf's wire format, exactly as interpreter/weights.py
// reads it: the graph's nodes with their attributes, its inputs and outputs, and its
// initializers as tensors.

const ONNX_BAD: (&str, &str) = ("this is not an ONNX file", "an .onnx file is an ONNX ModelProto in protobuf's encoding");

fn onnx_bad<T>() -> Result<T, TErr> {
    Err((ONNX_BAD.0.into(), Some(ONNX_BAD.1.into())))
}

/// A field's value: a whole number (varints, and 32- or 64-bit fields as their bits) or
/// the byte range of a length-delimited one.
#[derive(Clone, Copy)]
enum Pb {
    N(u64),
    S(usize, usize),
}

fn pb_varint(d: &[u8], i: &mut usize, end: usize) -> Result<u64, TErr> {
    let (mut v, mut s) = (0u64, 0u32);
    loop {
        if *i >= end || s > 63 {
            return onnx_bad();
        }
        let c = d[*i];
        *i += 1;
        v |= ((c & 0x7F) as u64).wrapping_shl(s);
        s += 7;
        if c < 0x80 {
            return Ok(v);
        }
    }
}

/// The fields of the message in d[a..b]: (number, wire type, value).
fn pb_fields(d: &[u8], a: usize, b: usize) -> Result<Vec<(u64, u8, Pb)>, TErr> {
    let mut out = vec![];
    let mut i = a;
    while i < b {
        let key = pb_varint(d, &mut i, b)?;
        let (num, wt) = (key >> 3, (key & 7) as u8);
        if num == 0 {
            return onnx_bad();
        }
        match wt {
            0 => out.push((num, 0, Pb::N(pb_varint(d, &mut i, b)?))),
            1 | 5 => {
                let n = if wt == 1 { 8 } else { 4 };
                if i + n > b {
                    return onnx_bad();
                }
                let mut v = 0u64;
                for (k, byte) in d[i..i + n].iter().enumerate() {
                    v |= (*byte as u64) << (8 * k);
                }
                out.push((num, wt, Pb::N(v)));
                i += n;
            }
            2 => {
                let n = pb_varint(d, &mut i, b)?;
                if n > (b - i) as u64 {
                    return onnx_bad();
                }
                out.push((num, 2, Pb::S(i, i + n as usize)));
                i += n as usize;
            }
            _ => return onnx_bad(),
        }
    }
    Ok(out)
}

/// ONNX data types Nunn reads: (name, bytes a value takes in raw_data, typed field).
fn onnx_type(t: i64) -> Option<(&'static str, usize, u64)> {
    Some(match t {
        1 => ("float", 4, 4),
        2 => ("uint8", 1, 5),
        3 => ("int8", 1, 5),
        4 => ("uint16", 2, 5),
        5 => ("int16", 2, 5),
        6 => ("int32", 4, 5),
        7 => ("int64", 8, 7),
        9 => ("bool", 1, 5),
        10 => ("float16", 2, 5),
        11 => ("double", 8, 10),
        12 => ("uint32", 4, 11),
        13 => ("uint64", 8, 11),
        16 => ("bfloat16", 2, 5),
        _ => return None,
    })
}

fn onnx_other_name(t: i64) -> String {
    match t {
        0 => "".into(),
        8 => "string".into(),
        14 => "complex64".into(),
        15 => "complex128".into(),
        17 => "float8e4m3fn".into(),
        18 => "float8e4m3fnuz".into(),
        19 => "float8e5m2".into(),
        20 => "float8e5m2fnuz".into(),
        21 => "uint4".into(),
        22 => "int4".into(),
        23 => "float4e2m1".into(),
        _ => t.to_string(),
    }
}

/// Graphs inside attributes (If, Loop, Scan) nested at most this deep.
const ONNX_DEPTH: usize = 32;

struct Onnx<'a> {
    d: &'a [u8],
    name: &'a str,
    depth: std::cell::Cell<usize>,
}

impl Onnx<'_> {
    fn text(&self, a: usize, b: usize) -> Value {
        Value::text(&String::from_utf8_lossy(&self.d[a..b]))
    }
    fn string(&self, a: usize, b: usize) -> String {
        String::from_utf8_lossy(&self.d[a..b]).into_owned()
    }
    fn fields(&self, a: usize, b: usize) -> Result<Vec<(u64, u8, Pb)>, TErr> {
        pb_fields(self.d, a, b)
    }
    /// A repeated number field, packed or not; size 0: varints, else 4- or 8-byte values.
    fn nums(&self, fs: &[(u64, u8, Pb)], num: u64, size: usize) -> Result<Vec<u64>, TErr> {
        let mut out = vec![];
        for (n, _, v) in fs {
            if *n != num {
                continue;
            }
            match *v {
                Pb::N(x) => out.push(x),
                Pb::S(a, b) => {
                    if size == 0 {
                        let mut j = a;
                        while j < b {
                            out.push(pb_varint(self.d, &mut j, b)?);
                        }
                    } else {
                        if (b - a) % size != 0 {
                            return onnx_bad();
                        }
                        for c in self.d[a..b].chunks_exact(size) {
                            let mut x = 0u64;
                            for (k, byte) in c.iter().enumerate() {
                                x |= (*byte as u64) << (8 * k);
                            }
                            out.push(x);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn tensor(&self, a: usize, b: usize) -> Result<(String, Value), TErr> {
        let fs = self.fields(a, b)?;
        let dims: Vec<i64> = self.nums(&fs, 1, 0)?.into_iter().map(|x| x as i64).collect();
        let (mut dt, mut tname, mut raw, mut external) = (0i64, String::new(), None, false);
        for (n, _, v) in &fs {
            match (*n, *v) {
                (2, Pb::N(x)) => dt = x as i64,
                (8, Pb::S(a, b)) => tname = self.string(a, b),
                (9, Pb::S(a, b)) => raw = Some(&self.d[a..b]),
                (14, Pb::N(x)) => external = x == 1,
                _ => {}
            }
        }
        if dims.iter().any(|x| *x < 0) {
            return Err((format!("tensor '{}' in {} has a negative size", tname, self.name), Some("ONNX sizes are 0 or more".into())));
        }
        if external {
            return Err((format!("tensor '{}' in {} keeps its values in another file", tname, self.name),
                        Some("Nunn reads ONNX models whose tensors are inside the .onnx file".into())));
        }
        let Some((_, size, field)) = onnx_type(dt) else {
            let kind = onnx_other_name(dt);
            return Err((format!("tensor '{}' in {} holds {} values, which Nunn cannot load", tname, self.name,
                                if kind.is_empty() { "no type".to_string() } else { kind }),
                        Some("Nunn loads float, double, float16, bfloat16, int8-64, uint8-64 and bool tensors".into())));
        };
        let dims: Vec<usize> = dims.into_iter().map(|x| x as usize).collect();
        let count: usize = dims.iter().product();
        let shape_err = |why: &str| -> Result<(String, Value), TErr> {
            Err((format!("tensor '{}' in {} does not fit its shape {}", tname, self.name,
                         format!("[{}]", dims.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "))), Some(why.into())))
        };
        // each value as its bits (raw_data) or as stored in its typed field
        let words: Vec<u64> = if let Some(raw) = raw {
            if raw.len() != count * size {
                return shape_err("its raw_data must hold exactly its values");
            }
            raw.chunks_exact(size).map(|c| c.iter().enumerate().fold(0u64, |x, (k, b)| x | (*b as u64) << (8 * k))).collect()
        } else {
            let vals = self.nums(&fs, field, match field { 4 => 4, 10 => 8, _ => 0 })?;
            if vals.len() != count {
                return shape_err("it must hold exactly its values");
            }
            vals
        };
        let data = match dt {
            1 => (DType::F32, Data::F32(words.iter().map(|w| f32::from_bits(*w as u32)).collect())),
            11 => (DType::F64, Data::F64(words.iter().map(|w| f64::from_bits(*w)).collect())),
            10 => (DType::F16, Data::F32(words.iter().map(|w| f16_to_f64(*w as u16) as f32).collect())),
            16 => (DType::F32, Data::F32(words.iter().map(|w| f32::from_bits(((*w as u16) as u32) << 16)).collect())),
            2 => (DType::I32, Data::I32(words.iter().map(|w| *w as u8 as i32).collect())),
            3 => (DType::I8, Data::I8(words.iter().map(|w| *w as i8).collect())),
            9 => (DType::I8, Data::I8(words.iter().map(|w| (*w as u8 != 0) as i8).collect())),
            4 => (DType::I32, Data::I32(words.iter().map(|w| *w as u16 as i32).collect())),
            5 => (DType::I32, Data::I32(words.iter().map(|w| *w as i16 as i32).collect())),
            6 => (DType::I32, Data::I32(words.iter().map(|w| *w as i32).collect())),
            12 => (DType::I64, Data::I64(words.iter().map(|w| *w as u32 as i64).collect())),
            _ => (DType::I64, Data::I64(words.iter().map(|w| *w as i64).collect())),
        };
        Ok((tname, wrap(Tensor::from_data(data.0, dims, data.1))))
    }

    fn value_info(&self, a: usize, b: usize) -> Result<Value, TErr> {
        let (mut name, mut typ, mut shape) = (Value::text(""), Value::text(""), vec![]);
        for (n, _, v) in self.fields(a, b)? {
            match (n, v) {
                (1, Pb::S(a, b)) => name = self.text(a, b),
                (2, Pb::S(a, b)) => {
                    for (n2, _, v2) in self.fields(a, b)? {
                        let (1, Pb::S(a2, b2)) = (n2, v2) else { continue };
                        for (n3, _, v3) in self.fields(a2, b2)? {
                            match (n3, v3) {
                                (1, Pb::N(t)) => {
                                    let t = t as i64;
                                    typ = Value::text(&onnx_type(t).map(|x| x.0.to_string()).unwrap_or_else(|| onnx_other_name(t)));
                                }
                                (2, Pb::S(a3, b3)) => {
                                    shape = vec![];
                                    for (n4, _, v4) in self.fields(a3, b3)? {
                                        let (1, Pb::S(a4, b4)) = (n4, v4) else { continue };
                                        let mut d = Value::text("?");
                                        for (n5, _, v5) in self.fields(a4, b4)? {
                                            match (n5, v5) {
                                                (1, Pb::N(x)) => d = Value::Int(x as i64),
                                                (2, Pb::S(a5, b5)) => d = self.text(a5, b5),
                                                _ => {}
                                            }
                                        }
                                        shape.push(d);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(Value::map(vec![(Value::text("name"), name), (Value::text("type"), typ), (Value::text("shape"), Value::list(shape))]))
    }

    fn attribute(&self, a: usize, b: usize) -> Result<(String, Value), TErr> {
        let fs = self.fields(a, b)?;
        let (mut name, mut kind) = (String::new(), 0i64);
        for (n, _, v) in &fs {
            match (*n, *v) {
                (1, Pb::S(a, b)) => name = self.string(a, b),
                (20, Pb::N(x)) => kind = x as i64,
                _ => {}
            }
        }
        let has = |num: u64| fs.iter().any(|(n, _, _)| *n == num);
        if kind == 0 {
            // older files: the type from the field that is there
            for (k, n) in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11)] {
                if has(n) {
                    kind = k;
                    break;
                }
            }
        }
        let last = |num: u64| fs.iter().rev().find(|(n, _, _)| *n == num).map(|x| x.2);
        let spans = |num: u64| fs.iter().filter_map(|(n, _, v)| match v { Pb::S(a, b) if *n == num => Some((*a, *b)), _ => None }).collect::<Vec<_>>();
        let v = match kind {
            1 => Value::Float(match last(2) { Some(Pb::N(x)) => f32::from_bits(x as u32) as f64, _ => 0.0 }),
            2 => Value::Int(match last(3) { Some(Pb::N(x)) => x as i64, _ => 0 }),
            3 => match last(4) { Some(Pb::S(a, b)) => self.text(a, b), _ => Value::text("") },
            4 => match last(5) { Some(Pb::S(a, b)) => self.tensor(a, b)?.1, _ => return onnx_bad() },
            5 => match last(6) { Some(Pb::S(a, b)) => self.graph(a, b)?, _ => return onnx_bad() },
            6 => Value::list(self.nums(&fs, 7, 4)?.into_iter().map(|x| Value::Float(f32::from_bits(x as u32) as f64)).collect()),
            7 => Value::list(self.nums(&fs, 8, 0)?.into_iter().map(|x| Value::Int(x as i64)).collect()),
            8 => Value::list(spans(9).into_iter().map(|(a, b)| self.text(a, b)).collect()),
            9 => Value::list(spans(10).into_iter().map(|(a, b)| self.tensor(a, b).map(|t| t.1)).collect::<Result<_, _>>()?),
            10 => Value::list(spans(11).into_iter().map(|(a, b)| self.graph(a, b)).collect::<Result<_, _>>()?),
            _ => {
                return Err((format!("attribute '{}' in {} is of a kind Nunn does not read (type {})", name, self.name, kind),
                            Some("Nunn reads float, int, string, tensor and graph attributes and lists of them".into())))
            }
        };
        Ok((name, v))
    }

    fn node(&self, a: usize, b: usize) -> Result<Value, TErr> {
        let (mut op, mut name, mut domain) = (Value::text(""), Value::text(""), Value::text(""));
        let (mut ins, mut outs, mut attrs): (Vec<Value>, Vec<Value>, Vec<(Value, Value)>) = (vec![], vec![], vec![]);
        for (n, _, v) in self.fields(a, b)? {
            let Pb::S(a, b) = v else { continue };
            match n {
                1 => ins.push(self.text(a, b)),
                2 => outs.push(self.text(a, b)),
                3 => name = self.text(a, b),
                4 => op = self.text(a, b),
                7 => domain = self.text(a, b),
                5 => {
                    let (k, val) = self.attribute(a, b)?;
                    put(&mut attrs, Value::text(&k), val);
                }
                _ => {}
            }
        }
        Ok(Value::map(vec![(Value::text("op"), op), (Value::text("name"), name), (Value::text("domain"), domain),
                           (Value::text("inputs"), Value::list(ins)), (Value::text("outputs"), Value::list(outs)),
                           (Value::text("attributes"), Value::map(attrs))]))
    }

    fn graph_parts(&self, a: usize, b: usize) -> Result<Vec<(Value, Value)>, TErr> {
        let (mut name, mut ins, mut outs, mut nodes, mut tensors, mut types) = (Value::text(""), vec![], vec![], vec![], vec![], vec![]);
        for (n, _, v) in self.fields(a, b)? {
            let Pb::S(a, b) = v else { continue };
            match n {
                1 => nodes.push(self.node(a, b)?),
                2 => name = self.text(a, b),
                5 => {
                    let (k, t) = self.tensor(a, b)?;
                    put(&mut tensors, Value::text(&k), t);
                    // each initializer's ONNX type ("uint8", "int8"...): a tensor of no
                    // sizes is read as a plain number, which keeps no type of its own
                    let mut dt = 0i64;
                    for (m, _, x) in self.fields(a, b)? {
                        if let (2, Pb::N(x)) = (m, x) { dt = x as i64 }
                    }
                    let name = onnx_type(dt).map(|t| t.0).unwrap_or("");
                    put(&mut types, Value::text(&k), Value::text(name));
                }
                11 => ins.push(self.value_info(a, b)?),
                12 => outs.push(self.value_info(a, b)?),
                _ => {}
            }
        }
        Ok(vec![(Value::text("name"), name), (Value::text("inputs"), Value::list(ins)), (Value::text("outputs"), Value::list(outs)),
                (Value::text("nodes"), Value::list(nodes)), (Value::text("tensors"), Value::map(tensors)),
                (Value::text("types"), Value::map(types))])
    }

    fn graph(&self, a: usize, b: usize) -> Result<Value, TErr> {
        // a hostile file could nest graphs until the reader runs out of stack: refused
        self.depth.set(self.depth.get() + 1);
        if self.depth.get() > ONNX_DEPTH {
            return Err((format!("graphs in {} are nested more than {} deep", self.name, ONNX_DEPTH),
                        Some("ONNX models nest a few If, Loop or Scan bodies at most".into())));
        }
        let g = self.graph_parts(a, b).map(Value::map);
        self.depth.set(self.depth.get() - 1);
        g
    }
}

/// A map entry: a key seen before keeps its place and takes the new value (Python's dict).
fn put(m: &mut Vec<(Value, Value)>, k: Value, v: Value) {
    match m.iter_mut().find(|(x, _)| *x == k) {
        Some(slot) => slot.1 = v,
        None => m.push((k, v)),
    }
}

pub fn read_onnx(path: &std::path::Path, name: &str, expect: Option<&[u8; 64]>) -> Result<Value, TErr> {
    let data = std::fs::read(path).map_err(|e| (format!("could not read {} ({})", name, e), None))?;
    if let Some(want) = expect {
        let mut h = crate::sha512::Hasher::default();
        h.update(&data);
        if &h.finish() != want {
            return Err((NOT_CHECKED.0.into(), Some(NOT_CHECKED.1.into())));
        }
    }
    read_onnx_bytes(&data, name)
}

pub fn read_onnx_bytes(d: &[u8], name: &str) -> Result<Value, TErr> {
    let r = Onnx { d, name, depth: std::cell::Cell::new(0) };
    let (mut ir, mut producer, mut opsets, mut meta, mut graph) = (0i64, Value::text(""), vec![], vec![], None);
    for (n, _, v) in r.fields(0, d.len())? {
        match (n, v) {
            (1, Pb::N(x)) => ir = x as i64,
            (2, Pb::S(a, b)) => producer = r.text(a, b),
            (8, Pb::S(a, b)) => {
                let (mut dom, mut ver) = (Value::text(""), 0i64);
                for (n2, _, v2) in r.fields(a, b)? {
                    match (n2, v2) {
                        (1, Pb::S(a2, b2)) => dom = r.text(a2, b2),
                        (2, Pb::N(x)) => ver = x as i64,
                        _ => {}
                    }
                }
                put(&mut opsets, dom, Value::Int(ver));
            }
            (14, Pb::S(a, b)) => {
                let (mut k, mut val) = (Value::text(""), Value::text(""));
                for (n2, _, v2) in r.fields(a, b)? {
                    match (n2, v2) {
                        (1, Pb::S(a2, b2)) => k = r.text(a2, b2),
                        (2, Pb::S(a2, b2)) => val = r.text(a2, b2),
                        _ => {}
                    }
                }
                put(&mut meta, k, val);
            }
            (7, Pb::S(a, b)) => graph = Some((a, b)),
            _ => {}
        }
    }
    let Some((a, b)) = graph else { return onnx_bad() };
    if ir <= 0 {
        return onnx_bad();
    }
    let mut out = vec![(Value::text("ir_version"), Value::Int(ir)), (Value::text("producer"), producer),
                       (Value::text("opsets"), Value::map(opsets)), (Value::text("metadata"), Value::map(meta))];
    out.extend(r.graph_parts(a, b)?);
    Ok(Value::map(out))
}

// ------------------------------------------------------------------ PyTorch .pth files
//
// read("model.pth") (decisions 133, 135), as interpreter/weights.py reads it: torch.save's
// zip layout, data.pkl run by a small pickle machine of our own that knows only the
// opcodes torch.save writes and the names collections.OrderedDict, torch._utils.
// _rebuild_tensor_v2 and _rebuild_parameter and torch's storage types; any other name
// refuses the whole file, so nothing in it can run. Stored (uncompressed) entries only;
// zip64 and big-endian files are refused. Limits keep a small file from costing much:
// at most PTH_MAX_OPS opcodes, tensors of at most 64 sizes and 2^34 values, and tensor
// values made of at most 4 times the bytes the storages hold (plus 16 MiB); offsets are
// worked out in u64, so 32-bit builds cannot wrap; deep nesting is freed without
// recursion.

const PTH_BAD: (&str, &str) = ("this is not a PyTorch .pth file", "a .pth file is a zip archive with data.pkl and data/ inside");
const PTH_TYPES: [(&str, usize, &str); 10] = [("FloatStorage", 4, "F32"), ("DoubleStorage", 8, "F64"), ("HalfStorage", 2, "F16"),
    ("BFloat16Storage", 2, "BF16"), ("LongStorage", 8, "I64"), ("IntStorage", 4, "I32"), ("ShortStorage", 2, "I16"),
    ("CharStorage", 1, "I8"), ("ByteStorage", 1, "U8"), ("BoolStorage", 1, "U8")];
const PTH_MAX_OPS: u64 = 4_000_000;
const PTH_MAX_DIMS: usize = 64;
const PTH_MAX_VALUES: u64 = 1 << 34;

fn pth_bad<T>() -> Result<T, TErr> {
    Err((PTH_BAD.0.into(), Some(PTH_BAD.1.into())))
}

/// A name from a pickle as it may be shown: control characters as \xNN, so a crafted
/// name cannot write lines of its own into an error message.
fn pth_shown(s: &str) -> String {
    s.chars().map(|c| if (c as u32) < 32 || c as u32 == 127 { format!("\\x{:02x}", c as u32) } else { c.to_string() }).collect()
}

/// name -> (start, size) of a zip archive's stored entries, in the central directory's
/// order (a name seen again keeps its first place and takes the later bytes, as a dict).
/// Every offset is worked out in u64 and checked against the length before it is used.
fn zip_entries(d: &[u8]) -> Result<Vec<(String, usize, usize)>, TErr> {
    let len = d.len() as u64;
    let u16_at = |i: u64| d[i as usize] as u64 | (d[i as usize + 1] as u64) << 8;
    let u32_at = |i: u64| u16_at(i) | u16_at(i + 2) << 16;
    let sig = |i: u64, s: &[u8; 4]| &d[i as usize..i as usize + 4] == s;
    let zip64 = || Err(("this .pth file is in zip64 form, which Nunn does not read yet".to_string(), Some(PTH_BAD.1.to_string())));
    if len < 22 {
        return pth_bad();
    }
    let mut end = None;
    let mut i = len - 22;
    let low = len.saturating_sub(22 + 65535);
    loop {
        if sig(i, b"PK\x05\x06") {
            end = Some(i);
            break;
        }
        if i == low {
            break;
        }
        i -= 1;
    }
    let Some(end) = end else { return pth_bad() };
    let (count, cd_size, cd_at) = (u16_at(end + 10), u32_at(end + 12), u32_at(end + 16));
    if count == 0xFFFF || cd_at == 0xFFFF_FFFF {
        return zip64();
    }
    if cd_at + cd_size > end {
        return pth_bad();
    }
    let mut out: Vec<(String, usize, usize)> = vec![];
    let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut at = cd_at;
    for _ in 0..count {
        if at + 46 > end || !sig(at, b"PK\x01\x02") {
            return pth_bad();
        }
        let (method, csize, usize_) = (u16_at(at + 10), u32_at(at + 20), u32_at(at + 24));
        let (n, e, c, local) = (u16_at(at + 28), u16_at(at + 30), u16_at(at + 32), u32_at(at + 42));
        if at + 46 + n > end {
            return pth_bad();
        }
        let entry = String::from_utf8_lossy(&d[(at + 46) as usize..(at + 46 + n) as usize]).to_string();
        if csize == 0xFFFF_FFFF || usize_ == 0xFFFF_FFFF || local == 0xFFFF_FFFF {
            return zip64();
        }
        if method != 0 || csize != usize_ {
            return Err((format!("entry {} of this .pth file is compressed", pth_shown(&entry)),
                        Some("torch.save writes them stored".into())));
        }
        if local + 30 > len || !sig(local, b"PK\x03\x04") {
            return pth_bad();
        }
        let start = local + 30 + u16_at(local + 26) + u16_at(local + 28);
        if start + usize_ > len {
            return pth_bad();
        }
        let (start, size) = (start as usize, usize_ as usize);
        match index.get(&entry) {
            Some(&k) => out[k] = (entry, start, size),
            None => {
                index.insert(entry.clone(), out.len());
                out.push((entry, start, size));
            }
        }
        at += 46 + n + e + c;
    }
    Ok(out)
}

#[derive(Clone)]
#[allow(dead_code)] // (Bool's value is kept as the pickle has it, never read)
enum Pv {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Tuple(Rc<Vec<Pv>>),
    List(Rc<std::cell::RefCell<Vec<Pv>>>),
    Dict(Rc<std::cell::RefCell<PDict>>),
    Glob(&'static str),                  // "dict", "tensor", "parameter" or a storage type
    Storage(&'static str, Rc<str>, i64), // type, key, values
    Tensor(Value),
}

/// A pickled dict: its items in order, and where each key is (Python's dict).
#[derive(Default)]
struct PDict {
    items: Vec<(Pv, Pv)>,
    index: std::collections::HashMap<PKey, usize>,
}

#[derive(Hash, PartialEq, Eq)]
enum PKey {
    S(Rc<str>),
    I(i64),
}

fn pkey(k: &Pv) -> Option<PKey> {
    match k {
        Pv::Str(s) => Some(PKey::S(s.clone())),
        Pv::Int(i) => Some(PKey::I(*i)),
        _ => None,
    }
}

use std::rc::Rc;

/// The pickle machine's values: freed without recursion when it is dropped (a value
/// nested a million deep would otherwise overflow the stack as it is freed).
struct Machine {
    stack: Vec<Pv>,
    memo: std::collections::HashMap<u64, Pv>,
}

impl Drop for Machine {
    fn drop(&mut self) {
        let mut work: Vec<Pv> = std::mem::take(&mut self.stack);
        work.extend(self.memo.drain().map(|(_, v)| v));
        while let Some(v) = work.pop() {
            match v {
                Pv::Tuple(rc) => {
                    if let Ok(items) = Rc::try_unwrap(rc) {
                        work.extend(items);
                    }
                }
                Pv::List(rc) => {
                    if let Ok(cell) = Rc::try_unwrap(rc) {
                        work.extend(cell.into_inner());
                    }
                }
                Pv::Dict(rc) => {
                    if let Ok(cell) = Rc::try_unwrap(rc) {
                        for (k, v) in cell.into_inner().items {
                            work.push(k);
                            work.push(v);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

pub fn read_pth(path: &std::path::Path, name: &str, expect: Option<&[u8; 64]>) -> Result<Value, TErr> {
    let data = std::fs::read(path).map_err(|e| (format!("could not read {} ({})", name, e), None))?;
    if let Some(want) = expect {
        let mut h = crate::sha512::Hasher::default();
        h.update(&data);
        if &h.finish() != want {
            return Err((NOT_CHECKED.0.into(), Some(NOT_CHECKED.1.into())));
        }
    }
    read_pth_bytes(&data, name)
}

pub fn read_pth_bytes(data: &[u8], name: &str) -> Result<Value, TErr> {
    let ents = zip_entries(data)?;
    let pkl: Vec<&(String, usize, usize)> = ents.iter().filter(|(k, _, _)| k == "data.pkl" || k.ends_with("/data.pkl")).collect();
    if pkl.len() != 1 {
        return pth_bad();
    }
    let prefix = pkl[0].0[..pkl[0].0.len() - "data.pkl".len()].to_string();
    let by_name: std::collections::HashMap<&str, (usize, usize)> = ents.iter().map(|(n, a, z)| (n.as_str(), (*a, *z))).collect();
    let entry = |k: &str| by_name.get(k).copied();
    if let Some((a, n)) = entry(&format!("{}byteorder", prefix)) {
        let b = &data[a..a + n];
        if b != b"little" && b != b"little\n" {
            return Err(("this .pth file stores its numbers big-endian, which Nunn does not read".into(), None));
        }
    }
    // what the storages hold, in bytes: tensors made may come to at most 4 times that
    let stored: u64 = ents.iter().filter(|(n, _, _)| n.starts_with(&format!("{}data/", prefix))).map(|(_, _, z)| *z as u64).sum();
    let budget = stored.saturating_mul(4).saturating_add(1 << 24);
    let mut made: u64 = 0;
    let too_much = || -> TErr {
        (format!("{} makes far more tensor values than it stores", name), Some("a checkpoint's tensors are views of its storages".into()))
    };
    let (pa, pn) = (pkl[0].1, pkl[0].2);
    let p = &data[pa..pa + pn];
    let bad = || -> TErr { ("a damaged data.pkl in this .pth file".into(), Some(PTH_BAD.1.into())) };
    let mut m = Machine { stack: vec![], memo: std::collections::HashMap::new() };
    let mut marks: Vec<usize> = vec![];
    let mut i = 0usize;
    let mut ops: u64 = 0;
    macro_rules! take {
        ($k:expr) => {{
            let k: usize = $k;
            if k > p.len() - i {
                return Err(bad());
            }
            let b = &p[i..i + k];
            i += k;
            b
        }};
    }
    macro_rules! pop {
        () => {
            match m.stack.pop() {
                Some(v) => v,
                None => return Err(bad()),
            }
        };
    }
    let le = |b: &[u8]| b.iter().rev().fold(0u64, |a, x| a << 8 | *x as u64);
    let glob = |module: &str, nm: &str| -> Result<Pv, TErr> {
        match (module, nm) {
            ("collections", "OrderedDict") => return Ok(Pv::Glob("dict")),
            ("torch._utils", "_rebuild_tensor_v2") => return Ok(Pv::Glob("tensor")),
            ("torch._utils", "_rebuild_parameter") => return Ok(Pv::Glob("parameter")),
            _ => {}
        }
        if module == "torch" {
            if let Some((t, _, _)) = PTH_TYPES.iter().find(|(t, _, _)| *t == nm) {
                return Ok(Pv::Glob(t));
            }
        }
        Err((format!("this .pth file would run code ({}.{}): refused", pth_shown(module), pth_shown(nm)),
             Some("Nunn reads only the tensors of a checkpoint torch.save wrote".into())))
    };
    let mut tensor_of = |args: &[Pv]| -> Result<Pv, TErr> {
        if args.len() < 4 {
            return Err(bad());
        }
        let Pv::Storage(kind, key, numel) = &args[0] else { return Err(bad()) };
        let (Pv::Int(off), Pv::Tuple(size), Pv::Tuple(stride)) = (&args[1], &args[2], &args[3]) else { return Err(bad()) };
        if size.len() != stride.len() {
            return Err(bad());
        }
        let mut dims = vec![];
        let mut strides = vec![];
        for (s, st) in size.iter().zip(stride.iter()) {
            let (Pv::Int(s), Pv::Int(st)) = (s, st) else { return Err(bad()) };
            if *s < 0 || *st < 0 {
                return Err(bad());
            }
            dims.push(*s as u64);
            strides.push(*st as u64);
        }
        if dims.len() > PTH_MAX_DIMS {
            return Err((format!("a tensor in {} has more than 64 sizes", name), Some(PTH_BAD.1.into())));
        }
        let too_large = || -> TErr { (format!("a tensor in {} is too large", name), Some("a tensor holds at most 2^34 values".into())) };
        let mut count = 1u64;
        for d in &dims {
            if *d > PTH_MAX_VALUES {
                return Err(too_large());
            }
            count = count.saturating_mul(*d);
        }
        if count > PTH_MAX_VALUES {
            return Err(too_large());
        }
        let mut want = vec![0u64; dims.len()];
        let mut acc = 1u64;
        for k in (0..dims.len()).rev() {
            want[k] = acc;
            acc = acc.saturating_mul(dims[k]);
        }
        if (0..dims.len()).any(|k| dims[k] > 1 && strides[k] != want[k]) {
            let st: Vec<String> = strides.iter().map(|x| x.to_string()).collect();
            return Err((format!("a tensor in {} is not stored in order (strides [{}])", name, st.join(", ")),
                        Some("save it with .contiguous() first".into())));
        }
        let (_, width, dt) = *PTH_TYPES.iter().find(|(t, _, _)| t == kind).unwrap();
        let Some((sa, sn)) = entry(&format!("{}data/{}", prefix, key)) else {
            return Err((format!("the storage {} of a tensor is missing from {}", pth_shown(key), name), Some(PTH_BAD.1.into())));
        };
        let (off, numel) = (*off, *numel);
        if off < 0 || (off as u64).saturating_add(count) > numel as u64 || (numel as u64).saturating_mul(width as u64) > sn as u64 {
            return Err((format!("a tensor in {} does not fit its storage", name), Some(PTH_BAD.1.into())));
        }
        made = made.saturating_add(count * width as u64);
        if made > budget {
            return Err(too_much());
        }
        let (off, count) = (off as usize, count as usize);
        let bytes = &data[sa + off * width..sa + (off + count) * width];
        let at = |i: usize| &bytes[i * width..(i + 1) * width];
        let u16_at = |i: usize| u16::from_le_bytes(at(i).try_into().unwrap());
        let (ntype, d) = match dt {
            "F64" => (DType::F64, Data::F64((0..count).map(|i| f64::from_le_bytes(at(i).try_into().unwrap())).collect())),
            "F32" => (DType::F32, Data::F32((0..count).map(|i| f32::from_le_bytes(at(i).try_into().unwrap())).collect())),
            "BF16" => (DType::F32, Data::F32((0..count).map(|i| f32::from_bits((u16_at(i) as u32) << 16)).collect())),
            "F16" => (DType::F16, Data::F32((0..count).map(|i| f16_to_f64(u16_at(i)) as f32).collect())),
            "I64" => (DType::I64, Data::I64((0..count).map(|i| i64::from_le_bytes(at(i).try_into().unwrap())).collect())),
            "I32" => (DType::I32, Data::I32((0..count).map(|i| i32::from_le_bytes(at(i).try_into().unwrap())).collect())),
            "I16" => (DType::I32, Data::I32((0..count).map(|i| i16::from_le_bytes(at(i).try_into().unwrap()) as i32).collect())),
            "U8" => (DType::I32, Data::I32((0..count).map(|i| at(i)[0] as i32).collect())),
            _ => (DType::I8, Data::I8((0..count).map(|i| at(i)[0] as i8).collect())),
        };
        Ok(Pv::Tensor(wrap(Tensor::from_data(ntype, dims.iter().map(|x| *x as usize).collect(), d))))
    };
    let set = |d: &Rc<std::cell::RefCell<PDict>>, k: Pv, v: Pv| -> Result<(), TErr> {
        let Some(key) = pkey(&k) else { return Err(bad()) };
        let mut d = d.borrow_mut();
        match d.index.get(&key) {
            Some(&at) => d.items[at].1 = v,
            None => {
                let at = d.items.len();
                d.index.insert(key, at);
                d.items.push((k, v));
            }
        }
        Ok(())
    };
    let new_dict = || Pv::Dict(Rc::new(std::cell::RefCell::new(PDict::default())));
    loop {
        ops += 1;
        if ops > PTH_MAX_OPS {
            return Err((format!("data.pkl in {} is too long", name), Some(PTH_BAD.1.into())));
        }
        let op = take!(1)[0];
        match op {
            0x80 => {
                take!(1);
            }
            0x95 => {
                take!(8);
            }
            b'.' => break,
            b'(' => marks.push(m.stack.len()),
            b'}' => m.stack.push(new_dict()),
            b']' => m.stack.push(Pv::List(Rc::new(std::cell::RefCell::new(vec![])))),
            b')' => m.stack.push(Pv::Tuple(Rc::new(vec![]))),
            b'N' => m.stack.push(Pv::None),
            0x88 => m.stack.push(Pv::Bool(true)),
            0x89 => m.stack.push(Pv::Bool(false)),
            b'J' => {
                let b = take!(4);
                m.stack.push(Pv::Int(i32::from_le_bytes(b.try_into().unwrap()) as i64));
            }
            b'K' => {
                let b = take!(1)[0];
                m.stack.push(Pv::Int(b as i64));
            }
            b'M' => {
                let b = take!(2);
                m.stack.push(Pv::Int(u16::from_le_bytes(b.try_into().unwrap()) as i64));
            }
            0x8a => {
                let k = take!(1)[0] as usize;
                if k > 8 {
                    return Err(bad());
                }
                let b = take!(k);
                let mut v = le(b);
                if k > 0 && k < 8 && b[k - 1] & 0x80 != 0 {
                    v |= u64::MAX << (8 * k); // negative: the sign extended
                }
                m.stack.push(Pv::Int(if k == 0 { 0 } else { v as i64 }));
            }
            b'G' => {
                let b = take!(8);
                m.stack.push(Pv::Float(f64::from_be_bytes(b.try_into().unwrap())));
            }
            b'X' | 0x8c | 0x8d => {
                let k = match op { b'X' => 4, 0x8c => 1, _ => 8 };
                let n = le(take!(k));
                if n > p.len() as u64 {
                    return Err(bad());
                }
                let s = take!(n as usize);
                m.stack.push(Pv::Str(Rc::from(String::from_utf8_lossy(s).as_ref())));
            }
            b'q' | b'r' => {
                let k = le(take!(if op == b'q' { 1 } else { 4 }));
                let Some(v) = m.stack.last() else { return Err(bad()) };
                let v = v.clone();
                m.memo.insert(k, v);
            }
            0x94 => {
                let Some(v) = m.stack.last() else { return Err(bad()) };
                let v = v.clone();
                let k = m.memo.len() as u64;
                m.memo.insert(k, v);
            }
            b'h' | b'j' => {
                let k = le(take!(if op == b'h' { 1 } else { 4 }));
                let Some(v) = m.memo.get(&k) else { return Err(bad()) };
                let v = v.clone();
                m.stack.push(v);
            }
            b't' => {
                let Some(at) = marks.pop() else { return Err(bad()) };
                if at > m.stack.len() {
                    return Err(bad());
                }
                let items = m.stack.split_off(at);
                m.stack.push(Pv::Tuple(Rc::new(items)));
            }
            0x85..=0x87 => {
                let k = (op - 0x84) as usize;
                if m.stack.len() < k {
                    return Err(bad());
                }
                let items = m.stack.split_off(m.stack.len() - k);
                m.stack.push(Pv::Tuple(Rc::new(items)));
            }
            b'c' => {
                let rest = &p[i..];
                let Some(j) = rest.iter().position(|b| *b == b'\n') else { return Err(bad()) };
                let Some(j2) = rest[j + 1..].iter().position(|b| *b == b'\n') else { return Err(bad()) };
                let module = String::from_utf8_lossy(&rest[..j]).to_string();
                let nm = String::from_utf8_lossy(&rest[j + 1..j + 1 + j2]).to_string();
                i += j + 1 + j2 + 1;
                let g = glob(&module, &nm)?;
                m.stack.push(g);
            }
            0x93 => {
                let nm = pop!();
                let module = pop!();
                let (Pv::Str(module), Pv::Str(nm)) = (module, nm) else { return Err(bad()) };
                let g = glob(&module, &nm)?;
                m.stack.push(g);
            }
            b'Q' => {
                let pid = pop!();
                let Pv::Tuple(t) = pid else { return Err(bad()) };
                let ok = t.len() == 5;
                let (Some(Pv::Str(tag)), Some(Pv::Glob(kind)), Some(Pv::Str(key)), Some(Pv::Int(numel))) =
                    (t.first(), t.get(1), t.get(2), t.get(4)) else { return Err(bad()) };
                if !ok || tag.as_ref() != "storage" || !PTH_TYPES.iter().any(|(x, _, _)| x == kind) || *numel < 0 {
                    return Err(bad());
                }
                let v = Pv::Storage(kind, key.clone(), *numel);
                m.stack.push(v);
            }
            b'R' => {
                let args = pop!();
                let f = pop!();
                let (Pv::Tuple(args), Pv::Glob(f)) = (args, f) else { return Err(bad()) };
                match f {
                    "dict" if args.is_empty() => m.stack.push(new_dict()),
                    "tensor" => {
                        let t = tensor_of(&args)?;
                        m.stack.push(t);
                    }
                    "parameter" if matches!(args.first(), Some(Pv::Tensor(_))) => m.stack.push(args[0].clone()),
                    _ => return Err(bad()),
                }
            }
            b'b' => {
                pop!();
                if !matches!(m.stack.last(), Some(Pv::Dict(_)) | Some(Pv::Tensor(_))) {
                    return Err(bad());
                }
            }
            b's' => {
                let v = pop!();
                let k = pop!();
                let Some(Pv::Dict(d)) = m.stack.last() else { return Err(bad()) };
                let d = d.clone();
                set(&d, k, v)?;
            }
            b'u' => {
                let Some(at) = marks.pop() else { return Err(bad()) };
                if at > m.stack.len() {
                    return Err(bad());
                }
                let items = m.stack.split_off(at);
                let Some(Pv::Dict(d)) = m.stack.last() else { return Err(bad()) };
                let d = d.clone();
                if items.len() % 2 != 0 || items.chunks(2).any(|kv| pkey(&kv[0]).is_none()) {
                    m.stack.extend(items);
                    return Err(bad());
                }
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    set(&d, k, v)?;
                }
            }
            b'a' => {
                let v = pop!();
                let Some(Pv::List(l)) = m.stack.last() else { return Err(bad()) };
                l.borrow_mut().push(v);
            }
            b'e' => {
                let Some(at) = marks.pop() else { return Err(bad()) };
                if at > m.stack.len() {
                    return Err(bad());
                }
                let items = m.stack.split_off(at);
                let Some(Pv::List(l)) = m.stack.last() else {
                    m.stack.extend(items);
                    return Err(bad());
                };
                l.borrow_mut().extend(items);
            }
            _ => {
                return Err((format!("data.pkl in {} uses pickle opcode {}, which Nunn does not read", name, op),
                            Some(PTH_BAD.1.into())))
            }
        }
        if m.stack.len() > 1_000_000 || m.memo.len() > 1_000_000 {
            return Err(bad());
        }
    }
    let (1, Some(Pv::Dict(d))) = (m.stack.len(), m.stack.first()) else {
        return Err((format!("{} does not hold a map of tensors (a state_dict)", name), Some(PTH_BAD.1.into())));
    };
    let mut out = vec![];
    let mut given = std::collections::HashSet::new();
    for (k, v) in d.borrow().items.iter() {
        let Pv::Str(k) = k else { continue };
        match v {
            Pv::Tensor(t) => {
                // one tensor under two names: shared here (the runtime copies a value before
                // changing it), but counted as values made, as the interpreter's copy is
                if let Value::Tensor(rc) = t {
                    if !given.insert(Rc::as_ptr(rc) as usize) {
                        made = made.saturating_add(rc.borrow().nbytes() as u64);
                        if made > budget {
                            return Err(too_much());
                        }
                    }
                }
                out.push((Value::text(k), t.clone()))
            }
            Pv::Int(x) => out.push((Value::text(k), Value::Int(*x))),
            Pv::Float(x) => out.push((Value::text(k), Value::Float(*x))),
            _ => {}
        }
    }
    Ok(Value::map(out))
}
