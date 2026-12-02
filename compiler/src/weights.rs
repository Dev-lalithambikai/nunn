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

/// read("model.safetensors"), or with `quantize` (8 or 4) read(path, quantize: 8): every
/// decimal tensor with two or more dimensions is quantized per row as it is read, so a
/// model never needs its full-width weights in memory. Tensors are read from the file
/// one at a time, not the whole file at once.
pub fn read(path: &std::path::Path, name: &str, quantize: Option<u8>) -> Result<Value, TErr> {
    use std::io::{Read, Seek, SeekFrom};
    let ioerr = |e: std::io::Error| (format!("could not read {} ({})", name, e), None);
    let mut file = std::fs::File::open(path).map_err(ioerr)?;
    let size = file.metadata().map_err(ioerr)?.len();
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
    let mut out = vec![];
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
        file.seek(SeekFrom::Start(8 + n as u64 + start as u64)).map_err(ioerr)?;
        if let (Some(bits), true, true) = (quantize, dims.len() >= 2, ntype.is_float()) {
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
            out.push((Value::text(&key), wrap(t)));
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
        out.push((Value::text(&key), wrap(Tensor::from_data(ntype, dims, data))));
    }
    Ok(Value::map(out))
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

pub fn write(path: &std::path::Path, v: &Value) -> Result<(), TErr> {
    let not_map = || -> Result<(), TErr> {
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
    std::fs::write(path, file).map_err(|e| (format!("could not write the file ({})", e), None))
}
