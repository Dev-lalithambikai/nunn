//! from_json(text): JSON to Nunn values, exactly as the interpreter's json.loads gives
//! them: objects become maps (keys in order; a repeated key keeps its first place and
//! its last value), arrays lists, whole numbers int (or a decimal when they do not fit
//! in 64 bits), other numbers f64, true/false bool, null none. NaN, Infinity, lone
//! surrogates and anything that is not strict JSON are mistakes.

use crate::runtime::Value;

pub const BAD: &str = "this is not valid JSON";
pub const BAD_HINT: &str = "JSON looks like {\"name\": [1, 2.5, true, null]}";

struct P<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

type R<T> = Result<T, ()>;

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn value(&mut self) -> R<Value> {
        self.ws();
        self.depth += 1;
        if self.depth > 900 {
            return Err(());
        }
        let v = match self.peek().ok_or(())? {
            b'{' => {
                self.i += 1;
                let mut items: Vec<(Value, Value)> = vec![];
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        if self.peek() != Some(b'"') {
                            return Err(());
                        }
                        let k = self.string()?;
                        self.ws();
                        if self.peek() != Some(b':') {
                            return Err(());
                        }
                        self.i += 1;
                        let v = self.value()?;
                        let key = Value::text(&k);
                        match items.iter_mut().find(|(x, _)| *x == key) {
                            Some(slot) => slot.1 = v,
                            None => items.push((key, v)),
                        }
                        self.ws();
                        match self.peek() {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Value::map(items)
            }
            b'[' => {
                self.i += 1;
                let mut items = vec![];
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                } else {
                    loop {
                        items.push(self.value()?);
                        self.ws();
                        match self.peek() {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Value::list(items)
            }
            b'"' => Value::text(&self.string()?),
            b't' if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Value::Bool(true)
            }
            b'f' if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Value::Bool(false)
            }
            b'n' if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Value::None
            }
            b'-' | b'0'..=b'9' => self.number()?,
            _ => return Err(()),
        };
        self.depth -= 1;
        Ok(v)
    }
    fn digits(&mut self) -> usize {
        let start = self.i;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        self.i - start
    }
    fn number(&mut self) -> R<Value> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(()),
        }
        let mut whole = true;
        // a fraction or exponent counts only when digits follow (as in Python's json)
        if self.peek() == Some(b'.') && matches!(self.s.get(self.i + 1), Some(b'0'..=b'9')) {
            self.i += 1;
            self.digits();
            whole = false;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if self.digits() == 0 {
                self.i = save;
            } else {
                whole = false;
            }
        }
        let t = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| ())?;
        if whole {
            if let Ok(n) = t.parse::<i64>() {
                return Ok(Value::Int(n));
            }
        }
        t.parse::<f64>().map(Value::Float).map_err(|_| ())
    }
    fn hex4(&mut self) -> R<u32> {
        let h = self.s.get(self.i..self.i + 4).ok_or(())?;
        if !h.iter().all(|c| c.is_ascii_hexdigit()) {
            return Err(());
        }
        self.i += 4;
        u32::from_str_radix(std::str::from_utf8(h).map_err(|_| ())?, 16).map_err(|_| ())
    }
    fn string(&mut self) -> R<String> {
        self.i += 1;
        let mut buf: Vec<u8> = vec![];
        loop {
            let c = self.peek().ok_or(())?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(buf).map_err(|_| ()),
                b'\\' => {
                    let e = self.peek().ok_or(())?;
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
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xDC00..0xE000).contains(&lo) {
                                    code = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    self.i = save;
                                }
                            }
                            char::from_u32(code).ok_or(())? // a lone surrogate is a mistake
                        }
                        _ => return Err(()),
                    };
                    buf.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                }
                c if c < 0x20 => return Err(()),
                _ => buf.push(c),
            }
        }
    }
}

pub fn parse(text: &str) -> Option<Value> {
    let mut p = P { s: text.as_bytes(), i: 0, depth: 0 };
    let v = p.value().ok()?;
    p.ws();
    if p.i != p.s.len() {
        return None;
    }
    Some(v)
}
