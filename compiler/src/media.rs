//! Images and audio for compiled Nunn programs, following interpreter/media.py
//! exactly: PNG and WAV read and written by our own code (including the zlib
//! decompressor), the same pixel and sample arithmetic, the same messages.
//! Images and audio are immutable values: every operation makes a new one.

use crate::runtime::{format_g, Value};
use crate::tensor::{self, DType, Tensor};
use std::rc::Rc;

pub type MErr = (String, Option<String>);
pub type MRes<T> = Result<T, MErr>;

fn merr<T>(msg: impl Into<String>) -> MRes<T> {
    Err((msg.into(), None))
}
fn merr_h<T>(msg: impl Into<String>, hint: impl Into<String>) -> MRes<T> {
    Err((msg.into(), Some(hint.into())))
}

// ================================================================= values

/// Pixels as bytes, row by row: height × width × channels.
#[derive(Debug, PartialEq)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub px: Vec<u8>,
}

/// Samples in -1..1 as f32, frame by frame (frames × channels); rate in Hz.
#[derive(Debug)]
pub struct Audio {
    pub channels: usize,
    pub rate: i64,
    pub s: Vec<f32>,
}

impl Image {
    pub fn nbytes(&self) -> usize {
        self.px.len()
    }
    pub fn describe(&self) -> String {
        format!("image {}×{} {}", self.w, self.h, mode(self.c))
    }
}

fn mode(c: usize) -> &'static str {
    match c {
        1 => "gray",
        2 => "gray+alpha",
        3 => "RGB",
        4 => "RGBA",
        _ => "?",
    }
}

impl Audio {
    pub fn frames(&self) -> usize {
        if self.channels == 0 { 0 } else { self.s.len() / self.channels }
    }
    pub fn nbytes(&self) -> usize {
        self.s.len() * 2
    }
    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.rate as f64
    }
    pub fn describe(&self) -> String {
        let ch = match self.channels {
            1 => "mono".to_string(),
            2 => "stereo".to_string(),
            n => format!("{} channels", n),
        };
        // f"{round(seconds, 3):g}"
        let r: f64 = format!("{:.3}", self.seconds()).parse().unwrap_or(0.0);
        format!("audio {} s, {} Hz, {}", format_g(r, 6), self.rate, ch)
    }
    /// numpy's allclose(other, self, atol=1/32768).
    pub fn equal(&self, o: &Audio) -> bool {
        o.rate == self.rate && o.channels == self.channels && o.s.len() == self.s.len()
            && o.s.iter().zip(&self.s).all(|(a, b)| {
                ((*a as f64) - (*b as f64)).abs() <= 1.0 / 32768.0 + 1e-5 * (*b as f64).abs()
            })
    }
}

fn audio(channels: usize, rate: i64, s: Vec<f32>) -> Value {
    Value::Audio(Rc::new(Audio { channels, rate, s }))
}
fn image(w: usize, h: usize, c: usize, px: Vec<u8>) -> Value {
    Value::Image(Rc::new(Image { w, h, c, px }))
}

pub fn field(v: &Value, name: &str) -> Option<Result<Value, MErr>> {
    match v {
        Value::Image(i) => Some(match name {
            "width" => Ok(Value::Int(i.w as i64)),
            "height" => Ok(Value::Int(i.h as i64)),
            "channels" => Ok(Value::Int(i.c as i64)),
            "mode" => Ok(match i.c {
                1..=4 => Value::text(mode(i.c)),
                _ => Value::None,
            }),
            _ => merr_h(format!("an image has no field '{}'", name), "fields: width, height, channels, mode"),
        }),
        Value::Audio(a) => Some(match name {
            "duration" => Ok(Value::qty(a.seconds(), crate::types::TIME, Some(Rc::from("s")), 1.0)),
            "rate" => Ok(Value::qty(a.rate as f64, hz_dims(), Some(Rc::from("Hz")), 1.0)),
            "channels" => Ok(Value::Int(a.channels as i64)),
            "frames" => Ok(Value::Int(a.frames() as i64)),
            _ => merr_h(format!("audio has no field '{}'", name), "fields: duration, rate, channels, frames"),
        }),
        _ => None,
    }
}

fn hz_dims() -> crate::types::Dims {
    crate::types::dpow(&crate::types::TIME, -1)
}

// ================================================================= zlib

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// A zlib stream of stored (uncompressed) deflate blocks: valid everywhere, simple.
fn zlib_store(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut chunks = data.chunks(65535).peekable();
    if chunks.peek().is_none() {
        out.extend([1, 0, 0, 0xff, 0xff]);
    }
    while let Some(c) = chunks.next() {
        out.push(if chunks.peek().is_none() { 1 } else { 0 });
        let n = c.len() as u16;
        out.extend(n.to_le_bytes());
        out.extend((!n).to_le_bytes());
        out.extend_from_slice(c);
    }
    out.extend(adler32(data).to_be_bytes());
    out
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl Bits<'_> {
    fn get(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for i in 0..n {
            let byte = *self.data.get(self.pos)?;
            v |= (((byte >> self.bit) & 1) as u32) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.pos += 1;
            }
        }
        Some(v)
    }
}

/// A canonical Huffman code: counts per length and symbols in order.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Huff {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { counts, symbols }
    }
    fn decode(&self, b: &mut Bits) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self.symbols.get((index + (code - first)) as usize).copied();
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        None
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
                             131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
                              2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
                              13];

/// zlib.decompress: a zlib header, deflate blocks (stored, fixed or dynamic Huffman).
/// It stops once `most` bytes are out: a small file can unpack to a thousand times its size.
fn inflate(data: &[u8], most: usize) -> Option<Vec<u8>> {
    if data.len() < 2 || (data[0] & 0x0f) != 8 || (((data[0] as u16) << 8) | data[1] as u16) % 31 != 0 {
        return None;
    }
    let mut b = Bits { data: &data[2..], pos: 0, bit: 0 };
    let mut out: Vec<u8> = vec![];
    loop {
        let last = b.get(1)?;
        let kind = b.get(2)?;
        match kind {
            0 => {
                if b.bit != 0 {
                    b.bit = 0;
                    b.pos += 1;
                }
                let d = b.data;
                let n = u16::from_le_bytes([*d.get(b.pos)?, *d.get(b.pos + 1)?]) as usize;
                b.pos += 4;
                out.extend_from_slice(d.get(b.pos..b.pos + n)?);
                b.pos += n;
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() {
                        *x = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let hlit = b.get(5)? as usize + 257;
                    let hdist = b.get(5)? as usize + 1;
                    let hclen = b.get(4)? as usize + 4;
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORDER.iter().take(hclen) {
                        cl[o] = b.get(3)? as u8;
                    }
                    let clh = Huff::new(&cl);
                    let mut lens: Vec<u8> = vec![];
                    while lens.len() < hlit + hdist {
                        let sym = clh.decode(&mut b)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last()?;
                                for _ in 0..3 + b.get(2)? {
                                    lens.push(prev);
                                }
                            }
                            17 => lens.extend(std::iter::repeat_n(0, 3 + b.get(3)? as usize)),
                            _ => lens.extend(std::iter::repeat_n(0, 11 + b.get(7)? as usize)),
                        }
                    }
                    (Huff::new(&lens[..hlit]), Huff::new(&lens[hlit..hlit + hdist]))
                };
                loop {
                    if out.len() >= most {
                        return Some(out);
                    }
                    let sym = lit.decode(&mut b)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let i = sym - 257;
                        let len = *LEN_BASE.get(i)? as usize + b.get(*LEN_EXTRA.get(i)? as u32)? as usize;
                        let ds = dist.decode(&mut b)? as usize;
                        let d = *DIST_BASE.get(ds)? as usize + b.get(*DIST_EXTRA.get(ds)? as u32)? as usize;
                        if d > out.len() {
                            return None;
                        }
                        let start = out.len() - d;
                        for k in 0..len {
                            out.push(out[start + k]);
                        }
                    }
                }
            }
            _ => return None,
        }
        if last == 1 || out.len() >= most {
            break;
        }
    }
    Some(out)
}

// ================================================================= PNG, PPM, WAV

fn png_chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut v = (data.len() as u32).to_be_bytes().to_vec();
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    v.extend_from_slice(&body);
    v.extend(crc32(&body).to_be_bytes());
    v
}

fn write_png(img: &Image) -> Vec<u8> {
    let colour = match img.c {
        1 => 0,
        2 => 4,
        3 => 2,
        _ => 6,
    };
    let stride = img.w * img.c;
    let mut raw = Vec::with_capacity(img.h * (stride + 1));
    for y in 0..img.h {
        let row = &img.px[y * stride..(y + 1) * stride];
        raw.push(1); // the "Sub" filter, as the interpreter writes
        for i in 0..stride {
            raw.push(if i >= img.c { row[i].wrapping_sub(row[i - img.c]) } else { row[i] });
        }
    }
    let mut ihdr = (img.w as u32).to_be_bytes().to_vec();
    ihdr.extend((img.h as u32).to_be_bytes());
    ihdr.extend([8, colour, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend(png_chunk(b"IHDR", &ihdr));
    png.extend(png_chunk(b"IDAT", &zlib_store(&raw)));
    png.extend(png_chunk(b"IEND", b""));
    png
}

pub fn read_png(data: &[u8]) -> MRes<Image> {
    if data.len() < 8 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return merr("this is not a PNG file");
    }
    let damaged = || -> MErr { ("damaged PNG".into(), None) };
    let (mut pos, mut idat, mut ihdr) = (8, vec![], None);
    while pos + 8 <= data.len() {
        let n = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &data[pos + 4..pos + 8];
        let body = data.get(pos + 8..pos + 8 + n).ok_or_else(damaged)?;
        match kind {
            b"IHDR" => ihdr = Some(body.to_vec()),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + n;
    }
    let ihdr = ihdr.filter(|h| h.len() >= 13).ok_or_else(damaged)?;
    let w = u32::from_be_bytes(ihdr[0..4].try_into().unwrap()) as usize;
    let h = u32::from_be_bytes(ihdr[4..8].try_into().unwrap()) as usize;
    let (depth, colour, interlace) = (ihdr[8], ihdr[9], ihdr[12]);
    let c = match colour {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 0,
    };
    if depth != 8 || c == 0 || interlace != 0 {
        return merr_h("this PNG uses a format Nunn cannot read yet",
                      "8-bit gray, RGB or RGBA without interlacing is supported");
    }
    // (sizes from the file may be so large that the product does not fit in a word)
    let stride = w.checked_mul(c).filter(|s| *s < usize::MAX).ok_or_else(damaged)?;
    let need = h.checked_mul(stride + 1).ok_or_else(damaged)?;
    // (an IDAT of n bytes never unpacks to more than about 1032 n)
    if w == 0 || h == 0 || need / 1100 > idat.len() {
        return Err(damaged());
    }
    let raw = inflate(&idat, need).ok_or_else(damaged)?;
    if raw.len() < need {
        return Err(damaged());
    }
    let mut out = vec![0u8; h * stride];
    for y in 0..h {
        let ftype = raw[y * (stride + 1)];
        let line = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for i in 0..stride {
            let left = if i >= c { out[y * stride + i - c] as i32 } else { 0 };
            let up = if y > 0 { out[(y - 1) * stride + i] as i32 } else { 0 };
            let ul = if y > 0 && i >= c { out[(y - 1) * stride + i - c] as i32 } else { 0 };
            let pred = match ftype {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => {
                    let p = left + up - ul;
                    let (pa, pb, pc) = ((p - left).abs(), (p - up).abs(), (p - ul).abs());
                    if pa <= pb && pa <= pc { left } else if pb <= pc { up } else { ul }
                }
                f => return merr(format!("damaged PNG (unknown row filter {})", f)),
            };
            out[y * stride + i] = ((line[i] as i32 + pred) % 256) as u8;
        }
    }
    Ok(Image { w, h, c, px: out })
}

fn read_ppm(data: &[u8], ext: &str) -> MRes<Image> {
    // P5/P6, width, height, max value, one whitespace, then the bytes
    let bad = || -> MErr { (format!("cannot read this {} file", ext), None) };
    if data.len() < 2 || data[0] != b'P' || !(data[1] == b'5' || data[1] == b'6') {
        return Err(bad());
    }
    let c = if data[1] == b'6' { 3 } else { 1 };
    let mut pos = 2;
    let mut nums = [0usize; 3];
    for n in nums.iter_mut() {
        let start = pos;
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos == start {
            return Err(bad());
        }
        let d0 = pos;
        while pos < data.len() && data[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == d0 {
            return Err(bad());
        }
        *n = std::str::from_utf8(&data[d0..pos]).unwrap().parse().map_err(|_| bad())?;
    }
    if pos >= data.len() || !data[pos].is_ascii_whitespace() {
        return Err(bad());
    }
    pos += 1;
    let (w, h) = (nums[0], nums[1]);
    let size = w.checked_mul(h).and_then(|n| n.checked_mul(c)).and_then(|n| n.checked_add(pos)).ok_or_else(bad)?;
    let px = data.get(pos..size).ok_or_else(bad)?.to_vec();
    Ok(Image { w, h, c, px })
}

pub fn read_wav(data: &[u8]) -> MRes<Audio> {
    let fail = |why: &str| -> MErr {
        (format!("cannot read this WAV file ({})", why), Some("16-bit or 8-bit PCM WAV is supported".into()))
    };
    if data.len() < 12 || &data[..4] != b"RIFF" {
        return Err(fail("file does not start with RIFF id"));
    }
    if &data[8..12] != b"WAVE" {
        return Err(fail("not a WAVE file"));
    }
    let (mut pos, mut fmt, mut body) = (12, None, None);
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let n = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let n = n.min(data.len());   // (cut short; and a 32-bit machine's sum below never wraps)
        let chunk = &data[pos + 8..(pos + 8 + n).min(data.len())];
        match id {
            b"fmt " => fmt = Some(chunk.to_vec()),
            b"data" => body = Some(chunk.to_vec()),
            _ => {}
        }
        pos += 8 + n + (n & 1);
    }
    let fmt = fmt.filter(|f| f.len() >= 16).ok_or_else(|| fail("fmt chunk and/or data chunk missing"))?;
    let body = body.ok_or_else(|| fail("fmt chunk and/or data chunk missing"))?;
    if u16::from_le_bytes([fmt[0], fmt[1]]) != 1 {
        return Err(fail(&format!("unknown format: {}", u16::from_le_bytes([fmt[0], fmt[1]]))));
    }
    let ch = u16::from_le_bytes([fmt[2], fmt[3]]) as usize;
    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap()) as i64;
    let width = u16::from_le_bytes([fmt[14], fmt[15]]).div_ceil(8) as usize;
    if ch == 0 {
        return Err(fail("bad # of channels"));
    }
    if rate == 0 {
        return Err(fail("0 samples a second"));
    }
    let frames = body.len() / (width * ch).max(1);
    let n = frames * ch;
    let s: Vec<f32> = match width {
        2 => (0..n).map(|i| i16::from_le_bytes([body[2 * i], body[2 * i + 1]]) as f32 / 32768.0).collect(),
        1 => (0..n).map(|i| (body[i] as f32 - 128.0) / 128.0).collect(),
        w => return merr_h(format!("{}-bit WAV files are not supported yet", w * 8), "use 16-bit PCM"),
    };
    Ok(Audio { channels: ch, rate, s })
}

fn write_wav(a: &Audio) -> Vec<u8> {
    let data: Vec<u8> = a.s.iter().flat_map(|x| {
        let v = (x.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
        v.to_le_bytes()
    }).collect();
    let ch = a.channels as u16;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(ch.to_le_bytes());
    out.extend((a.rate as u32).to_le_bytes());
    out.extend((a.rate as u32 * ch as u32 * 2).to_le_bytes());
    out.extend((ch * 2).to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

/// read() of an image or audio file; None when the file is text.
pub fn read_media(path: &std::path::Path, ext: &str) -> Option<MRes<Value>> {
    let ext = format!(".{}", ext);
    let is_image = [".png", ".ppm", ".pgm", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"].contains(&ext.as_str());
    if ext != ".wav" && !is_image {
        return None;
    }
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => return Some(merr(format!("cannot read this file ({})", e))),
    };
    Some(match ext.as_str() {
        ".wav" => read_wav(&data).map(|a| Value::Audio(Rc::new(a))),
        ".png" => read_png(&data).map(|i| Value::Image(Rc::new(i))),
        ".ppm" | ".pgm" => read_ppm(&data, &ext).map(|i| Value::Image(Rc::new(i))),
        _ => merr_h(format!("reading {} images is not in the compiler yet", ext),
                    "PNG works; or run the program with the interpreter, with Pillow installed"),
    })
}

/// The bytes write(path, value) puts in the file for images and audio; None for other values.
pub fn media_bytes(ext: &str, v: &Value) -> Option<MRes<Vec<u8>>> {
    let bytes = match v {
        Value::Image(i) => {
            if ext != "png" {
                return Some(merr_h("images are written as PNG", "use a name ending in .png"));
            }
            write_png(i)
        }
        Value::Audio(a) => {
            if ext != "wav" {
                return Some(merr_h("audio is written as WAV", "use a name ending in .wav"));
            }
            write_wav(a)
        }
        _ => return None,
    };
    Some(Ok(bytes))
}

// ================================================================= built-ins

fn need_image(v: &Value) -> MRes<Rc<Image>> {
    match v {
        Value::Image(i) => Ok(i.clone()),
        other => merr(format!("this needs an image, not a {}", other.type_name())),
    }
}
fn need_audio(v: &Value) -> MRes<Rc<Audio>> {
    match v {
        Value::Audio(a) => Ok(a.clone()),
        other => merr(format!("this needs audio, not a {}", other.type_name())),
    }
}

fn seconds(q: &Value, what: &str) -> MRes<f64> {
    match q {
        Value::Qty(x) if x.dims == crate::types::TIME => Ok(x.value),
        _ => merr(format!("{} must be a time, e.g. 2 s or 500 ms", what)),
    }
}
fn hz(q: &Value, what: &str) -> MRes<f64> {
    match q {
        Value::Qty(x) if x.dims == hz_dims() => Ok(x.value),
        _ => merr(format!("{} must be a frequency, e.g. 440 Hz", what)),
    }
}
/// The rate argument: a frequency or a plain number (int() of it).
fn rate_of(v: Option<&Value>) -> MRes<i64> {
    match v {
        None => Ok(16000),
        Some(q @ Value::Qty(_)) => Ok(hz(q, "the sample rate")? as i64),
        Some(Value::Int(i)) => Ok(*i),
        Some(Value::Float(f)) => Ok(f.trunc() as i64),
        Some(Value::Bool(b)) => Ok(*b as i64),
        Some(_) => merr("the sample rate must be a frequency, e.g. 16000 Hz"),
    }
}
/// Python's round() to a whole number (half to even).
fn pyround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn whole(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => Some(*i),
        _ => None,
    }
}

/// image(tensor): values 0..1 (floats) or 0..255 (whole numbers).
fn image_from(t: &Value) -> MRes<Value> {
    let Value::Tensor(t) = t else { return merr("image() needs a tensor of pixel values") };
    let a = t.borrow().real();
    let shape = a.shape.clone();
    if !(shape.len() == 2 || shape.len() == 3) || (shape.len() == 3 && !(1..=4).contains(&shape[2])) {
        return merr(format!("an image tensor must have shape [h, w] or [h, w, channels], not {}",
                            tensor::shape_text(&shape)));
    }
    let v = a.floats();
    let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let px: Vec<u8> = if a.dtype.is_float() {
        if lo < 0.0 || hi > 1.0 {
            return merr("float pixel values must be between 0 and 1");
        }
        v.iter().map(|x| tensor::round_to(a.dtype, x * 255.0).round_ties_even() as u8).collect()
    } else {
        if lo < 0.0 || hi > 255.0 {
            return merr("whole-number pixel values must be between 0 and 255");
        }
        v.iter().map(|x| *x as u8).collect()
    };
    let c = if shape.len() == 3 { shape[2] } else { 1 };
    Ok(image(shape[1], shape[0], c, px))
}

pub fn gray(i: &Image) -> Value {
    let n = i.w * i.h;
    let px = (0..n).map(|k| {
        let p = &i.px[k * i.c..(k + 1) * i.c];
        if i.c <= 2 {
            return p[0];
        }
        // r·0.299 + g·0.587 + b·0.114 in f32, added in order
        let v = p[0] as f32 * 0.299f32 + p[1] as f32 * 0.587f32 + p[2] as f32 * 0.114f32;
        v.round_ties_even() as u8
    }).collect();
    image(i.w, i.h, 1, px)
}

pub fn resize(i: &Image, w: &Value, h: &Value) -> MRes<Value> {
    let (Some(w), Some(h)) = (whole(w), whole(h)) else {
        return merr_h("the width and height must be whole pixels", "e.g. resize(img, 64, 64)");
    };
    if w <= 0 || h <= 0 {
        return merr_h("the width and height must be whole pixels", "e.g. resize(img, 64, 64)");
    }
    let (w, h) = (w as usize, h as usize);
    let pick = |k: usize, old: usize, new: usize| -> usize {
        (((k as f64 + 0.5) * old as f64 / new as f64).min(old as f64 - 1.0)) as usize
    };
    let mut px = Vec::with_capacity(w * h * i.c);
    for y in 0..h {
        let sy = pick(y, i.h, h);
        for x in 0..w {
            let sx = pick(x, i.w, w);
            let at = (sy * i.w + sx) * i.c;
            px.extend_from_slice(&i.px[at..at + i.c]);
        }
    }
    Ok(image(w, h, i.c, px))
}

fn crop(i: &Image, args: &[Value]) -> MRes<Value> {
    let Some(n) = args.iter().map(whole).collect::<Option<Vec<i64>>>() else {
        return merr_h("the area must be given in whole pixels", "e.g. crop(img, 0, 0, 32, 32)");
    };
    let (x, y, w, h) = (n[0], n[1], n[2], n[3]);
    if x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > i.w as i64 || y + h > i.h as i64 {
        return merr(format!("crop area ({}, {}, {}×{}) is outside the {}×{} image", x, y, w, h, i.w, i.h));
    }
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    let mut px = Vec::with_capacity(w * h * i.c);
    for row in y..y + h {
        let at = (row * i.w + x) * i.c;
        px.extend_from_slice(&i.px[at..at + w * i.c]);
    }
    Ok(image(w, h, i.c, px))
}

fn flip(i: &Image) -> Value {
    let mut px = Vec::with_capacity(i.px.len());
    for y in 0..i.h {
        for x in (0..i.w).rev() {
            let at = (y * i.w + x) * i.c;
            px.extend_from_slice(&i.px[at..at + i.c]);
        }
    }
    image(i.w, i.h, i.c, px)
}

fn pixels(i: &Image) -> Value {
    let vals = i.px.iter().map(|p| (*p as f32 / 255.0f32) as f64).collect();
    tensor::wrap(Tensor::from_floats(DType::F32, vec![i.h, i.w, i.c], vals))
}

fn tone(args: &[Value]) -> MRes<Value> {
    let f = hz(&args[0], "the pitch")?;
    let d = seconds(&args[1], "the duration")?;
    let r = rate_of(args.get(2))?;
    let n = pyround(d * r as f64).max(0) as usize;
    let w = 2.0 * std::f64::consts::PI * f;
    let s = (0..n).map(|k| (0.5 * (w * (k as f64 / r as f64)).sin()) as f32).collect();
    Ok(audio(1, r, s))
}

fn silence(args: &[Value]) -> MRes<Value> {
    let r = rate_of(args.get(1))?;
    let n = pyround(seconds(&args[0], "the duration")? * r as f64).max(0) as usize;
    Ok(audio(1, r, vec![0.0; n]))
}

fn trim(a: &Audio, start: &Value, end: &Value) -> MRes<Value> {
    let (s0, s1) = (seconds(start, "the start")?, seconds(end, "the end")?);
    if !(0.0 <= s0 && s0 < s1 && s1 <= a.seconds() + 1e-9) {
        return merr(format!("cannot trim {} s to {} s from audio that is {} s long", format_g(s0, 6),
                            format_g(s1, 6), format_g(a.seconds(), 6)));
    }
    let (i0, i1) = (pyround(s0 * a.rate as f64) as usize, pyround(s1 * a.rate as f64) as usize);
    let i1 = i1.min(a.frames());
    let i0 = i0.min(i1);
    Ok(audio(a.channels, a.rate, a.s[i0 * a.channels..i1 * a.channels].to_vec()))
}

pub fn join_audio(a: &Audio, b: &Audio) -> MRes<Value> {
    if a.rate != b.rate || a.channels != b.channels {
        return merr("audio clips must have the same sample rate and channels to be joined");
    }
    let mut s = a.s.clone();
    s.extend_from_slice(&b.s);
    Ok(audio(a.channels, a.rate, s))
}

fn mix(a: &Audio, b: &Audio) -> MRes<Value> {
    if a.rate != b.rate || a.channels != b.channels {
        return merr("audio clips must have the same sample rate and channels to be mixed");
    }
    let n = a.s.len().max(b.s.len());
    let s = (0..n).map(|i| {
        let v = 0.0f32 + a.s.get(i).copied().unwrap_or(0.0) + b.s.get(i).copied().unwrap_or(0.0);
        v.clamp(-1.0, 1.0)
    }).collect();
    Ok(audio(a.channels, a.rate, s))
}

fn loudness(a: &Audio) -> Value {
    if a.frames() == 0 {
        return Value::Float(0.0);
    }
    let sq: Vec<f64> = a.s.iter().map(|x| (*x as f64) * (*x as f64)).collect();
    Value::Float((tensor::pairwise_sum(&sq) / sq.len() as f64).sqrt())
}

fn samples(a: &Audio) -> Value {
    let shape = if a.channels == 1 { vec![a.frames()] } else { vec![a.frames(), a.channels] };
    tensor::wrap(Tensor::from_floats(DType::F32, shape, a.s.iter().map(|x| *x as f64).collect()))
}

fn volume(a: &Audio, f: &Value) -> MRes<Value> {
    let f = match f {
        Value::Int(i) => *i as f32,
        Value::Float(x) => *x as f32,
        _ => return merr("the factor must be a number, e.g. volume(clip, 0.5)"),
    };
    Ok(audio(a.channels, a.rate, a.s.iter().map(|x| (x * f).clamp(-1.0, 1.0)).collect()))
}

pub fn chunks(v: &Value, size: &Value) -> MRes<Value> {
    match v {
        Value::Text(t) => {
            let Some(n) = whole(size).filter(|n| *n > 0) else {
                return merr("chunks(text, n) needs a whole number of words per piece");
            };
            let w: Vec<&str> = t.split(crate::runtime::is_space).filter(|w| !w.is_empty()).collect();
            Ok(Value::list(w.chunks(n as usize).map(|c| Value::text(&c.join(" "))).collect()))
        }
        Value::Audio(a) => {
            let step = pyround(seconds(size, "the piece length")? * a.rate as f64);
            if step <= 0 {
                return merr("the piece length must be more than zero");
            }
            let step = step as usize * a.channels;
            Ok(Value::list(a.s.chunks(step).map(|c| audio(a.channels, a.rate, c.to_vec())).collect()))
        }
        _ => merr("chunks() splits text (by words) or audio (by time)"),
    }
}

/// tokens(): Python's re.findall(r"\w+", text.lower()).
pub fn tokens(t: &str) -> Value {
    let low = t.to_lowercase();
    let mut out = vec![];
    let mut cur = String::new();
    for c in low.chars() {
        if crate::wordchars::is_word_char(c) {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(Value::text(&cur));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(Value::text(&cur));
    }
    Value::list(out)
}

/// The media built-ins; None when `name` is not one of them (or not about media).
pub fn builtin(name: &str, args: &[Value]) -> Option<MRes<Value>> {
    let bad = || -> MErr { (format!("{}() could not use those values", name), None) };
    let n = args.len();
    let r = match name {
        "image" if n == 1 => image_from(&args[0]),
        "gray" if n == 1 => need_image(&args[0]).map(|i| gray(&i)),
        "resize" if n == 3 => need_image(&args[0]).and_then(|i| resize(&i, &args[1], &args[2])),
        "crop" if n == 5 => need_image(&args[0]).and_then(|i| crop(&i, &args[1..])),
        "flip" if n == 1 => need_image(&args[0]).map(|i| flip(&i)),
        "pixels" if n == 1 => need_image(&args[0]).map(|i| pixels(&i)),
        "tone" if n == 2 || n == 3 => tone(args),
        "silence" if n == 1 || n == 2 => silence(args),
        "volume" if n == 2 => need_audio(&args[0]).and_then(|a| volume(&a, &args[1])),
        "mix" if n == 2 => need_audio(&args[0]).and_then(|a| match &args[1] {
            Value::Audio(b) => mix(&a, b),
            other => merr(format!("this needs audio, not a {}", other.type_name())),
        }),
        "loudness" if n == 1 => need_audio(&args[0]).map(|a| loudness(&a)),
        "samples" if n == 1 => need_audio(&args[0]).map(|a| samples(&a)),
        "trim" if n == 3 => match &args[0] {
            Value::Audio(a) => trim(a, &args[1], &args[2]),
            _ => merr("trim(text) removes spaces at both ends; trim(audio, start, end) cuts audio"),
        },
        "trim" if n == 1 && !matches!(args[0], Value::Text(_)) => {
            merr("trim(text) removes spaces at both ends; trim(audio, start, end) cuts audio")
        }
        "chunks" if n == 2 => chunks(&args[0], &args[1]),
        "tokens" if n == 1 => match &args[0] {
            Value::Text(t) => Ok(tokens(t)),
            other => merr(format!("this needs text, not a {}", other.type_name())),
        },
        "image" | "gray" | "resize" | "crop" | "flip" | "pixels" | "tone" | "silence" | "volume" | "mix"
        | "loudness" | "samples" | "chunks" | "tokens" => Err(bad()),
        _ => return None,
    };
    Some(r)
}
