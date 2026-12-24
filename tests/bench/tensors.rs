// Safetensors files for the benchmark programs, plain safe Rust: F32 and BF16, read by
// name. (Not a JSON parser: it finds each name the program asks for in the header.)
use std::collections::HashMap;

pub type Tensors = HashMap<String, Vec<f32>>;

fn after<'a>(s: &'a str, key: &str) -> &'a str {
    let at = s.find(key).unwrap_or_else(|| panic!("no {key}"));
    &s[at + key.len()..]
}

/// The number written after "key": in a piece of JSON.
#[allow(dead_code)]
pub fn number(json: &str, key: &str) -> f64 {
    let s = after(json, &format!("\"{key}\"")).trim_start_matches([':', ' ']);
    s[..s.find([',', '}', '\n', ' ', ']']).unwrap()].parse().unwrap()
}

pub fn read(path: &str, names: &[String]) -> Tensors {
    let data = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&data[8..8 + n]).unwrap();
    let body = &data[8 + n..];
    let mut out = HashMap::new();
    for name in names {
        let info = after(header, &format!("\"{name}\""));
        let info = &info[..info.find('}').unwrap()];
        let offs = after(info, "\"data_offsets\"").trim_start_matches([':', ' ', '[']);
        let offs: Vec<usize> = offs[..offs.find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
        let raw = &body[offs[0]..offs[1]];
        let x: Vec<f32> = if info.contains("\"BF16\"") {
            raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
        } else {
            assert!(info.contains("\"F32\""));
            raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        };
        out.insert(name.clone(), x);
    }
    out
}

/// One matrix called c, n by n.
#[allow(dead_code)]
pub fn write(path: &str, n: usize, c: &[f32]) {
    let h = format!("{{\"c\":{{\"dtype\":\"F32\",\"shape\":[{n},{n}],\"data_offsets\":[0,{}]}}}}", c.len() * 4);
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(h.as_bytes());
    out.extend(c.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

/// BENCH_THREADS, or 1.
pub fn threads() -> usize {
    std::env::var("BENCH_THREADS").map_or(1, |t| t.parse().unwrap())
}
