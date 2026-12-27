//! The vector store for compiled Nunn programs, following interpreter/vectors.py
//! exactly: the built-in embedders (hashed words and trigrams, image layout and
//! colour, audio frequency bands), 8-bit and f16 storage, the HNSW graph (with
//! Python's heapq order), BM25 keywords, hybrid ranking, filters and folders.

use crate::media::{self, Audio, Image};
use crate::runtime::{show, Value};
use crate::tensor::{pairwise_f32, pairwise_sum, round_to, DType};
use crate::ziggurat::Pcg64;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

pub type SErr = (String, Option<String>);
pub type SRes<T> = Result<T, SErr>;

fn serr<T>(msg: impl Into<String>) -> SRes<T> {
    Err((msg.into(), None))
}
fn serr_h<T>(msg: impl Into<String>, hint: impl Into<String>) -> SRes<T> {
    Err((msg.into(), Some(hint.into())))
}


// ================================================================ embedding

/// zlib.crc32(data, start)
fn crc32(data: &[u8], start: u32) -> u32 {
    let mut c = !start;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

const STOP: &[&str] = &["a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "how",
    "what", "when", "where", "which", "who", "why", "do", "does", "did", "can", "will", "would", "should", "could",
    "has", "have", "had", "not", "no", "so", "than", "then", "there", "their", "they", "them", "we", "you", "your",
    "our", "i", "he", "she", "his", "her", "my", "me", "us", "into", "about", "over", "under", "each", "any", "all",
    "some", "more", "most", "very", "just", "also"];

/// Words of a text, without filler words (unless that leaves nothing).
fn tokens(t: &str) -> Vec<String> {
    let Value::List(l) = media::tokens(t) else { return vec![] };
    let toks: Vec<String> = l.borrow().iter().map(|v| show(v)).collect();
    let kept: Vec<String> = toks.iter().filter(|w| !STOP.contains(&w.as_str())).cloned().collect();
    let words = if kept.is_empty() { toks } else { kept };
    words.iter().map(|w| stem(w)).collect()
}

/// A light English stem, so "boils" finds "boil": a plural or -s ending is dropped
/// ("ies" becomes "y"); "ss", "us" and "is" endings and short words stay. Lengths are
/// counted in characters, as in the interpreter.
fn stem(w: &str) -> String {
    let n = w.chars().count();
    if n > 4 && w.ends_with("ies") {
        return format!("{}y", &w[..w.len() - 3]);
    }
    if n > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

/// v[i] += x for an f32 vector and a Python float (numpy: the float becomes f32).
fn add32(v: &mut [f32], i: usize, x: f64) {
    v[i] += x as f32;
}

fn embed_text(t: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0f32; dim];
    let mut counts: Vec<(String, usize)> = vec![];
    for tok in tokens(t) {
        match counts.iter_mut().find(|(w, _)| *w == tok) {
            Some(c) => c.1 += 1,
            None => counts.push((tok, 1)),
        }
    }
    for (tok, n) in counts {
        let w = 1.0 + (n as f64).ln();
        let h = crc32(tok.as_bytes(), 0);
        add32(&mut v, h as usize % dim, if (h >> 16) & 1 == 1 { w } else { -w });
        let padded: Vec<char> = format!("<{}>", tok).chars().collect();
        for i in 0..padded.len().saturating_sub(2) {
            let g: String = padded[i..i + 3].iter().collect();
            let g = crc32(g.as_bytes(), 7);
            add32(&mut v, g as usize % dim, if (g >> 16) & 1 == 1 { 0.4 * w } else { -0.4 * w });
        }
    }
    v
}

thread_local! {
    static PROJ: RefCell<HashMap<(usize, usize, u64), Rc<Vec<f32>>>> = RefCell::new(HashMap::new());
}

/// Each row of A (rows × n, f32) dotted with q, in f32, added in numpy's pairwise order.
fn rows_dot(a: &[f32], n: usize, q: &[f32]) -> Vec<f32> {
    if n == 0 {
        return vec![0.0; a.len()];
    }
    a.chunks(n).map(|row| {
        let prods: Vec<f64> = row.iter().zip(q).map(|(x, y)| (x * y) as f64).collect();
        pairwise_f32(&prods)
    }).collect()
}

fn project(feats: &[f32], dim: usize, seed: u64) -> Vec<f32> {
    let n = feats.len();
    let p = PROJ.with(|m| {
        m.borrow_mut().entry((n, dim, seed)).or_insert_with(|| {
            let mut g = Pcg64::new(seed);
            let s = (n as f64).sqrt() as f32;
            Rc::new((0..dim * n).map(|_| (g.normal() as f32) / s).collect())
        }).clone()
    });
    rows_dot(&p, n, feats)
}

fn mean32(v: &[f32]) -> f32 {
    let d: Vec<f64> = v.iter().map(|x| *x as f64).collect();
    pairwise_f32(&d) / v.len() as f32
}

fn embed_image(img: &Image, dim: usize) -> Vec<f32> {
    let Value::Image(g) = media::gray(img) else { unreachable!() };
    let Ok(Value::Image(small)) = media::resize(&g, &Value::Int(8), &Value::Int(8)) else { unreachable!() };
    let small: Vec<f32> = small.px.iter().map(|p| *p as f32 / 255.0).collect();
    let m = mean32(&small);
    let mut feats: Vec<f32> = small.iter().map(|x| x - m).collect();
    let mut hist = vec![0f32; 64];
    for k in 0..img.w * img.h {
        let p = &img.px[k * img.c..(k + 1) * img.c];
        let (r, g, b) = if img.c >= 3 { (p[0], p[1], p[2]) } else { (p[0], p[0], p[0]) };
        hist[(r / 64) as usize * 16 + (g / 64) as usize * 4 + (b / 64) as usize] += 1.0;
    }
    let total = pairwise_f32(&hist.iter().map(|x| *x as f64).collect::<Vec<_>>());
    let div = if total > 1.0 { total } else { 1.0 };
    feats.extend(hist.iter().map(|h| (h / div).sqrt()));
    project(&feats, dim, 11)
}

/// |FFT| of x zero-padded to a power of two (bins 0..n/2), the interpreter's radix-2 FFT.
fn spectrum(x: &[f64]) -> (Vec<f64>, usize) {
    let mut n = 2usize;
    while n < x.len() {
        n *= 2;
    }
    let bits = n.trailing_zeros();
    let mut re = vec![0f64; n];
    let mut im = vec![0f64; n];
    for i in 0..n {
        let j = (i as u64).reverse_bits() >> (64 - bits);
        re[i] = x.get(j as usize).copied().unwrap_or(0.0);
    }
    let mut size = 2;
    while size <= n {
        let half = size / 2;
        let wr: Vec<f64> = (0..half).map(|k| (-2.0 * std::f64::consts::PI * k as f64 / size as f64).cos()).collect();
        let wi: Vec<f64> = (0..half).map(|k| (-2.0 * std::f64::consts::PI * k as f64 / size as f64).sin()).collect();
        for start in (0..n).step_by(size) {
            for k in 0..half {
                let (a, b) = (start + k, start + k + half);
                let (ar, ai, br, bi) = (re[a], im[a], re[b], im[b]);
                let tr = wr[k] * br - wi[k] * bi;
                let ti = wr[k] * bi + wi[k] * br;
                re[a] = ar + tr;
                im[a] = ai + ti;
                re[b] = ar - tr;
                im[b] = ai - ti;
            }
        }
        size *= 2;
    }
    let m = n / 2 + 1;
    ((0..m).map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt()).collect(), n)
}

fn embed_audio(a: &Audio, dim: usize) -> Vec<f32> {
    let frames = a.frames();
    if frames == 0 {
        return vec![0.0; dim];
    }
    let ch = a.channels;
    let mono: Vec<f32> = (0..frames).map(|f| {
        let vals: Vec<f64> = a.s[f * ch..(f + 1) * ch].iter().map(|x| *x as f64).collect();
        pairwise_f32(&vals) / ch as f32
    }).collect();
    let k = frames;
    let x: Vec<f64> = (0..k).map(|i| {
        let w = if k > 1 { 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (k - 1) as f64).cos() } else { 1.0 };
        mono[i] as f64 * w
    }).collect();
    let (spec, n) = spectrum(&x);
    let rate = a.rate as f64;
    let top = 80f64.max(8000f64.min(rate / 2.0));
    let edges: Vec<f64> = (0..65).map(|i| 40.0 * (top / 40.0).powf(i as f64 / 64.0)).collect();
    let freq = |b: usize| (b as i64 * a.rate) as f64 / n as f64;
    let mut bands = vec![];
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let len = spec.len();
        let mut b0 = 0f64.max((lo * n as f64 / rate).ceil()) as usize;
        let mut b1 = (len as f64).min((hi * n as f64 / rate).ceil()) as usize;
        while b0 > 0 && freq(b0 - 1) >= lo {
            b0 -= 1;
        }
        while b0 < len && freq(b0) < lo {
            b0 += 1;
        }
        while b1 > 0 && freq(b1 - 1) >= hi {
            b1 -= 1;
        }
        while b1 < len && freq(b1) < hi {
            b1 += 1;
        }
        bands.push(if b1 > b0 { pairwise_sum(&spec[b0..b1]) as f32 } else { 0.0 });
    }
    let total = pairwise_f32(&bands.iter().map(|x| *x as f64).collect::<Vec<_>>()) + 1e-9f32;
    let bands: Vec<f32> = bands.iter().map(|b| ((b / total * 64.0) as f64).ln_1p() as f32).collect();
    let m = mean32(&bands);
    let feats: Vec<f32> = bands.iter().map(|b| b - m).collect();
    project(&feats, dim, 23)
}

fn kind_of(v: &Value) -> SRes<&'static str> {
    Ok(match v {
        Value::Text(_) => "text",
        Value::Image(_) => "image",
        Value::Audio(_) => "audio",
        Value::Tensor(_) => "vector",
        _ => return serr("a store holds text, images, audio or vectors, not this value"),
    })
}

/// embed(): a value as a unit-length f32 vector.
pub fn embed(v: &Value, dim: usize) -> SRes<Vec<f32>> {
    let x: Vec<f32> = match (kind_of(v)?, v) {
        ("vector", Value::Tensor(t)) => {
            let x: Vec<f32> = t.borrow().real().floats().iter().map(|f| round_to(DType::F32, *f) as f32).collect();
            if x.len() != dim {
                return serr_h(format!("this vector has {} numbers but the store uses {}", x.len(), dim),
                              format!("make the store with store(dim: {})", x.len()));
            }
            x
        }
        (_, Value::Text(t)) => embed_text(t, dim),
        (_, Value::Image(i)) => embed_image(i, dim),
        (_, Value::Audio(a)) => embed_audio(a, dim),
        _ => unreachable!(),
    };
    let n = pairwise_sum(&x.iter().map(|f| (*f as f64) * (*f as f64)).collect::<Vec<_>>()).sqrt();
    Ok(if n > 0.0 { let n = n as f32; x.iter().map(|f| f / n).collect() } else { x })
}

// ================================================================ Python's heapq

type Item = (f64, usize);

fn less(a: &Item, b: &Item) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}
fn sift_down(h: &mut [Item], start: usize, mut pos: usize) {
    let item = h[pos];
    while pos > start {
        let parent = (pos - 1) >> 1;
        if less(&item, &h[parent]) {
            h[pos] = h[parent];
            pos = parent;
            continue;
        }
        break;
    }
    h[pos] = item;
}
fn sift_up(h: &mut [Item], mut pos: usize) {
    let (end, start, item) = (h.len(), pos, h[pos]);
    let mut child = 2 * pos + 1;
    while child < end {
        let right = child + 1;
        if right < end && !less(&h[child], &h[right]) {
            child = right;
        }
        h[pos] = h[child];
        pos = child;
        child = 2 * pos + 1;
    }
    h[pos] = item;
    sift_down(h, start, pos);
}
fn heapify(h: &mut [Item]) {
    for i in (0..h.len() / 2).rev() {
        sift_up(h, i);
    }
}
fn heappush(h: &mut Vec<Item>, x: Item) {
    h.push(x);
    let n = h.len() - 1;
    sift_down(h, 0, n);
}
fn heappop(h: &mut Vec<Item>) -> Item {
    let last = h.pop().unwrap();
    if h.is_empty() {
        return last;
    }
    let top = h[0];
    h[0] = last;
    sift_up(h, 0);
    top
}

// ================================================================ HNSW index

#[derive(Clone)]
struct Hnsw {
    m: usize,
    m0: usize,
    ef_c: usize,
    ml: f64,
    rng_state: u128,
    rng_inc: u128,
    links: Vec<Vec<Vec<usize>>>,
    entry: Option<usize>,
    top: usize,
}

/// What the graph needs from its store: similarities (8-bit) and vectors (f16).
struct View<'a> {
    dim: usize,
    q8: &'a [i8],
    scale: &'a [f32],
    f16: &'a [f32],
}

impl View<'_> {
    fn sims(&self, q: &[f32], ids: &[usize]) -> Vec<f32> {
        ids.iter().map(|&i| {
            let prods: Vec<f64> = self.q8[i * self.dim..(i + 1) * self.dim].iter().zip(q)
                .map(|(x, y)| (*x as f32 * y) as f64).collect();
            pairwise_f32(&prods) * self.scale[i]
        }).collect()
    }
    fn vec(&self, i: usize) -> Vec<f32> {
        self.f16[i * self.dim..(i + 1) * self.dim].to_vec()
    }
}

impl Hnsw {
    fn new(seed: u64) -> Hnsw {
        let g = Pcg64::new(seed);
        let m = 12;
        Hnsw { m, m0: 2 * m, ef_c: 64, ml: 1.0 / (m as f64).ln(), rng_state: g.state, rng_inc: g.inc(), links: vec![],
               entry: None, top: 0 }
    }
    fn random(&mut self) -> f64 {
        let mut g = Pcg64::from_parts(self.rng_state, self.rng_inc);
        let r = g.next_double();
        self.rng_state = g.state;
        r
    }
    /// copy(): the same graph, with a generator seeded from this one's state.
    fn copy(&self) -> Hnsw {
        let mut h = Hnsw::new((self.rng_state % (1u128 << 32)) as u64);
        h.links = self.links.clone();
        h.entry = self.entry;
        h.top = self.top;
        h
    }

    fn search_layer(&self, v: &View, q: &[f32], eps: &[usize], ef: usize, lev: usize) -> Vec<Item> {
        let mut visited: Vec<bool> = vec![false; self.links.len()];
        for e in eps {
            visited[*e] = true;
        }
        let s0 = v.sims(q, eps);
        let mut cand: Vec<Item> = s0.iter().zip(eps).map(|(s, e)| (-(*s as f64), *e)).collect();
        let mut res: Vec<Item> = s0.iter().zip(eps).map(|(s, e)| (*s as f64, *e)).collect();
        heapify(&mut cand);
        heapify(&mut res);
        while res.len() > ef {
            heappop(&mut res);
        }
        while !cand.is_empty() {
            let (negs, c) = heappop(&mut cand);
            if res.len() >= ef && -negs < res[0].0 {
                break;
            }
            let nbrs: Vec<usize> = self.links[c][lev].iter().copied().filter(|n| !visited[*n]).collect();
            if nbrs.is_empty() {
                continue;
            }
            for n in &nbrs {
                visited[*n] = true;
            }
            for (s, n) in v.sims(q, &nbrs).into_iter().zip(nbrs) {
                let s = s as f64;
                if res.len() < ef || s > res[0].0 {
                    heappush(&mut cand, (-s, n));
                    heappush(&mut res, (s, n));
                    if res.len() > ef {
                        heappop(&mut res);
                    }
                }
            }
        }
        res.sort_by(|a, b| if less(b, a) { std::cmp::Ordering::Less } else if less(a, b) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        });
        res
    }

    fn select(&self, v: &View, found: &[Item], m: usize) -> Vec<usize> {
        let (mut chosen, mut spare): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        for &(s, c) in found {
            if chosen.len() >= m {
                break;
            }
            let vc = v.vec(c);
            let near = !chosen.is_empty()
                && v.sims(&vc, &chosen).iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64 >= s;
            if near { spare.push(c) } else { chosen.push(c) }
        }
        let k = m.saturating_sub(chosen.len()).min(spare.len());
        chosen.extend_from_slice(&spare[..k]);
        chosen
    }

    fn insert(&mut self, v: &View, i: usize, q: &[f32]) {
        let lvl = (-(1.0 - self.random()).ln() * self.ml) as usize;
        self.links.push(vec![vec![]; lvl + 1]);
        let Some(entry) = self.entry else {
            self.entry = Some(i);
            self.top = lvl;
            return;
        };
        let mut ep = vec![entry];
        let mut lev = self.top;
        while lev > lvl {
            ep = vec![self.search_layer(v, q, &ep, 1, lev)[0].1];
            lev -= 1;
        }
        for lev in (0..=lvl.min(self.top)).rev() {
            let found = self.search_layer(v, q, &ep, self.ef_c, lev);
            let m = if lev == 0 { self.m0 } else { self.m };
            self.links[i][lev] = self.select(v, &found, m);
            for n in self.links[i][lev].clone() {
                self.links[n][lev].push(i);
                if self.links[n][lev].len() > m {
                    let vn = v.vec(n);
                    let l = self.links[n][lev].clone();
                    let s = v.sims(&vn, &l);
                    let mut pairs: Vec<Item> = s.iter().map(|x| *x as f64).zip(l).collect();
                    pairs.sort_by(|a, b| if less(b, a) { std::cmp::Ordering::Less } else if less(a, b) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    });
                    self.links[n][lev] = self.select(v, &pairs, m);
                }
            }
            ep = found.iter().map(|(_, n)| *n).collect();
        }
        if lvl > self.top {
            self.entry = Some(i);
            self.top = lvl;
        }
    }

    fn search(&self, v: &View, q: &[f32], k: usize, ef: usize) -> Vec<Item> {
        let Some(entry) = self.entry else { return vec![] };
        let mut ep = vec![entry];
        for lev in (1..=self.top).rev() {
            ep = vec![self.search_layer(v, q, &ep, 1, lev)[0].1];
        }
        self.search_layer(v, q, &ep, ef.max(k), 0)
    }
}

// ================================================================ BM25

#[derive(Clone, Default)]
struct Bm25 {
    post: Vec<(String, Vec<(usize, usize)>)>,
    lens: Vec<(usize, usize)>,
}

impl Bm25 {
    fn add(&mut self, i: usize, text: &str) {
        let toks = tokens(text);
        self.lens.push((i, toks.len()));
        for t in toks {
            let at = match self.post.iter().position(|(w, _)| *w == t) {
                Some(p) => p,
                None => {
                    self.post.push((t, vec![]));
                    self.post.len() - 1
                }
            };
            let d = &mut self.post[at].1;
            match d.iter_mut().find(|(id, _)| *id == i) {
                Some(e) => e.1 += 1,
                None => d.push((i, 1)),
            }
        }
    }
    fn search(&self, text: &str) -> Vec<(usize, f64)> {
        if self.lens.is_empty() {
            return vec![];
        }
        let (k1, b) = (1.2, 0.75);
        let n = self.lens.len();
        let total: usize = self.lens.iter().map(|(_, l)| l).sum();
        let mut avg = total as f64 / n as f64;
        if avg == 0.0 {
            avg = 1.0;
        }
        let mut scores: Vec<(usize, f64)> = vec![];
        let mut seen: Vec<String> = vec![];
        for t in tokens(text) {
            if seen.contains(&t) {
                continue;
            }
            seen.push(t.clone());
            let Some((_, d)) = self.post.iter().find(|(w, _)| *w == t) else { continue };
            let df = d.len() as f64;
            let idf = (1.0 + (n as f64 - df + 0.5) / (df + 0.5)).ln();
            for &(i, tf) in d {
                let tf = tf as f64;
                let len = self.lens.iter().find(|(id, _)| *id == i).map(|(_, l)| *l).unwrap_or(0) as f64;
                let add = idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * len / avg));
                match scores.iter_mut().find(|(id, _)| *id == i) {
                    Some(e) => e.1 += add,
                    None => scores.push((i, 0.0 + add)),
                }
            }
        }
        scores
    }
}

// ================================================================ the store

#[derive(Clone)]
pub struct Store {
    // (Debug is written by hand below: the graph is too big to print)
    pub dim: usize,
    q8: Vec<i8>,
    scale: Vec<f32>,
    f16: Vec<f32>,
    values: Vec<Value>,
    meta: Vec<Vec<(Value, Value)>>,
    index: Hnsw,
    words: Bm25,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.describe())
    }
}

fn map_set(m: &mut Vec<(Value, Value)>, k: Value, v: Value) {
    match m.iter_mut().find(|(x, _)| *x == k) {
        Some(e) => e.1 = v,
        None => m.push((k, v)),
    }
}

impl Store {
    pub fn new(dim: &Value) -> SRes<Store> {
        crate::runtime::STORES_MADE.store(true, std::sync::atomic::Ordering::Relaxed);
        let dim = match dim {
            Value::Int(d) if (1..=8192).contains(d) => *d as usize,
            _ => return serr("a store's dim must be a whole number from 1 to 8192"),
        };
        Ok(Store { dim, q8: vec![], scale: vec![], f16: vec![], values: vec![], meta: vec![], index: Hnsw::new(0),
                   words: Bm25::default() })
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn copy(&self) -> Store {
        let mut s = self.clone();
        s.values = self.values.iter().map(|v| v.owned()).collect();
        s.index = self.index.copy();
        s
    }
    pub fn equal(&self, o: &Store) -> bool {
        o.dim == self.dim && o.len() == self.len() && o.f16 == self.f16 && o.meta == self.meta
    }
    pub fn nbytes(&self) -> usize {
        let links: usize = self.index.links.iter().map(|node| node.iter().map(|l| l.len()).sum::<usize>()).sum();
        self.q8.len() + self.scale.len() * 4 + self.f16.len() * 2 + links * 4
    }
    fn view(&self) -> View<'_> {
        View { dim: self.dim, q8: &self.q8, scale: &self.scale, f16: &self.f16 }
    }
    pub fn get(&self, i: &Value) -> SRes<Value> {
        match i {
            Value::Int(k) if *k >= 0 && (*k as usize) < self.len() => Ok(self.values[*k as usize].clone()),
            _ => serr(format!("no item {} in this store (it has {})", show(i), self.len())),
        }
    }

    pub fn add(&mut self, value: &Value, meta: &Value, vector: &Value) -> SRes<usize> {
        let meta = match meta {
            Value::None => vec![],
            Value::Map(m) => m.borrow().to_vec(),
            _ => return serr("the details for an item must be a map, e.g. {\"source\": \"notes.txt\"}"),
        };
        let x = embed(if matches!(vector, Value::None) { value } else { vector }, self.dim)?;
        if !matches!(vector, Value::None | Value::Tensor(_)) {
            return serr("vector: must be a tensor of numbers");
        }
        let top = x.iter().fold(0f32, |m, v| if v.abs() > m { v.abs() } else { m }) as f64;
        let top = if top == 0.0 { 1.0 } else { top };
        let i = self.len();
        let t32 = top as f32;
        self.q8.extend(x.iter().map(|v| (v / t32 * 127.0).round_ties_even() as i8));
        self.scale.push((top / 127.0) as f32);
        self.f16.extend(x.iter().map(|v| round_to(DType::F16, *v as f64) as f32));
        let mut m = vec![(Value::text("type"), Value::text(kind_of(value)?))];
        for (k, v) in meta {
            map_set(&mut m, k, v);
        }
        self.values.push(value.clone());
        self.meta.push(m);
        if let Value::Text(t) = value {
            self.words.add(i, t);
        }
        let mut index = std::mem::replace(&mut self.index, Hnsw::new(0));
        index.insert(&self.view(), i, &x);
        self.index = index;
        Ok(i)
    }

    fn matches(&self, i: usize, w: &[(Value, Value)]) -> bool {
        let m = &self.meta[i];
        w.iter().all(|(k, v)| m.iter().any(|(mk, mv)| mk == k && mv == v))
    }

    /// search(store, query, top, where, mode, vector)
    pub fn search(&self, query: &Value, top: &Value, wher: &Value, mode: &Value, vector: &Value) -> SRes<Value> {
        let top = match top {
            Value::Int(t) if *t >= 1 => *t as usize,
            _ => return serr("top: must be a whole number of results, 1 or more"),
        };
        let mode = match mode {
            Value::Text(m) if ["hybrid", "meaning", "keyword"].contains(&&**m) => m.to_string(),
            other => return serr_h(format!("unknown search mode '{}'", show(other)), "use hybrid, meaning or keyword"),
        };
        let wher: Option<Vec<(Value, Value)>> = match wher {
            Value::None => None,
            Value::Map(m) => Some(m.borrow().to_vec()),
            _ => return serr("where: must be a map, e.g. where: {\"type\": \"image\"}"),
        };
        if self.values.is_empty() {
            return Ok(Value::list(vec![]));
        }
        let mut allowed: Option<Vec<usize>> = None;
        if let Some(w) = wher.as_ref().filter(|w| !w.is_empty()) {
            let a: Vec<usize> = (0..self.len()).filter(|i| self.matches(*i, w)).collect();
            if a.is_empty() {
                return Ok(Value::list(vec![]));
            }
            allowed = Some(a);
        }
        let wide = (top * 4).max(20);
        let mut meaning: Vec<(usize, f64)> = vec![];
        let mut keyword: Vec<(usize, f64)> = vec![];
        if mode != "keyword" {
            let q = embed(if matches!(vector, Value::None) { query } else { vector }, self.dim)?;
            let cands: Vec<usize> = match &allowed {
                Some(a) if a.len() <= 2000 => a.clone(),
                _ => {
                    let mut c: Vec<usize> = self.index.search(&self.view(), &q, wide, 64.max(wide * 2)).iter()
                        .map(|(_, n)| *n).collect();
                    if let Some(a) = &allowed {
                        c.retain(|x| a.contains(x));
                    }
                    c
                }
            };
            for &c in &cands {
                let prods: Vec<f64> = self.f16[c * self.dim..(c + 1) * self.dim].iter().zip(&q)
                    .map(|(x, y)| (x * y) as f64).collect();
                let s = pairwise_f32(&prods) as f64;
                match meaning.iter_mut().find(|(i, _)| *i == c) {
                    Some(e) => e.1 = s,
                    None => meaning.push((c, s)),
                }
            }
        }
        if mode != "meaning" {
            if let Value::Text(t) = query {
                keyword = self.words.search(t);
                if let Some(a) = &allowed {
                    keyword.retain(|(i, _)| a.contains(i));
                }
            }
        }
        let by_score = |v: &[(usize, f64)]| -> Vec<(usize, f64)> {
            let mut r = v.to_vec();
            r.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            r
        };
        let ranked = if mode == "meaning" || (mode == "hybrid" && keyword.is_empty()) {
            by_score(&meaning)
        } else if mode == "keyword" {
            by_score(&keyword)
        } else {
            let mut fused: Vec<(usize, f64)> = vec![];
            for scores in [&meaning, &keyword] {
                for (rank, (i, _)) in by_score(scores).into_iter().take(wide).enumerate() {
                    let add = 1.0 / (60 + rank) as f64;
                    match fused.iter_mut().find(|(x, _)| *x == i) {
                        Some(e) => e.1 += add,
                        None => fused.push((i, 0.0 + add)),
                    }
                }
            }
            by_score(&fused)
        };
        let mut out = vec![];
        for (i, s) in ranked.into_iter().take(top) {
            let score: f64 = format!("{:.4}", s).parse().unwrap_or(s);
            let mut hit = vec![(Value::text("id"), Value::Int(i as i64)), (Value::text("score"), Value::Float(score))];
            for (k, v) in &self.meta[i] {
                map_set(&mut hit, k.clone(), v.clone());
            }
            map_set(&mut hit, Value::text("value"), self.values[i].clone());
            out.push(Value::map(hit));
        }
        Ok(Value::list(out))
    }

    pub fn describe(&self) -> String {
        let mut kinds: Vec<(String, usize)> = vec![];
        for m in &self.meta {
            let k = m.iter().find(|(k, _)| *k == Value::text("type")).map(|(_, v)| show(v)).unwrap_or_default();
            match kinds.iter_mut().find(|(x, _)| *x == k) {
                Some(e) => e.1 += 1,
                None => kinds.push((k, 1)),
            }
        }
        kinds.sort();
        let parts: Vec<String> = kinds.iter().map(|(k, n)| format!("{} {}", k, n)).collect();
        format!("store of {} items{}, {}-dim", self.len(),
                if parts.is_empty() { String::new() } else { format!(" ({})", parts.join(", ")) }, self.dim)
    }
}

// ================================================================ building from a folder

/// Pieces of about `words` words that keep whole sentences together.
fn sentence_chunks(text: &str, words: &Value) -> SRes<Vec<String>> {
    let words = match words {
        Value::Int(w) if *w > 0 => *w as usize,
        _ => return serr("words: must be a whole number of words per piece"),
    };
    // re.split(r"(?<=[.!?])\s+", text.strip())
    let t: Vec<char> = crate::runtime::trim(text).chars().collect();
    let mut sents: Vec<String> = vec![];
    let mut cur = String::new();
    let mut i = 0;
    while i < t.len() {
        if crate::runtime::is_space(t[i]) && i > 0 && ['.', '!', '?'].contains(&t[i - 1]) {
            while i < t.len() && crate::runtime::is_space(t[i]) {
                i += 1;
            }
            sents.push(std::mem::take(&mut cur));
            continue;
        }
        cur.push(t[i]);
        i += 1;
    }
    sents.push(cur);
    let (mut out, mut cur, mut n): (Vec<String>, Vec<String>, usize) = (vec![], vec![], 0);
    for sent in sents {
        let w = sent.split(crate::runtime::is_space).filter(|w| !w.is_empty()).count();
        if w == 0 {
            continue;
        }
        if !cur.is_empty() && n + w > words {
            out.push(cur.join(" "));
            cur.clear();
            n = 0;
        }
        cur.push(sent);
        n += w;
    }
    if !cur.is_empty() {
        out.push(cur.join(" "));
    }
    Ok(out)
}

const TEXT_EXT: &[&str] = &["txt", "md", "csv", "nn", "html", "json", "log"];
const IMAGE_EXT: &[&str] = &["png", "jpg", "jpeg", "gif", "bmp", "webp", "ppm", "pgm"];

/// vectors(folder, words, piece, dim)
pub fn from_folder(root: &std::path::Path, folder: &Value, words: &Value, piece: &Value, dim: &Value)
                   -> SRes<Store> {
    let Value::Text(f) = folder else { return serr("a file path must be text, e.g. \"notes.txt\"") };
    let path = root.join(&**f);
    if !path.is_dir() {
        return serr_h(format!("folder not found: {}", f), "paths start from the program's folder");
    }
    let piece = match piece {
        Value::None => Value::qty(1.0, crate::types::TIME, Some(Rc::from("s")), 1.0),
        p => p.clone(),
    };
    let mut s = Store::new(dim)?;
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<std::path::PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let (dirs, files): (Vec<_>, Vec<_>) = entries.into_iter().partition(|p| p.is_dir());
        out.extend(files);
        for d in dirs {
            walk(&d, out);
        }
    }
    let mut files = vec![];
    walk(&path, &mut files);
    for full in files {
        let ext = full.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let parts: Vec<Value> = if TEXT_EXT.contains(&ext.as_str()) {
            let bytes = std::fs::read(&full).unwrap_or_default();
            sentence_chunks(&String::from_utf8_lossy(&bytes), words)?.iter().map(|t| Value::text(t)).collect()
        } else if IMAGE_EXT.contains(&ext.as_str()) || ext == "wav" {
            let v = match media::read_media(&full, &ext) {
                Some(r) => r?,
                None => continue,
            };
            match &v {
                Value::Audio(_) => match media::chunks(&v, &piece)? {
                    Value::List(l) => l.borrow().to_vec(),
                    _ => vec![],
                },
                _ => vec![v],
            }
        } else {
            continue;
        };
        let rel = full.strip_prefix(&path).unwrap_or(&full).to_string_lossy().replace('\\', "/");
        for (n, part) in parts.iter().enumerate() {
            let meta = Value::map(vec![(Value::text("source"), Value::text(&rel)), (Value::text("chunk"),
                                                                                    Value::Int(n as i64))]);
            s.add(part, &meta, &Value::None)?;
        }
    }
    Ok(s)
}

pub fn field(s: &Store, name: &str) -> SRes<Value> {
    match name {
        "dim" => Ok(Value::Int(s.dim as i64)),
        "count" => Ok(Value::Int(s.len() as i64)),
        _ => serr_h(format!("a store has no field '{}'", name), "fields: dim, count"),
    }
}
