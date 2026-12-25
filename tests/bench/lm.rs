// A small Llama-family model in plain safe Rust, no crates: lm FOLDER IDS N
// The same formulas as lm.py, with a KV cache, f32. BENCH_THREADS threads (default 1).
// Prints what lm.nn prints.
mod tensors;
use std::time::Instant;

/// Sixteen sums side by side, so that the compiler can use SIMD registers.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    let (xs, ys) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = xs.remainder().iter().zip(ys.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in xs.zip(ys) {
        for i in 0..16 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + rest
}

/// Each row of x (k values) through the matrix w: one result row for each.
fn product(w: &[f32], x: &[f32], k: usize, threads: usize) -> Vec<f32> {
    let (rows, n) = (w.len() / k, x.len() / k);
    let mut t = vec![0f32; rows * n]; // a row for each row of w, so threads can share it out
    let part = |w: &[f32], t: &mut [f32]| {
        for (w, t) in w.chunks_exact(k).zip(t.chunks_exact_mut(n)) {
            for (x, t) in x.chunks_exact(k).zip(t) {
                *t = dot(w, x);
            }
        }
    };
    if threads == 1 {
        part(w, &mut t);
    } else {
        let each = rows.div_ceil(threads);
        let part = &part;
        std::thread::scope(|s| {
            for (w, t) in w.chunks(each * k).zip(t.chunks_mut(each * n)) {
                s.spawn(move || part(w, t));
            }
        });
    }
    if n == 1 {
        return t;
    }
    let mut out = vec![0f32; rows * n];
    for (r, t) in t.chunks_exact(n).enumerate() {
        for (i, v) in t.iter().enumerate() {
            out[i * rows + r] = *v;
        }
    }
    out
}

fn rms(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for x in x.chunks_exact(g.len()) {
        let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
        out.extend(x.iter().zip(g).map(|(x, g)| x * s * g));
    }
    out
}

struct Model {
    w: tensors::Tensors,
    layers: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    eps: f32,
    theta: f64,
    eos: usize,
    threads: usize,
}

/// Each layer's and key head's keys and values, hd values a token.
struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    at: usize,
}

impl Model {
    fn load(folder: &str) -> Model {
        let cfg = std::fs::read_to_string(format!("{folder}/config.json")).unwrap();
        let num = |k: &str| tensors::number(&cfg, k);
        let (layers, heads) = (num("num_hidden_layers") as usize, num("num_attention_heads") as usize);
        let mut names = vec!["model.embed_tokens.weight".to_string(), "model.norm.weight".into()];
        for l in 0..layers {
            for n in ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                names.push(format!("model.layers.{l}.{n}.weight"));
            }
        }
        Model {
            w: tensors::read(&format!("{folder}/model.safetensors"), &names),
            layers,
            heads,
            kv: num("num_key_value_heads") as usize,
            hd: num("hidden_size") as usize / heads,
            eps: num("rms_norm_eps") as f32,
            theta: num("rope_theta"),
            eos: num("eos_token_id") as usize,
            threads: tensors::threads(),
        }
    }

    /// The scores after the last of ids, which go behind the tokens already in the cache.
    fn step(&self, c: &mut Cache, ids: &[usize]) -> Vec<f32> {
        let (hd, n, d) = (self.hd, ids.len(), self.hd * self.heads);
        let embed = &self.w["model.embed_tokens.weight"];
        let mut x: Vec<f32> = ids.iter().flat_map(|i| &embed[i * d..(i + 1) * d]).copied().collect();
        let turns: Vec<Vec<(f32, f32)>> = (c.at..c.at + n)
            .map(|t| (0..hd / 2).map(|i| t as f64 / self.theta.powf(2.0 * i as f64 / hd as f64))
                .map(|a| (a.cos() as f32, a.sin() as f32)).collect())
            .collect();
        let turn = |head: &mut [f32], t: usize| {
            let (a, b) = head.split_at_mut(hd / 2);
            for ((a, b), (cos, sin)) in a.iter_mut().zip(b).zip(&turns[t]) {
                (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
            }
        };
        let scale = 1.0 / (hd as f32).sqrt();
        for l in 0..self.layers {
            let w = |name: &str| &self.w[&format!("model.layers.{l}.{name}.weight")];
            let a = rms(&x, w("input_layernorm"), self.eps);
            let mut q = product(w("self_attn.q_proj"), &a, d, self.threads);
            let mut k = product(w("self_attn.k_proj"), &a, d, self.threads);
            let v = product(w("self_attn.v_proj"), &a, d, self.threads);
            let mut o = vec![0f32; n * d];
            for t in 0..n {
                for h in 0..self.kv {
                    let at = (t * self.kv + h) * hd;
                    turn(&mut k[at..at + hd], t);
                    c.k[l * self.kv + h].extend_from_slice(&k[at..at + hd]);
                    c.v[l * self.kv + h].extend_from_slice(&v[at..at + hd]);
                }
                for h in 0..self.heads {
                    let at = (t * self.heads + h) * hd;
                    turn(&mut q[at..at + hd], t);
                    let slot = l * self.kv + h / (self.heads / self.kv);
                    let mut s: Vec<f32> = c.k[slot].chunks_exact(hd).map(|k| dot(k, &q[at..at + hd]) * scale).collect();
                    let top = s.iter().copied().fold(f32::MIN, f32::max);
                    s.iter_mut().for_each(|s| *s = (*s - top).exp());
                    let sum: f32 = s.iter().sum();
                    let o = &mut o[at..at + hd];
                    for (s, v) in s.iter().zip(c.v[slot].chunks_exact(hd)) {
                        o.iter_mut().zip(v).for_each(|(o, v)| *o += s / sum * v);
                    }
                }
            }
            let o = product(w("self_attn.o_proj"), &o, d, self.threads);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
            let b = rms(&x, w("post_attention_layernorm"), self.eps);
            let mut g = product(w("mlp.gate_proj"), &b, d, self.threads);
            let u = product(w("mlp.up_proj"), &b, d, self.threads);
            g.iter_mut().zip(&u).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            let m = product(w("mlp.down_proj"), &g, g.len() / n, self.threads);
            x.iter_mut().zip(&m).for_each(|(x, m)| *x += m);
        }
        c.at += n;
        let f = rms(&x[(n - 1) * d..], &self.w["model.norm.weight"], self.eps);
        product(embed, &f, d, self.threads)
    }

    fn run(&self, ids: &[usize], n: usize) -> Vec<usize> {
        let empty = vec![Vec::new(); self.layers * self.kv];
        let mut c = Cache { k: empty.clone(), v: empty, at: 0 };
        let mut out = vec![];
        let mut s = self.step(&mut c, ids);
        loop {
            // the first of the largest, as numpy's argmax
            let best = (1..s.len()).fold(0, |b, i| if s[i] > s[b] { i } else { b });
            out.push(best);
            if out.len() == n || best == self.eos {
                return out;
            }
            s = self.step(&mut c, &[best]);
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = Model::load(&a[1]);
    let ids: Vec<usize> = std::fs::read_to_string(&a[2]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let t0 = Instant::now();
    m.run(&ids, 1);
    let t1 = Instant::now();
    let out = m.run(&ids, a[3].parse().unwrap());
    let t2 = Instant::now();
    println!("first {}", (t1 - t0).as_secs_f64());
    println!("all {}", (t2 - t1).as_secs_f64());
    println!("ids {out:?}");
}
