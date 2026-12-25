// Evidence for docs/benchmarks.md, not part of the comparison: the products Nunn's runtime
// does, with the matrix laid out for the processor and every sum still added in the same
// order, so that each result keeps its bits (checked here). Plain safe Rust, one thread.
//
//     rustc --edition 2021 -O tests/bench/ideas.rs -o ideas && ./ideas     (ideas.nn: Nunn)
use std::time::Instant;

const N: usize = 1024;
const M: usize = 8; // columns of B in one panel

/// A · B, B's columns copied M at a time into a panel that is read straight through.
fn packed(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0f32; N * N];
    let mut panel = vec![[0f32; M]; N];
    for j in (0..N).step_by(M) {
        for (p, row) in panel.iter_mut().zip(b.chunks_exact(N)) {
            p.copy_from_slice(&row[j..j + M]);
        }
        for (a, c) in a.chunks_exact(4 * N).zip(c.chunks_exact_mut(4 * N)) {
            let rows: [&[f32]; 4] = std::array::from_fn(|r| &a[r * N..(r + 1) * N]);
            let mut s = [[0f32; M]; 4];
            for (k, p) in panel.iter().enumerate() {
                for r in 0..4 {
                    let w = rows[r][k];
                    for i in 0..M {
                        s[r][i] += w * p[i];
                    }
                }
            }
            for r in 0..4 {
                c[r * N + j..r * N + j + M].copy_from_slice(&s[r]);
            }
        }
    }
    c
}

const R: usize = 16; // rows of W in one panel

/// W · x for 8-bit rows, one scale a row, W kept in panels of R rows (column by column).
fn panels8(w: &[[i8; R]], scales: &[f32], x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(scales.len());
    for (w, sc) in w.chunks_exact(x.len()).zip(scales.chunks_exact(R)) {
        let sc: &[f32; R] = sc.try_into().unwrap();
        let mut s = [0f32; R];
        for (w, x) in w.iter().zip(x) {
            for r in 0..R {
                s[r] += w[r] as f32 * sc[r] * x;
            }
        }
        out.extend_from_slice(&s);
    }
    out
}

/// The same for f32 weights.
fn panels32(w: &[[f32; R]], k: usize, x: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for w in w.chunks_exact(k) {
        let mut s = [0f32; R];
        for (w, x) in w.iter().zip(x) {
            for r in 0..R {
                s[r] += w[r] * x;
            }
        }
        out.extend_from_slice(&s);
    }
    out
}

fn time<T>(name: &str, mut f: impl FnMut() -> T) -> T {
    let mut ts = vec![];
    let mut out = f();
    for _ in 0..7 {
        let t = Instant::now();
        out = std::hint::black_box(f());
        ts.push(t.elapsed().as_secs_f64());
    }
    ts.sort_by(f64::total_cmp);
    println!("{name}: {:.4} s ({:.4}-{:.4})", ts[3], ts[0], ts[6]);
    out
}

fn main() {
    let mut z = 1u32;
    let mut rnd = || {
        z ^= z << 13;
        z ^= z >> 17;
        z ^= z << 5;
        z as f32 / u32::MAX as f32 - 0.5
    };
    let a: Vec<f32> = (0..N * N).map(|_| rnd()).collect();
    let b: Vec<f32> = (0..N * N).map(|_| rnd()).collect();
    let c = time("1024 x 1024 product, B in panels", || packed(&a, &b));
    let mut want = vec![0f32; N * N];
    for i in 0..N {
        for k in 0..N {
            for j in 0..N {
                want[i * N + j] += a[i * N + k] * b[k * N + j];
            }
        }
    }
    assert!(c == want);

    let (rows, k) = (49152, 576); // SmolLM2-135M's output matrix
    let w: Vec<i8> = (0..rows * k).map(|_| (rnd() * 254.0) as i8).collect();
    let scales: Vec<f32> = (0..rows).map(|_| (rnd() + 1.0) / 127.0).collect();
    let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let mut p = vec![[0i8; R]; rows / R * k];
    let mut p32 = vec![[0f32; R]; rows / R * k];
    for i in 0..rows {
        for j in 0..k {
            p[i / R * k + j][i % R] = w[i * k + j];
            p32[i / R * k + j][i % R] = w[i * k + j] as f32 * scales[i];
        }
    }
    let y = time("49152 x 576 by a vector, 8-bit, W in panels", || panels8(&p, &scales, &x));
    let y32 = time("49152 x 576 by a vector, f32, W in panels", || panels32(&p32, k, &x));
    for i in 0..rows {
        let row = &w[i * k..(i + 1) * k];
        let s = row.iter().zip(&x).fold(0f32, |s, (w, x)| s + *w as f32 * scales[i] * x);
        assert!(s == y[i] && s == y32[i]);
    }
    println!("every result has the bits of the plain loop's");
}
