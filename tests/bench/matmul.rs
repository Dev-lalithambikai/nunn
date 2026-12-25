// C = A · B in plain safe Rust, rows of B added up (the i, k, j order): matmul IN [OUT]
// Prints the seconds of one product: the mean of ten, after one that warms up.
mod tensors;

fn product(a: &[f32], b: &[f32], n: usize, threads: usize) -> Vec<f32> {
    let mut c = vec![0f32; n * n];
    let chunk = n.div_ceil(threads) * n;
    std::thread::scope(|s| {
        for (c, a) in c.chunks_mut(chunk).zip(a.chunks(chunk)) {
            s.spawn(move || {
                for (ci, ai) in c.chunks_exact_mut(n).zip(a.chunks_exact(n)) {
                    for (aik, bk) in ai.iter().zip(b.chunks_exact(n)) {
                        for (cij, bkj) in ci.iter_mut().zip(bk) {
                            *cij += aik * bkj;
                        }
                    }
                }
            });
        }
    });
    c
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let m = tensors::read(&args[1], &["a".into(), "b".into()]);
    let (a, b) = (&m["a"], &m["b"]);
    let n = a.len().isqrt();
    let threads = tensors::threads();
    std::hint::black_box(product(a, b, n, threads));
    let t0 = std::time::Instant::now();
    let mut c = vec![];
    for _ in 0..10 {
        c = std::hint::black_box(product(a, b, n, threads));
    }
    println!("seconds {}", t0.elapsed().as_secs_f64() / 10.0);
    if args.len() > 2 {
        tensors::write(&args[2], n, &c);
    }
}
