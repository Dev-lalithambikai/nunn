// One falling body, plain numbers and no lists: scalar STEPS
fn main() {
    let n: u64 = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut x = 1.0f64;
    let mut v = 0.0f64;
    for _ in 0..n {
        let r2 = x * x + 0.1;
        v = v - x / (r2 * r2.sqrt()) * 0.001;
        x = x + v * 0.001;
    }
    println!("{x}");
}
