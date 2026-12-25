// Five bodies under gravity, symplectic Euler steps, f64: nbody STEPS
fn main() {
    let steps: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut x = [0.0f64, 5.2, 0.0, -19.2, 0.0];
    let mut y = [0.0f64, 0.0, 9.5, 0.0, -30.1];
    let mut z = [0.0f64, 0.1, -0.2, 0.3, -0.4];
    let mut vx = [0.0f64, 0.0, -2.0, 0.0, 1.1];
    let mut vy = [0.0f64, 2.7, 0.0, -1.4, 0.0];
    let mut vz = [0.0f64, 0.01, 0.02, 0.03, 0.04];
    let m = [39.47f64, 0.0377, 0.0113, 0.00172, 0.00203];
    let dt = 0.01;
    for _ in 0..steps {
        for i in 0..5 {
            for j in i + 1..5 {
                let dx = x[i] - x[j];
                let dy = y[i] - y[j];
                let dz = z[i] - z[j];
                let d2 = dx * dx + dy * dy + dz * dz;
                let mag = dt / (d2 * d2.sqrt());
                vx[i] -= dx * m[j] * mag;
                vy[i] -= dy * m[j] * mag;
                vz[i] -= dz * m[j] * mag;
                vx[j] += dx * m[i] * mag;
                vy[j] += dy * m[i] * mag;
                vz[j] += dz * m[i] * mag;
            }
        }
        for i in 0..5 {
            x[i] += dt * vx[i];
            y[i] += dt * vy[i];
            z[i] += dt * vz[i];
        }
    }
    for i in 0..5 {
        println!("{} {} {}", x[i], y[i], z[i]);
    }
}
