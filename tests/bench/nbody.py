"""Five bodies under gravity, symplectic Euler steps, f64: python3 nbody.py STEPS"""
import sys
from math import sqrt


def main(steps):
    x = [0.0, 5.2, 0.0, -19.2, 0.0]
    y = [0.0, 0.0, 9.5, 0.0, -30.1]
    z = [0.0, 0.1, -0.2, 0.3, -0.4]
    vx = [0.0, 0.0, -2.0, 0.0, 1.1]
    vy = [0.0, 2.7, 0.0, -1.4, 0.0]
    vz = [0.0, 0.01, 0.02, 0.03, 0.04]
    m = [39.47, 0.0377, 0.0113, 0.00172, 0.00203]
    dt = 0.01
    for _ in range(steps):
        for i in range(5):
            for j in range(i + 1, 5):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                dz = z[i] - z[j]
                d2 = dx * dx + dy * dy + dz * dz
                mag = dt / (d2 * sqrt(d2))
                vx[i] = vx[i] - dx * m[j] * mag
                vy[i] = vy[i] - dy * m[j] * mag
                vz[i] = vz[i] - dz * m[j] * mag
                vx[j] = vx[j] + dx * m[i] * mag
                vy[j] = vy[j] + dy * m[i] * mag
                vz[j] = vz[j] + dz * m[i] * mag
        for i in range(5):
            x[i] = x[i] + dt * vx[i]
            y[i] = y[i] + dt * vy[i]
            z[i] = z[i] + dt * vz[i]
    for i in range(5):
        print(x[i], y[i], z[i])


main(int(sys.argv[1]))
