"""One falling body, plain numbers and no lists: python3 scalar.py STEPS"""
import sys
from math import sqrt


def fall(n):
    x = 1.0
    v = 0.0
    for _ in range(n):
        r2 = x * x + 0.1
        v = v - x / (r2 * sqrt(r2)) * 0.001
        x = x + v * 0.001
    return x


print(fall(int(sys.argv[1])))
