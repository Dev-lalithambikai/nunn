"""C = A @ B with numpy: python3 matmul.py IN.safetensors [OUT.safetensors]
Prints the seconds of one product: the mean of ten, after one that warms up."""
import sys
import time

import tensors

m = tensors.read(sys.argv[1])
a, b = m["a"], m["b"]
a @ b
t0 = time.perf_counter()
for _ in range(10):
    c = a @ b
t1 = time.perf_counter()
print("seconds", (t1 - t0) / 10)
if len(sys.argv) > 2:
    tensors.write(sys.argv[2], {"c": c})
