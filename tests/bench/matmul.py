"""C = A @ B with numpy: python3 matmul.py IN.safetensors [OUT.safetensors]
Prints the seconds of the second product (the first warms up)."""
import sys
import time

import tensors

m = tensors.read(sys.argv[1])
a, b = m["a"], m["b"]
a @ b
t0 = time.perf_counter()
c = a @ b
t1 = time.perf_counter()
print("seconds", t1 - t0)
if len(sys.argv) > 2:
    tensors.write(sys.argv[2], {"c": c})
