"""Is C = A · B within 1e-5 of the largest value? Against numpy's product in f64:
check_product.py MAT.safetensors C.safetensors"""
import sys

import numpy as np

import tensors

m = tensors.read(sys.argv[1])
want = m["a"].astype("f8") @ m["b"].astype("f8")
off = float(np.abs(tensors.read(sys.argv[2])["c"] - want).max() / np.abs(want).max())
if off > 1e-5:
    sys.exit(f"off by {off:.1e}")
print(f"within {off:.1e} of the product in f64")
