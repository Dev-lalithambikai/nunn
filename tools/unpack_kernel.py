#!/usr/bin/env python3
"""tools/unpack_kernel.py <kernel> <out>: writes the kernel as a plain, uncompressed Image,
which qemu-system-aarch64 -kernel always boots. Distributions ship ARM64 kernels gzipped,
or as an "EFI zboot" image (a small PE program carrying the compressed kernel); a kernel
that is neither is copied as it is."""
import gzip, shutil, struct, sys, zlib

def unpack(data):
    if data[:2] == b"\x1f\x8b":                       # gzip
        return gzip.decompress(data)
    if data[:2] == b"MZ" and data[4:8] == b"zimg":     # EFI zboot: offset, size, compression
        offset, size = struct.unpack_from("<II", data, 8)
        kind = data[24:32].rstrip(b"\0").decode("ascii", "replace")
        payload = data[offset:offset + size]
        if kind == "gzip":
            return zlib.decompress(payload, 16 + zlib.MAX_WBITS)
        sys.exit(f"unpack_kernel.py: a zboot kernel compressed with {kind}, not gzip: "
                 "give a gzip or plain kernel")
    return data

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as f:
        data = f.read()
    with open(sys.argv[2], "wb") as f:
        f.write(unpack(data))

if __name__ == "__main__":
    main()
