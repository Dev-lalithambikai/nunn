#!/usr/bin/env python3
"""Packs a folder into a gzip-compressed initramfs (the "newc" cpio format the Linux
kernel unpacks at boot), with no outside tools: files, folders and symlinks, owned by
root, plus the /dev/console device, in name order, with fixed times, so the same
folder always gives the same image.

    python3 tools/mkinitramfs.py <folder> <out.cpio.gz>
"""
import gzip, os, stat, sys

def entry(name, mode, data=b"", ino=0, nlink=1, rdev=(0, 0)):
    fields = [ino, mode, 0, 0, nlink, 0, len(data), 0, 0, rdev[0], rdev[1], len(name) + 1, 0]
    head = b"070701" + b"".join(b"%08X" % f for f in fields)
    out = head + name.encode() + b"\0"
    out += b"\0" * (-len(out) % 4)
    out += data + b"\0" * (-len(data) % 4)
    return out

def pack(folder):
    # /dev/console must be there before /init starts, or init has no screen to write to
    parts, ino = [entry("dev", 0o040755, b"", 1, 2), entry("dev/console", 0o020600, b"", 2, 1, (5, 1))], 2
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for n in sorted(dirs) + sorted(files):
            path = os.path.join(root, n)
            name = os.path.relpath(path, folder)
            if name in ("dev", "dev/console"):
                continue
            st = os.lstat(path)
            ino += 1
            if stat.S_ISLNK(st.st_mode):
                parts.append(entry(name, 0o120777, os.readlink(path).encode(), ino))
            elif stat.S_ISDIR(st.st_mode):
                parts.append(entry(name, 0o040755, b"", ino, 2))
            else:
                with open(path, "rb") as f:
                    data = f.read()
                perm = 0o755 if st.st_mode & 0o111 else 0o644
                parts.append(entry(name, 0o100000 | perm, data, ino))
    parts.append(entry("TRAILER!!!", 0))
    return b"".join(parts)

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = pack(sys.argv[1])
    with open(sys.argv[2], "wb") as f:
        f.write(gzip.compress(data, mtime=0))
    print(f"{sys.argv[2]}: {len(data)} bytes unpacked")

if __name__ == "__main__":
    main()
