#!/usr/bin/env python3
"""Attack lab: pictures that apps send to the AI service (aios/ai/picture.nn and the
"picture:" requests of service.nn, decision 221).

1. The decoder is right: random PNGs (every filter, every way zlib packs, grey, colour,
   palette, alpha, pixels in several pieces, notes about place and camera between them) and
   PPMs give exactly their pixels, and what aios-ask makes of a picture is its average.
2. The decoder never stops and never takes much: pictures with bits flipped, cut, joined,
   with sizes that lie, that unpack to gigabytes or are made of thousands of tiny blocks;
   each is refused or read, in bounded time, and the whole run in bounded memory.
3. The service (native, a small random model that sees pictures): two apps with their own
   uids (when run as root) ask about their own pictures at once; each answer is the one its
   picture gets alone; the name of a file is never opened; a picture that does not end
   leaves the others answered; questions in words are answered before pictures that wait,
   and one app's pictures do not keep another's waiting; nothing of a picture is left in a
   file or the service's log.

    [sudo] python3 tests/attack/fuzz_picture.py [how many broken pictures, default 1500]
"""
import base64, os, pathlib, resource, shutil, socket, struct, subprocess, sys, tempfile, threading, time, zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import compare_vision as cv

AI, NUNNC = ROOT / "aios" / "ai", ROOT / "compiler" / "target" / "release" / "nunnc"
findings, done = [], 0
rng = np.random.default_rng(221)
MAGIC = b"\x89PNG\r\n\x1a\n"

READER = """
import picture
fn show(P) {
    var out = []
    for v in reshape(P, [P.shape[0] * P.shape[1] * P.shape[2]]) { push(out, text(round(v * 255, 3))) }
    print("yes", join(out, " "))
}
for line in lines(read("/dev/stdin")) {
    let p = split(line, " ")
    if len(p) == 2 {
        let t = clock()
        let b = picture.from_base64(p[1])
        let got = picture.decode(b, 1048576)
        let ms = floor(value((clock() - t) to ms))
        if got[0] != "" { print("no", ms, got[0]) } else {
            if p[0] == "show" { show(got[1]) }
            if p[0] == "small" { print("ppm", picture.base64(picture.to_ppm(got[1], 20))) }
            if p[0] == "time" { print("yes", ms, got[1].shape) }
        }
        if len(picture.ROWS) + len(picture.SUM) + len(picture.BEFORE) + len(picture.PALETTE) > 0 { print("LEFT something behind") }
    }
}
"""


def check(what, ok, detail=""):
    global done
    done += 1
    if not ok:
        findings.append(f"{what}{': ' + str(detail)[:300] if detail != '' else ''}")


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def header(w, h, colour=2, depth=8, lace=0):
    return chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, lace))


def png(a, colour=None, palette=b""):
    """a [h, w, numbers a pixel] with a random filter each row, packed in a random way."""
    h, w, c = a.shape
    colour = {1: 0, 2: 4, 3: 2, 4: 6}[c] if colour is None else colour
    before = np.zeros(w * c, int)
    raw = b""
    for row in a.reshape(h, -1).astype(int):
        left = np.concatenate([np.zeros(c, int), row])[:w * c]
        corner = np.concatenate([np.zeros(c, int), before])[:w * c]
        q = left + before - corner
        pa, pb, pc = abs(q - left), abs(q - before), abs(q - corner)
        paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, before, corner))
        f = int(rng.integers(5))
        raw += bytes([f]) + ((row - [0, left, before, (left + before) // 2, paeth][f]) % 256).astype("uint8").tobytes()
        before = row
    z = zlib.compressobj(int(rng.integers(10)), zlib.DEFLATED, 15, int(rng.integers(1, 10)), int(rng.integers(5)))
    z = z.compress(raw) + z.flush()
    k = int(rng.integers(len(z)))
    return (MAGIC + header(w, h, colour) + chunk(b"tEXt", b"Place\0home, 11.0168 N") + palette + chunk(b"eXIf", b"MM\0*a camera")
            + chunk(b"IDAT", z[:k]) + chunk(b"IDAT", z[k:]) + chunk(b"IEND", b""))


def some_pixels(h, w, c, kind):
    noise = rng.integers(0, 256 if kind else 4, (h, w, c))
    return ((np.add.outer(np.arange(h) * 3, np.arange(w) * 2)[:, :, None] * (1 - kind) + noise) % 256).astype("uint8")


def b64(b):
    return base64.b64encode(b).decode()


def run(exe, jobs, limit=600):
    r = subprocess.run([str(exe)], input="\n".join(f"{k} {b64(p)}" for k, p in jobs) + "\n", capture_output=True, text=True, timeout=limit)
    out = r.stdout.splitlines()
    check("the decoder left something behind", "LEFT" not in r.stdout)
    check("the decoder stopped", r.returncode == 0 and len(out) == len(jobs), f"{len(out)} of {len(jobs)}: {r.stderr[-200:]}")
    return out


def right(exe):
    jobs, want = [], []
    for i in range(120):
        h, w = rng.integers(1, 70, 2)
        c = int(rng.integers(1, 5))
        a = some_pixels(h, w, c, i % 2)
        jobs.append(("show", png(a)))
        want.append(a[:, :, :3] if c > 2 else a[:, :, :1])
    colours = rng.integers(0, 256, (200, 3)).astype("uint8")
    a = rng.integers(0, 200, (21, 34, 1)).astype("uint8")
    jobs.append(("show", png(a, 3, chunk(b"PLTE", colours.tobytes()))))
    want.append(colours[a[:, :, 0]])
    for c in (1, 3):
        a = some_pixels(9, 14, c, 1)
        jobs.append(("show", (b"P5" if c == 1 else b"P6") + b"\n14 9\n255\n" + a.tobytes()))
        want.append(a)
    # longer than SIDE: averaged down
    a = some_pixels(3, 1500, 3, 1)
    jobs.append(("show", png(a)))
    want.append(a.reshape(3, 750, 2, 3).mean(2))
    a = some_pixels(1501, 2, 1, 1)
    jobs.append(("show", png(a)))
    want.append(np.concatenate([a[:1500].reshape(750, 2, 2, 1).mean(1), a[1500:]]))
    for (_, p), w, o in zip(jobs, want, run(exe, jobs)):
        v = np.array([float(x) for x in o.split()[1:]]) if o.startswith("yes") else np.zeros(0)
        check(f"a picture of {w.shape} is read wrong", v.size == w.size and abs(v - w.reshape(-1)).max() < 0.02, o[:80])
    a = some_pixels(60, 90, 3, 1)
    o = run(exe, [("small", png(a))])[0]
    small = np.rint(a[:, :].reshape(12, 5, 18, 5, 3).mean((1, 3)))
    got = base64.b64decode(o.split()[1]) if o.startswith("ppm") else b""
    head = b"P6 18 12 255\n"
    check("a picture made smaller is not its average", got.startswith(head)
          and abs(np.frombuffer(got[len(head):], "uint8").reshape(12, 18, 3) - small).max() <= 1, got[:20])


class Bits:
    def __init__(self):
        self.v, self.n = 0, 0

    def put(self, x, k):
        self.v |= x << self.n
        self.n += k

    def bytes(self):
        return self.v.to_bytes((self.n + 7) // 8, "little")


def tiny_blocks(n):
    """n deflate blocks with Huffman codes of their own and nothing in them."""
    one = Bits()
    one.put(0, 1), one.put(2, 2), one.put(0, 5), one.put(0, 5), one.put(14, 4)       # 257 + 1 lengths, 18 code lengths
    for s in (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1):
        one.put(1 if s in (18, 1) else 0, 3)          # "1": the code 0, 18: the code 1
    one.put(1, 1), one.put(127, 7), one.put(1, 1), one.put(256 - 138 - 11, 7)        # 256 zeros
    one.put(0, 1), one.put(0, 1)                      # length 1 for "end" and for one distance
    one.put(0, 1)                                     # "end"
    all_ = Bits()
    piece = bin(one.v)[2:].zfill(one.n)[::-1] * n
    return int(piece[::-1], 2).to_bytes((len(piece) + 7) // 8, "little")


def hostile(exe, n):
    ok = [png(some_pixels(*rng.integers(5, 40, 2), int(rng.integers(1, 5)), i % 2)) for i in range(40)]
    ok += [b"P6 20 10 255\n" + bytes(600), b"P5 20 10 255\n" + bytes(200)]
    jobs = []
    for i in range(n):
        p = bytearray(ok[int(rng.integers(len(ok)))])
        kind = int(rng.integers(5))
        if kind == 0:
            for _ in range(int(rng.integers(1, 6))):
                p[int(rng.integers(len(p)))] ^= 1 << int(rng.integers(8))
        elif kind == 1:
            del p[int(rng.integers(len(p))):]
        elif kind == 2:
            q = ok[int(rng.integers(len(ok)))]
            p = p[:int(rng.integers(len(p)))] + q[int(rng.integers(len(q))):]
        elif kind == 3:
            at = int(rng.integers(8, len(p)))
            p[at:at + 4] = rng.integers(0, 256, 4).astype("uint8").tobytes()
        else:       # the packed pixels only: a right wrapping round broken deflate
            raw = bytearray(zlib.compress(rng.integers(0, 9, 900).astype("uint8").tobytes(), int(rng.integers(1, 10))))
            for _ in range(int(rng.integers(1, 9))):
                raw[int(rng.integers(2, len(raw)))] = int(rng.integers(256))
            p = MAGIC + header(int(rng.integers(1, 30)), int(rng.integers(1, 30)), int(rng.choice([0, 2, 4, 6]))) + chunk(b"IDAT", bytes(raw))
        jobs.append(("time", bytes(p)))
    for o in run(exe, jobs):
        check("a broken picture takes long", o.split()[1].isdigit() and int(o.split()[1]) < 1000, o)
    huge = zlib.compress(bytes(300_000_000), 9)
    z = zlib.compress(bytes(3000))
    special = {
        "no bytes": b"", "one byte": b"\x89", "PNG's first bytes": MAGIC, "P6": b"P6", "P6 and a size": b"P6 99999999 99999999 255\n",
        "P6 with a number that never ends": b"P6 " + b"9" * 5000, "P6 with a minus": b"P6 -4 4 255\n" + bytes(48),
        "a size of zero": MAGIC + header(0, 9) + chunk(b"IDAT", z), "4 thousand million wide": MAGIC + header(2**32 - 1, 2**32 - 1) + chunk(b"IDAT", z),
        "1 x 4 thousand million": MAGIC + header(1, 2**32 - 1) + chunk(b"IDAT", z), "one pixel too many": MAGIC + header(1025, 1024) + chunk(b"IDAT", z),
        "unpacks to 300 MB": MAGIC + header(1024, 1024, 6) + chunk(b"IDAT", huge), "16 rows of 300 MB": MAGIC + header(64, 16, 6) + chunk(b"IDAT", huge),
        "thousands of tiny blocks": MAGIC + header(1024, 1024) + chunk(b"IDAT", b"\x78\x9c" + tiny_blocks(45_000)),
        "empty stored blocks": MAGIC + header(1024, 1024) + chunk(b"IDAT", b"\x78\x9c" + b"\0\0\0\xff\xff" * 150_000),
        "a palette with no colours": MAGIC + header(9, 9, 3) + chunk(b"PLTE", b"") + chunk(b"IDAT", zlib.compress(bytes(90))),
        "a palette too short": MAGIC + header(9, 9, 3) + chunk(b"PLTE", b"abc") + chunk(b"IDAT", zlib.compress(b"\0\1" * 45)),
        "60 thousand empty pieces": MAGIC + header(9, 9) + chunk(b"IDAT", b"") * 60_000,
        "a piece longer than the file": MAGIC + header(9, 9) + struct.pack(">I", 2**31 - 1) + b"IDATxxxxxxxx",
        "a filter that is not": MAGIC + header(3, 3, 0) + chunk(b"IDAT", zlib.compress(b"\x05abc" * 3)),
        "16 bits a colour": MAGIC + header(9, 9, 2, 16) + chunk(b"IDAT", z), "interlaced": MAGIC + header(9, 9, 2, 8, 1) + chunk(b"IDAT", z),
        "pixels missing": MAGIC + header(100, 100) + chunk(b"IDAT", z),
        "a copy from before the start": MAGIC + header(9, 9) + chunk(b"IDAT", b"\x78\x9c\x03\x02\x00\x00"),
    }
    slowest = 0
    for (name, _), o in zip(special.items(), run(exe, [("time", p) for p in special.values()])):
        # (those of 300 MB have all their rows and more: what comes after those is not unpacked)
        check(f"{name}: read as a picture", o.startswith("no ") or "300 MB" in name, o)
        ms = int(o.split()[1])
        slowest = max(slowest, ms)
        check(f"{name}: {ms} ms", ms < 8000)
    a = some_pixels(1024, 1024, 4, 0)
    whole = int(run(exe, [("time", png(a[:, :, :3]))])[0].split()[1])
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
    print(f"info: a whole million pixels takes {whole} ms, the slowest attack {slowest} ms, the most memory {peak} MiB")
    # (a million pixels of noise are 3 MB of file, more than a request may hold)
    check("the decoder takes too much memory", peak < 500, f"{peak} MiB")


def as_user(uid):
    return {"user": uid, "group": uid, "extra_groups": []} if os.geteuid() == 0 else {}


ASK = """
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(120); s.connect(sys.argv[1])
data = sys.stdin.buffer.read()
try: s.sendall(data)
except OSError: pass
out = b""
try:
    while not out.endswith(b"\\n"):
        c = s.recv(65536)
        if not c: break
        out += c
except OSError as e: out += b"ERROR " + str(e).encode()
sys.stdout.buffer.write(out)
"""


def start(sock, data, uid):
    p = subprocess.Popen([sys.executable, "-I", "-c", ASK, str(sock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd="/", **as_user(uid))
    p.stdin.write(data)
    p.stdin.close()
    p.stdin = None
    return p


def answer(p):
    return p.communicate(timeout=180)[0].decode().rstrip("\n")


def service(tmp):
    cv.make_models(tmp, np.random.default_rng(183))
    for name in ("aios-ai", "aios-ask"):
        subprocess.run([str(NUNNC), "build", str(AI / f"{name}.nn"), "-o", str(tmp / name)], check=True)
        os.chmod(tmp / name, 0o755)
    folder = tmp / "run"
    folder.mkdir()
    log = tmp / "log"
    proc = subprocess.Popen([str(tmp / "aios-ai"), str(folder), str(tmp / "m"), str(AI / "notes.txt"), "--vision", str(tmp / "v"),
                             "--memory", str(tmp / "mem"), "--keys", str(tmp / "nokeys")], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    sock = folder / "socket"
    for _ in range(600):
        if sock.exists():
            break
        time.sleep(0.05)
    os.chmod(sock, 0o666)
    try:
        ask = lambda data, uid=4001: answer(start(sock, data, uid))
        req = lambda p, q="What is it?": f"picture: {b64(p)} {q}\n".encode()
        photos = [png(some_pixels(50, 40 + i, 3, 1)) for i in range(6)]
        alone = [ask(req(p)) for p in photos]
        check("pictures are not answered", all(a and not a.startswith("(") for a in alone), alone)
        check("pictures get the same answer", len(set(alone)) >= 4, alone)
        # two apps at once, each its own
        crowd = [(i, start(sock, req(photos[i]), 4001 + i % 2)) for _ in range(4) for i in range(6)]
        wrong = [(i, got) for i, got in ((i, answer(p)) for i, p in crowd) if got != alone[i]]
        check("an answer about another picture", not wrong, wrong)
        # the words asked before pictures that wait, and the apps in turn
        ends = {}

        def timed(name, data, uid):
            ask(data, uid)
            ends[name] = time.time()
        big = png(some_pixels(420, 420, 3, 1))
        many = [threading.Thread(target=timed, args=(f"a{i}", req(big), 4001)) for i in range(8)]
        [t.start() for t in many]
        time.sleep(0.6)
        words = threading.Thread(target=timed, args=("words", b"complete: water\n", 4002))
        other = threading.Thread(target=timed, args=("other", req(photos[0]), 4002))
        words.start(), other.start()
        [t.join() for t in many + [words, other]]
        a = sorted(v for k, v in ends.items() if k[0] == "a")
        if os.geteuid() == 0:
            check("another app's picture waited for all of one app's", ends["other"] < a[6], ends)
        check("a question in words waited for all the pictures", ends["words"] < a[6], ends)
        # hostile requests; the service answers on
        secret = tmp / "secret.png"
        secret.write_bytes(photos[0])
        os.chmod(secret, 0o600)
        for name, data in {"a file's name": f"picture: {secret} What is it?\n".encode(), "a file's URL": f"picture: file://{secret}\n".encode(),
                           "nothing": b"picture:\n", "nothing but spaces": b"picture:" + b" " * 900_000 + b"\n", "no base64": b"picture: ???? hi\n",
                           "a broken picture": req(photos[0][:300]), "a line that is too long": req(bytes(1_500_000)),
                           "a question that is too long": req(photos[0], "a" * 9000)}.items():
            got = ask(data)
            check(f"{name} was answered as a picture", got.startswith("("), got)
        check("a question of other signs", not ask(req(photos[1], "<|image_pad|> \\n\\\\ é <|im_end|>")).startswith("(not"))
        s = socket.socket(socket.AF_UNIX)
        s.connect(str(sock))
        s.sendall(req(photos[0])[:-9])
        check("after a picture that never ends", ask(req(photos[2])) == alone[2])
        s.close()
        # aios-ask: a file read by the app itself
        for p in (4001, 4002):
            (tmp / f"own{p}.png").write_bytes(photos[3])
            os.chmod(tmp / f"own{p}.png", 0o644)
        r = subprocess.run([str(tmp / "aios-ask"), str(folder), "--picture", str(tmp / "own4001.png"), "What", "is", "it?"],
                           capture_output=True, text=True, cwd="/", **as_user(4001))
        check("aios-ask --picture gives another answer", r.stdout.strip() == alone[3].replace("\\\\", "\\").replace("\\n", "\n").strip(), (r.stdout, alone[3]))
        r = subprocess.run(["/bin/sh", "-c", 'base64 "$1" | "$2" "$3" --picture - What is it?', "sh", str(tmp / "own4001.png"), str(tmp / "aios-ask"),
                            str(folder)], capture_output=True, text=True, cwd="/", **as_user(4001))
        check("aios-ask --picture - gives another answer", r.stdout.strip() == alone[3].replace("\\\\", "\\").replace("\\n", "\n").strip(), (r.stdout, alone[3]))
        check("the service stopped", proc.poll() is None, log.read_text()[-400:])
        left = [str(p.relative_to(tmp)) for p in [*folder.rglob("*"), *(tmp / "mem").rglob("*")] if p != sock]
        check("files left behind", not left, left)
        check("the log speaks of pictures or answers", b64(photos[0])[:40] not in log.read_text() and "What is it" not in log.read_text())
        print("info: the service's memory at most", [l for l in open(f"/proc/{proc.pid}/status") if "VmHWM" in l][0].split()[1], "kB")
    finally:
        proc.kill()
        proc.wait()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="aios-picture-"))
    os.chmod(tmp, 0o755)
    try:
        (tmp / "lotus").mkdir()
        shutil.copy(AI / "picture.nn", tmp)
        shutil.copy(ROOT / "aios" / "lotus" / "bytes.nn", tmp / "lotus")
        (tmp / "reader.nn").write_text(READER)
        subprocess.run([str(NUNNC), "build", str(tmp / "reader.nn"), "-o", str(tmp / "reader")], check=True)
        right(tmp / "reader")
        hostile(tmp / "reader", n)
        service(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for f in findings:
        print("FINDING:", f)
    print(f"{done} checks of pictures that apps send, {len(findings)} findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
