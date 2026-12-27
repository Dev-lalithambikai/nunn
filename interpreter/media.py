"""
Text, image and audio for Nunn.

PNG and WAV are read and written by Nunn's own code (only zlib from the
standard library), so these formats need no outside package. Other image
formats (JPEG, GIF, WebP, BMP) use Pillow when it is installed.
Images and audio are immutable values: every operation returns a new one.
"""
import io, os, re, struct, time, unicodedata, wave, zlib

import numpy as np

from tensors import Tensor
import weights as W
import seal as SEAL
from units import Quantity, UNITS

ROOT = "."          # the program's folder: relative paths start here

class MediaError(Exception):
    def __init__(self, msg, hint=None):
        self.msg, self.hint = msg, hint
        super().__init__(msg)

# ================================================================= image
MODES = {1: "gray", 2: "gray+alpha", 3: "RGB", 4: "RGBA"}

class Image:
    __slots__ = ("px",)          # uint8 array, shape (height, width, channels)

    def __init__(self, px):
        if px.ndim == 2:
            px = px[:, :, None]
        self.px = np.ascontiguousarray(px, dtype=np.uint8)

    width = property(lambda self: self.px.shape[1])
    height = property(lambda self: self.px.shape[0])
    channels = property(lambda self: self.px.shape[2])
    nbytes = property(lambda self: self.px.nbytes)

    def __eq__(self, o):
        return isinstance(o, Image) and o.px.shape == self.px.shape and bool((o.px == self.px).all())
    __hash__ = None

    def describe(self):
        return f"image {self.width}×{self.height} {MODES.get(self.channels, '?')}"

def _png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

def png_bytes(img):
    h, w, c = img.px.shape
    colour = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    rows = img.px.reshape(h, w * c).astype(np.int16)
    # "Sub" filter: each byte minus the byte one pixel to the left (compresses well)
    sub = rows.copy()
    sub[:, c:] = (rows[:, c:] - rows[:, :-c]) % 256
    raw = np.hstack([np.ones((h, 1), np.int16), sub]).astype(np.uint8).tobytes()
    png = (b"\x89PNG\r\n\x1a\n"
           + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0))
           + _png_chunk(b"IDAT", zlib.compress(raw, 6))
           + _png_chunk(b"IEND", b""))
    return png

def read_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise MediaError("this is not a PNG file")
    pos, idat, ihdr = 8, [], None
    damaged = MediaError("damaged PNG")
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if len(body) < n: raise damaged
        if kind == b"IHDR": ihdr = struct.unpack(">IIBBBBB", body[:13]) if n >= 13 else None
        elif kind == b"IDAT": idat.append(body)
        elif kind == b"IEND": break
        pos += 12 + n
    if ihdr is None: raise damaged
    w, h, depth, colour, _, _, interlace = ihdr
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if depth != 8 or channels is None or interlace:
        raise MediaError("this PNG uses a format Nunn cannot read yet",
                         "8-bit gray, RGB or RGBA without interlacing is supported")
    # (never more than the picture needs: a small file can unpack to a thousand times its size)
    need, packed = h * (1 + w * channels), b"".join(idat)
    if not w or not h or need // 1100 > len(packed): raise damaged
    try:
        raw = zlib.decompressobj().decompress(packed, need)
    except zlib.error:
        raise damaged
    if len(raw) < need: raise damaged
    raw = np.frombuffer(raw, np.uint8).reshape(h, 1 + w * channels)
    out = np.zeros((h, w * channels), np.int32)
    bpp = channels
    for y in range(h):
        ftype, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        prev = out[y - 1] if y else np.zeros(w * channels, np.int32)
        if ftype == 0: cur = line
        elif ftype == 2: cur = (line + prev) % 256
        elif ftype in (1, 3, 4):
            cur = line.copy()
            for i in range(len(cur)):
                left = cur[i - bpp] if i >= bpp else 0
                if ftype == 1: pred = left
                elif ftype == 3: pred = (left + prev[i]) // 2
                else:
                    up, ul = prev[i], (prev[i - bpp] if i >= bpp else 0)
                    p = left + up - ul
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                    pred = left if pa <= pb and pa <= pc else (up if pb <= pc else ul)
                cur[i] = (cur[i] + pred) % 256
        else:
            raise MediaError(f"damaged PNG (unknown row filter {ftype})")
        out[y] = cur
    return Image(out.reshape(h, w, channels).astype(np.uint8))

def read_image(path, ext, data=None):
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    if ext == ".png":
        return read_png(data)
    if ext in (".ppm", ".pgm"):
        m = re.match(rb"P([56])\s+(\d+)\s+(\d+)\s+(\d+)\s", data)
        if not m: raise MediaError(f"cannot read this {ext} file")
        c = 3 if m.group(1) == b"6" else 1
        w, h = int(m.group(2)), int(m.group(3))
        if len(data) < m.end() + w * h * c: raise MediaError(f"cannot read this {ext} file")
        return Image(np.frombuffer(data[m.end():m.end() + w * h * c], np.uint8).reshape(h, w, c))
    try:
        from PIL import Image as PILImage
    except ImportError:
        raise MediaError(f"reading {ext} images needs the Pillow package",
                         "PNG works without it; or install Pillow: pip install pillow")
    with PILImage.open(io.BytesIO(data)) as im:
        return Image(np.array(im.convert("RGBA" if "A" in im.mode else "RGB")))

def image_from(t):
    """image(tensor): values 0..1 (floats) or 0..255 (whole numbers); shape [h, w] or [h, w, c]."""
    if not isinstance(t, Tensor):
        raise MediaError("image() needs a tensor of pixel values")
    a = t.real()
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (1, 2, 3, 4)):
        raise MediaError(f"an image tensor must have shape [h, w] or [h, w, channels], not {list(a.shape)}")
    if a.dtype.kind == "f":
        if a.min() < 0 or a.max() > 1:
            raise MediaError("float pixel values must be between 0 and 1")
        a = np.round(a * 255)
    elif a.min() < 0 or a.max() > 255:
        raise MediaError("whole-number pixel values must be between 0 and 255")
    return Image(a.astype(np.uint8))

def gray(img):
    if img.channels in (1, 2):
        return Image(img.px[:, :, :1])
    rgb = img.px[:, :, :3].astype(np.float32)
    # r·0.299 + g·0.587 + b·0.114 in f32, added in order: the same on every machine
    w = np.array([0.299, 0.587, 0.114], np.float32)
    return Image(np.round(rgb[:, :, 0] * w[0] + rgb[:, :, 1] * w[1] + rgb[:, :, 2] * w[2]))

def resize(img, w, h):
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (w, h)):
        raise MediaError("the width and height must be whole pixels", "e.g. resize(img, 64, 64)")
    ys = np.minimum((np.arange(h) + 0.5) * img.height / h, img.height - 1).astype(int)
    xs = np.minimum((np.arange(w) + 0.5) * img.width / w, img.width - 1).astype(int)
    return Image(img.px[ys][:, xs])

def crop(img, x, y, w, h):
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (x, y, w, h)):
        raise MediaError("the area must be given in whole pixels", "e.g. crop(img, 0, 0, 32, 32)")
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > img.width or y + h > img.height:
        raise MediaError(f"crop area ({x}, {y}, {w}×{h}) is outside the {img.width}×{img.height} image")
    return Image(img.px[y:y + h, x:x + w])

def flip(img):
    return Image(img.px[:, ::-1])

def pixels(img):
    """The pixels as a tensor of values 0..1, shape [h, w, channels]."""
    return Tensor(img.px.astype(np.float32) / 255)

# ================================================================= audio
class Audio:
    __slots__ = ("s", "rate")    # float32 samples in -1..1, shape (frames, channels); rate in Hz

    def __init__(self, s, rate):
        if s.ndim == 1:
            s = s[:, None]
        self.s, self.rate = np.ascontiguousarray(s, dtype=np.float32), int(rate)

    channels = property(lambda self: self.s.shape[1])
    frames = property(lambda self: self.s.shape[0])
    nbytes = property(lambda self: self.s.shape[0] * self.s.shape[1] * 2)   # stored as 16-bit
    seconds = property(lambda self: self.frames / self.rate)

    def __eq__(self, o):
        return isinstance(o, Audio) and o.rate == self.rate and o.s.shape == self.s.shape and \
               bool(np.allclose(o.s, self.s, atol=1 / 32768))
    __hash__ = None

    def describe(self):
        ch = {1: "mono", 2: "stereo"}.get(self.channels, f"{self.channels} channels")
        return f"audio {round(self.seconds, 3):g} s, {self.rate} Hz, {ch}"

def _seconds(q, what):
    if isinstance(q, Quantity) and q.dims == UNITS["s"][1]:
        return q.value
    raise MediaError(f"{what} must be a time, e.g. 2 s or 500 ms")

def _hz(q, what):
    if isinstance(q, Quantity) and q.dims == UNITS["Hz"][1]:
        return q.value
    raise MediaError(f"{what} must be a frequency, e.g. 440 Hz")

def read_wav(data):
    def fail(why): return MediaError(f"cannot read this WAV file ({why})", "16-bit or 8-bit PCM WAV is supported")
    if len(data) < 12 or data[:4] != b"RIFF": raise fail("file does not start with RIFF id")
    if data[8:12] != b"WAVE": raise fail("not a WAVE file")
    pos, chunks = 12, {}
    while pos + 8 <= len(data):
        n = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        chunks[data[pos:pos + 4]] = data[pos + 8:pos + 8 + n]
        pos += 8 + n + n % 2
    fmt, raw = chunks.get(b"fmt "), chunks.get(b"data")
    if fmt is None or len(fmt) < 16 or raw is None: raise fail("fmt chunk and/or data chunk missing")
    kind, ch, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if kind != 1: raise fail(f"unknown format: {kind}")
    if ch == 0: raise fail("bad # of channels")
    if rate == 0: raise fail("0 samples a second")
    width = (bits + 7) // 8
    if width not in (1, 2): raise MediaError(f"{width * 8}-bit WAV files are not supported yet", "use 16-bit PCM")
    raw = raw[:len(raw) // (width * ch) * (width * ch)]   # a file cut short: the whole frames of it
    if width == 2:
        s = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    else:
        s = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    return Audio(s.reshape(-1, ch), rate)

def wav_bytes(a):
    data = (np.clip(a.s, -1, 1) * 32767).round().astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(a.channels); w.setsampwidth(2); w.setframerate(a.rate); w.writeframes(data)
    return out.getvalue()

def tone(freq, duration, rate=16000):
    f, d = _hz(freq, "the pitch"), _seconds(duration, "the duration")
    r = int(_hz(rate, "the sample rate")) if isinstance(rate, Quantity) else int(rate)
    t = np.arange(int(round(d * r))) / r
    return Audio(0.5 * np.sin(2 * np.pi * f * t), r)

def silence(duration, rate=16000):
    r = int(_hz(rate, "the sample rate")) if isinstance(rate, Quantity) else int(rate)
    return Audio(np.zeros(int(round(_seconds(duration, "the duration") * r))), r)

def volume(a, factor):
    if isinstance(factor, bool) or not isinstance(factor, (int, float)):
        raise MediaError("the factor must be a number, e.g. volume(clip, 0.5)")
    return Audio(np.clip(a.s * factor, -1, 1), a.rate)

def trim(a, start, end):
    s0, s1 = _seconds(start, "the start"), _seconds(end, "the end")
    if not 0 <= s0 < s1 <= a.seconds + 1e-9:
        raise MediaError(f"cannot trim {s0:g} s to {s1:g} s from audio that is {a.seconds:g} s long")
    return Audio(a.s[int(round(s0 * a.rate)):int(round(s1 * a.rate))], a.rate)

def join_audio(a, b):
    if a.rate != b.rate or a.channels != b.channels:
        raise MediaError("audio clips must have the same sample rate and channels to be joined")
    return Audio(np.vstack([a.s, b.s]), a.rate)

def mix(a, b):
    if a.rate != b.rate or a.channels != b.channels:
        raise MediaError("audio clips must have the same sample rate and channels to be mixed")
    n = max(a.frames, b.frames)
    out = np.zeros((n, a.channels), np.float32)
    out[:a.frames] += a.s; out[:b.frames] += b.s
    return Audio(np.clip(out, -1, 1), a.rate)

def loudness(a):
    """Root-mean-square level, 0 (silent) to about 0.7 (a full-scale tone)."""
    return float(np.sqrt(np.mean(a.s.astype(np.float64) ** 2))) if a.frames else 0.0

def samples(a):
    return Tensor(a.s[:, 0].copy() if a.channels == 1 else a.s.copy())

# ================================================================= text
def _mark_ranges():
    """Combining marks (Unicode Mn, Mc, Me): the vowel signs of Hindi, Tamil and other
    scripts belong inside a word, so a token is never split at them."""
    out, start = [], None
    for cp in range(0x300, 0x20000):
        m = unicodedata.category(chr(cp))[0] == "M"
        if m and start is None: start = cp
        if not m and start is not None:
            out.append(f"{re.escape(chr(start))}-{re.escape(chr(cp - 1))}"); start = None
    return "".join(out)

TOKEN_RE = re.compile(r"[\w" + _mark_ranges() + r"]+")

def words(t): return re.findall(r"\S+", t)
def tokens(t): return TOKEN_RE.findall(t.lower())   # simple tokens for search and AI

def chunks(v, size):
    """Split text into pieces of `size` words, or audio into pieces of `size` time."""
    if isinstance(v, str):
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise MediaError("chunks(text, n) needs a whole number of words per piece")
        w = words(v)
        return [" ".join(w[i:i + size]) for i in range(0, len(w), size)]
    if isinstance(v, Audio):
        step = int(round(_seconds(size, "the piece length") * v.rate))
        if step <= 0: raise MediaError("the piece length must be more than zero")
        return [Audio(v.s[i:i + step], v.rate) for i in range(0, v.frames, step)]
    raise MediaError("chunks() splits text (by words) or audio (by time)")

# ================================================================= files
def _path(p):
    if not isinstance(p, str):
        raise MediaError("a file path must be text, e.g. \"notes.txt\"")
    return os.path.join(ROOT, p)

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".nn", ".html", ".xml", ".log", ""}

KEY_BAD = ("a key is a list of 32 bytes (whole numbers 0 to 255)",
           "make one with random_bytes(32) and keep it secret")

def _key(k):
    if (not isinstance(k, list) or len(k) != 32
            or not all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in k)):
        raise MediaError(*KEY_BAD)
    return bytes(k)

NOT_SEALABLE = {".gguf", ".onnx", ".pth", ".pt", ".ppm", ".pgm", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
SEALABLE = ("a key seals text, PNG images, WAV audio and .safetensors files",
            "models are signed, not sealed")

def _sealed_bytes(p, path, key):
    """The plain bytes of a sealed file, or a mistake: never part of a file, and never a
    file that was changed, renamed or sealed with another key."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return SEAL.open_sealed(os.path.basename(p), key, data)
    except SEAL.NotSealed:
        raise MediaError("this file is not sealed", "it was written without a key; read it without one")
    except SEAL.UnknownCipher:
        raise MediaError("this file is sealed with a cipher this version does not know")
    except SEAL.Refused:
        raise MediaError("this file cannot be opened with this key",
                         "the key is wrong, or the file was changed or renamed since it was sealed")

def _is_sealed_file(path):
    with open(path, "rb") as f:
        return SEAL.is_sealed(f.read(8))

NOT_CHECKED = ("this file is not the one that was checked (its SHA-512 differs)",
               "it changed after its hash was taken: check its signature again")

def _expect(h):
    """The SHA-512 read(path, sha512: h) expects, from its 128 hexadecimal digits."""
    if not isinstance(h, str) or len(h) != 128 or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise MediaError("sha512 must be the 128 hexadecimal digits of a SHA-512", "file_sha512(path) gives them")
    return h.lower()

def read(p, quantize=None, key=None, sha512=None):
    """read(path); read("model.safetensors", quantize: 8) quantizes every decimal matrix
    per row as it is read (weights.py); read(path, key: k) opens a sealed file (seal.py);
    read(path, sha512: h) reads the file only if its bytes have that SHA-512, and uses
    exactly the bytes it hashed (so a file changed after its signature was checked is
    refused, not loaded)."""
    if sha512 is not None:
        sha512 = _expect(sha512)
    if quantize is not None and (isinstance(quantize, bool) or quantize not in (8, 4, 2)):
        raise MediaError("quantize must be 8, 4 or 2 bits",
                         'read("model.safetensors", quantize: 8) keeps each weight in 1 byte')
    path = _path(p)
    ext = os.path.splitext(p)[1].lower()
    if key is not None:
        if ext in NOT_SEALABLE:
            raise MediaError(*SEALABLE)
        key = _key(key)
    if not os.path.exists(path):
        raise MediaError(f"file not found: {p}", "paths start from the program's folder")
    if quantize is not None and ext not in (".safetensors", ".gguf"):
        raise MediaError("quantize works only on .safetensors and .gguf files", "other files are read as they are")
    if key is not None:
        if sha512 is not None:
            raise MediaError("a sealed file is checked by its key", "sha512: is for files that are not sealed")
        if os.path.isdir(path):
            raise MediaError(f"{p} is a folder")
        data = _sealed_bytes(p, path, key)
        if ext == ".wav":
            return read_wav(data)
        if ext == ".png":
            return read_png(data)
        if ext == ".safetensors":
            try:
                return W.read_bytes(data, p, int(quantize) if quantize is not None else None)
            except W.WeightsError as e:
                raise MediaError(e.msg, e.hint)
        return data.decode("utf-8", "replace")
    if os.path.isfile(path) and _is_sealed_file(path):
        raise MediaError("this file is sealed", f'read it with its key: read("{p}", key: k)')
    if sha512 is not None:
        return _read_checked(p, path, ext, quantize, sha512)
    if ext == ".wav":
        with open(path, "rb") as f:
            return read_wav(f.read())
    if ext in (".png", ".ppm", ".pgm", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
        return read_image(path, ext)
    if ext == ".safetensors":
        try:
            return W.read(path, p, int(quantize) if quantize is not None else None)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if ext == ".gguf":
        try:
            return W.read_gguf(path, p, int(quantize) if quantize is not None else None)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if ext == ".onnx":
        try:
            return W.read_onnx(path, p)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if ext in (".pth", ".pt") and os.path.isfile(path):
        try:
            return W.read_pth(path, p)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if os.path.isdir(path):
        raise MediaError(f"{p} is a folder")
    # bytes that are not UTF-8 become "\ufffd", as receive() and from_utf8 do
    # and line ends stay as they are (lines() takes each kind), so read() gives what write() took
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return f.read()

def _read_checked(p, path, ext, quantize, want):
    """read(path, sha512: h): the bytes are read once, hashed, and only they are used."""
    import hashlib
    q = int(quantize) if quantize is not None else None
    if ext == ".safetensors" or ext == ".gguf":
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.sha512(data).hexdigest() != want:
            raise MediaError(*NOT_CHECKED)
        try:
            return W.read_bytes(data, p, q) if ext == ".safetensors" else W.read_gguf_bytes(data, p, q)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if os.path.isdir(path):
        raise MediaError(f"{p} is a folder")
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.sha512(data).hexdigest() != want:
        raise MediaError(*NOT_CHECKED)
    if ext == ".wav":
        return read_wav(data)
    if ext == ".png":
        return read_png(data)
    if ext == ".onnx":
        try:
            return W.read_onnx_bytes(data, p)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if ext in (".pth", ".pt"):
        try:
            return W.read_pth_bytes(data, p)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    if ext in (".ppm", ".pgm", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
        raise MediaError("sha512 works on .safetensors, .gguf, .onnx, .pth, .png, .wav and text files")
    return data.decode("utf-8", "replace")

def exists(p):
    """exists("notes.txt"): is there a file or folder at this path?"""
    return os.path.exists(_path(p))

def files(p):
    """files("inbox"): the names of the files in a folder, in order (folders left out)."""
    path = _path(p)
    if not os.path.isdir(path):
        raise MediaError(f"folder not found: {p}", "paths start from the program's folder")
    # symbolic links are left out, so a program walking a folder is never led outside it
    return sorted(n for n in os.listdir(path)
                  if os.path.isfile(os.path.join(path, n)) and not os.path.islink(os.path.join(path, n)))

def folders(p):
    """folders("models"): the names of the folders in a folder, in order (files left out)."""
    path = _path(p)
    if not os.path.isdir(path):
        raise MediaError(f"folder not found: {p}", "paths start from the program's folder")
    return sorted(n for n in os.listdir(path)
                  if os.path.isdir(os.path.join(path, n)) and not os.path.islink(os.path.join(path, n)))

def delete(p):
    """delete("inbox/1.txt"): remove a file."""
    path = _path(p)
    if os.path.isdir(path):
        raise MediaError(f"{p} is a folder", "delete() removes files, not folders")
    if not os.path.exists(path):
        raise MediaError(f"file not found: {p}", "paths start from the program's folder")
    os.remove(path)

def _fresh_temp(path):
    """A new, empty file next to path that nobody else made (O_EXCL refuses a name that
    exists, symbolic links included)."""
    folder, name = os.path.split(path)
    k = 0
    while True:
        tmp = os.path.join(folder, f".{name}.{os.getpid()}-{k}-{time.time_ns() % 10**9}.tmp")
        try:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
            return tmp
        except FileExistsError:
            k += 1

def write(p, value, key=None):
    """Written whole to a new file next to it, then renamed over the old one: never through
    a symbolic link planted at the name, and readers never see half a file. With a key the
    file is sealed (seal.py): its plain bytes never reach the disk."""
    path = _path(p)
    if key is not None:
        ext = os.path.splitext(p)[1].lower()
        if ext in NOT_SEALABLE:
            raise MediaError(*SEALABLE)
        key = _key(key)
    folder = os.path.dirname(path)
    if os.path.isdir(path): raise MediaError(f"{p} is a folder")
    if "\0" in path: raise MediaError("a file's name cannot hold char(0)")
    if os.path.lexists(path) and not os.path.isfile(path) and not os.path.islink(path):
        raise MediaError(f"{p} is a device or socket, not a file")     # the new file would take its place
    try:
        if folder: os.makedirs(folder, exist_ok=True)
    except OSError: pass    # the file cannot be made either: that says why
    data = _encode(p, value)
    if key is not None:
        data = SEAL.seal(os.path.basename(p), key, data)
    tmp = _fresh_temp(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp): os.remove(tmp)
        raise

def _encode(p, value):
    """The bytes write() puts in the file."""
    ext = os.path.splitext(p)[1].lower()
    if isinstance(value, Image):
        if ext != ".png":
            raise MediaError("images are written as PNG", 'use a name ending in .png')
        return png_bytes(value)
    elif isinstance(value, Audio):
        if ext != ".wav":
            raise MediaError("audio is written as WAV", 'use a name ending in .wav')
        return wav_bytes(value)
    elif ext == ".safetensors":
        try:
            return W.to_bytes(value)
        except W.WeightsError as e:
            raise MediaError(e.msg, e.hint)
    elif isinstance(value, str):
        return value.encode("utf-8", errors="surrogatepass")
    else:
        raise MediaError("write() saves text, images or audio",
                         "turn other values into text first with text(value)")
