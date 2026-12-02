"""
The Nunn vector store: search text, images and audio by meaning.

How it works
- embed(): turns any value into a fixed-length vector. The built-in embedder is
  deterministic and needs no model files: hashed words and letter-trigrams for
  text, a small layout + colour summary for images, a frequency-band summary
  for audio. It matches shared words and similar-looking/sounding data, not deep
  meaning. A real embedding model plugs in later by passing `vector:` to add()
  and search(), with store(dim: n) to match its size.
- Storage: each vector is kept twice in compact form: 8-bit integers with one
  scale (for fast graph search, 4x smaller than f32) and f16 (for a precise
  re-check of the best candidates).
- Index: HNSW, a layered "small world" graph. A search hops through the graph
  towards the query, so it checks a few hundred vectors instead of all of them.
- Keyword index: BM25 over text tokens, for exact names and numbers.
- Hybrid search fuses both rankings (reciprocal rank fusion), then filters by
  metadata with `where:`.
"""
import heapq, math, os, re, zlib

import numpy as np

from tensors import Tensor
from media import Image, Audio, MediaError, read as read_file, gray, resize, chunks as split_chunks, tokens as word_tokens
from units import Quantity, UNITS

DIM = 256

class VectorError(MediaError):
    pass

# ================================================================ embedding
def _h(s, salt=0):
    return zlib.crc32(s.encode(), salt)

# Common filler words carry little meaning, so search ignores them.
STOP = set("""a an the and or but of to in on at by for with from as is are was were be been
it its this that these those how what when where which who why do does did can will would
should could has have had not no so than then there their they them we you your our i he she
his her my me us into about over under each any all some more most very just also""".split())

def _stem(w):
    """A light English stem, so "boils" finds "boil": a plural or -s ending is dropped
    ("ies" becomes "y"); "ss", "us" and "is" endings and short words stay."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w

def _tokens(t):
    toks = word_tokens(t)
    kept = [w for w in toks if w not in STOP]
    return [_stem(w) for w in (kept or toks)]   # a query of only filler words still searches

def embed_text(t, dim=DIM):
    v = np.zeros(dim, np.float32)
    counts = {}
    for tok in _tokens(t):
        counts[tok] = counts.get(tok, 0) + 1
    for tok, n in counts.items():
        w = 1 + math.log(n)
        h = _h(tok)
        v[h % dim] += w if (h >> 16) & 1 else -w
        padded = f"<{tok}>"
        for i in range(len(padded) - 2):
            g = _h(padded[i:i + 3], 7)
            v[g % dim] += 0.4 * w if (g >> 16) & 1 else -0.4 * w
    return v

def _rows_dot(A, q):
    """Each row of A dotted with q, in f32, added in numpy's fixed pairwise order.
    (BLAS would add in an order that depends on the CPU; this gives the same answer
    on every machine, and compiled code reproduces it exactly.)"""
    return (A * q).sum(axis=1)

def _norm(x):
    return math.sqrt(float(np.sum(x.astype(np.float64) ** 2)))

def _projection(n_in, dim, seed):
    return np.random.default_rng(seed).standard_normal((dim, n_in)).astype(np.float32) / math.sqrt(n_in)

_PROJ = {}
def _project(feats, dim, seed):
    key = (len(feats), dim, seed)
    if key not in _PROJ:
        _PROJ[key] = _projection(len(feats), dim, seed)
    return _rows_dot(_PROJ[key], feats)

def embed_image(img, dim=DIM):
    small = resize(gray(img), 8, 8).px[:, :, 0].astype(np.float32).ravel() / 255
    layout = small - small.mean()
    rgb = img.px[:, :, :3] if img.channels >= 3 else np.repeat(img.px[:, :, :1], 3, axis=2)
    bins = (rgb // 64).reshape(-1, 3).astype(np.int32)
    hist = np.bincount(bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2], minlength=64).astype(np.float32)
    hist = np.sqrt(hist / max(1, hist.sum()))
    return _project(np.concatenate([layout, hist]), dim, 11)

def _bit_reverse(n):
    bits = n.bit_length() - 1
    return np.array([int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)]) if bits else np.zeros(1, int)

def _spectrum(x):
    """|FFT| of x zero-padded to a power of two (bins 0..n/2): a plain radix-2 FFT
    with twiddles from the C library, so every machine (and compiled code) gets
    exactly the same numbers."""
    n = 1 << max(1, (len(x) - 1).bit_length())
    re = np.zeros(n); re[:len(x)] = x
    im = np.zeros(n)
    order = _bit_reverse(n)
    re, im = re[order], im[order]
    size = 2
    while size <= n:
        half = size // 2
        wr = np.array([math.cos(-2 * math.pi * k / size) for k in range(half)])
        wi = np.array([math.sin(-2 * math.pi * k / size) for k in range(half)])
        R, I = re.reshape(-1, size), im.reshape(-1, size)
        ar, ai, br, bi = R[:, :half].copy(), I[:, :half].copy(), R[:, half:].copy(), I[:, half:].copy()
        tr = wr * br - wi * bi
        ti = wr * bi + wi * br
        R[:, :half], I[:, :half] = ar + tr, ai + ti
        R[:, half:], I[:, half:] = ar - tr, ai - ti
        re, im = R.reshape(-1), I.reshape(-1)
        size *= 2
    m = n // 2 + 1
    return np.sqrt(re[:m] * re[:m] + im[:m] * im[:m]), n

def embed_audio(a, dim=DIM):
    mono = a.s.mean(axis=1)
    if len(mono) == 0:
        return np.zeros(dim, np.float32)
    k = len(mono)
    window = np.array([0.5 - 0.5 * math.cos(2 * math.pi * i / (k - 1)) for i in range(k)]) if k > 1 else np.ones(1)
    spec, n = _spectrum(mono * window)
    top = max(80, min(8000, a.rate / 2))
    edges = [40 * (top / 40) ** (i / 64) for i in range(65)]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b0 = max(0, math.ceil(lo * n / a.rate))           # first bin with frequency >= lo
        b1 = min(len(spec), math.ceil(hi * n / a.rate))   # bins below hi
        while b0 > 0 and (b0 - 1) * a.rate / n >= lo: b0 -= 1
        while b0 < len(spec) and b0 * a.rate / n < lo: b0 += 1
        while b1 > 0 and (b1 - 1) * a.rate / n >= hi: b1 -= 1
        while b1 < len(spec) and b1 * a.rate / n < hi: b1 += 1
        bands.append(float(np.sum(spec[b0:b1])) if b1 > b0 else 0.0)
    bands = np.array(bands, np.float32)
    bands = bands / (bands.sum() + np.float32(1e-9)) * np.float32(64)
    bands = np.array([math.log1p(float(x)) for x in bands], np.float32)
    return _project(bands - bands.mean(), dim, 23)

def kind_of(v):
    if isinstance(v, str): return "text"
    if isinstance(v, Image): return "image"
    if isinstance(v, Audio): return "audio"
    if isinstance(v, Tensor): return "vector"
    raise VectorError(f"a store holds text, images, audio or vectors, not this value")

def embed(v, dim=DIM):
    k = kind_of(v)
    if k == "vector":
        x = v.real().astype(np.float32).ravel()
        if len(x) != dim:
            raise VectorError(f"this vector has {len(x)} numbers but the store uses {dim}",
                              f"make the store with store(dim: {len(x)})")
    else:
        x = {"text": embed_text, "image": embed_image, "audio": embed_audio}[k](v, dim)
    n = _norm(x)
    return x / n if n > 0 else x

# ================================================================ HNSW index
class HNSW:
    def __init__(self, sims, vec, M=12, ef_construction=64, seed=0):
        self.sims, self.vec = sims, vec      # sims(q, ids) -> similarities; vec(id) -> vector
        self.M, self.M0, self.ef_c = M, 2 * M, ef_construction
        self.ml = 1 / math.log(M)
        self.rng = np.random.default_rng(seed)
        self.links, self.entry, self.top = [], None, -1

    def copy(self, sims, vec):
        h = HNSW(sims, vec, self.M, self.ef_c)
        h.rng = np.random.default_rng(self.rng.bit_generator.state["state"]["state"] % (2**32))
        h.links = [[list(l) for l in node] for node in self.links]
        h.entry, h.top = self.entry, self.top
        return h

    def search_layer(self, q, eps, ef, lev):
        visited = set(eps)
        s0 = self.sims(q, eps)
        cand = [(-s, e) for s, e in zip(s0, eps)]
        res = [(s, e) for s, e in zip(s0, eps)]
        heapq.heapify(cand); heapq.heapify(res)
        while len(res) > ef: heapq.heappop(res)
        while cand:
            negs, c = heapq.heappop(cand)
            if len(res) >= ef and -negs < res[0][0]:
                break
            nbrs = [n for n in self.links[c][lev] if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            for s, n in zip(self.sims(q, nbrs), nbrs):
                if len(res) < ef or s > res[0][0]:
                    heapq.heappush(cand, (-s, n)); heapq.heappush(res, (s, n))
                    if len(res) > ef: heapq.heappop(res)
        return sorted(res, reverse=True)

    def insert(self, i, q):
        lvl = int(-math.log(1 - self.rng.random()) * self.ml)
        self.links.append([[] for _ in range(lvl + 1)])
        if self.entry is None:
            self.entry, self.top = i, lvl
            return
        ep = [self.entry]
        for lev in range(self.top, lvl, -1):
            ep = [self.search_layer(q, ep, 1, lev)[0][1]]
        for lev in range(min(lvl, self.top), -1, -1):
            found = self.search_layer(q, ep, self.ef_c, lev)
            m = self.M0 if lev == 0 else self.M
            self.links[i][lev] = self.select(q, found, m)
            for n in self.links[i][lev]:
                l = self.links[n][lev]
                l.append(i)
                if len(l) > m:   # too many links: keep a diverse set
                    vn = self.vec(n)
                    s = self.sims(vn, l)
                    self.links[n][lev] = self.select(vn, sorted(zip(s.tolist(), l), reverse=True), m)
            ep = [n for _, n in found]
        if lvl > self.top:
            self.entry, self.top = i, lvl

    def select(self, q, found, m):
        """HNSW neighbour heuristic: take a candidate only if it is closer to the new
        item than to any neighbour already chosen, so links point in different
        directions and groups of data stay connected. Fill up with the rest."""
        chosen, spare = [], []
        for s, c in found:
            if len(chosen) >= m:
                break
            vc = self.vec(c)
            if chosen and float(np.max(self.sims(vc, chosen))) >= s:
                spare.append(c)
            else:
                chosen.append(c)
        return chosen + spare[:m - len(chosen)]

    def search(self, q, k, ef):
        if self.entry is None:
            return []
        ep = [self.entry]
        for lev in range(self.top, 0, -1):
            ep = [self.search_layer(q, ep, 1, lev)[0][1]]
        return self.search_layer(q, ep, max(ef, k), 0)

# ================================================================ BM25 keyword index
class BM25:
    def __init__(self):
        self.post, self.lens = {}, {}

    def copy(self):
        b = BM25()
        b.post = {t: dict(d) for t, d in self.post.items()}
        b.lens = dict(self.lens)
        return b

    def add(self, i, text):
        toks = _tokens(text)
        self.lens[i] = len(toks)
        for t in toks:
            d = self.post.setdefault(t, {})
            d[i] = d.get(i, 0) + 1

    def search(self, text, k1=1.2, b=0.75):
        if not self.lens:
            return {}
        n, avg = len(self.lens), sum(self.lens.values()) / len(self.lens) or 1
        scores = {}
        for t in dict.fromkeys(_tokens(text)):   # each word once, in a fixed order
            d = self.post.get(t)
            if not d: continue
            idf = math.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5))
            for i, tf in d.items():
                scores[i] = scores.get(i, 0) + idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lens[i] / avg))
        return scores

# ================================================================ the store
class Store:
    def __init__(self, dim=DIM):
        if not isinstance(dim, int) or isinstance(dim, bool) or not 1 <= dim <= 8192:
            raise VectorError("a store's dim must be a whole number from 1 to 8192")
        self.dim = dim
        self.q8 = np.zeros((0, dim), np.int8)      # 8-bit vectors for the graph search
        self.scale = np.zeros(0, np.float32)       # one scale per vector
        self.f16 = np.zeros((0, dim), np.float16)  # precise copy for re-checking the best
        self.values, self.meta = [], []
        self.index = HNSW(self._sims, self._vec)
        self.words = BM25()

    def __len__(self): return len(self.values)

    def copy(self):
        s = Store(self.dim)
        s.q8, s.scale, s.f16 = self.q8.copy(), self.scale.copy(), self.f16.copy()
        s.values, s.meta = list(self.values), [dict(m) for m in self.meta]
        s.index = self.index.copy(s._sims, s._vec)
        s.words = self.words.copy()
        return s

    def __eq__(self, o):
        return isinstance(o, Store) and o.dim == self.dim and len(o) == len(self) and \
               bool(np.array_equal(o.f16, self.f16)) and o.meta == self.meta
    __hash__ = None

    @property
    def nbytes(self):
        links = sum(len(l) for node in self.index.links for l in node) * 4
        return self.q8.nbytes + self.scale.nbytes + self.f16.nbytes + links

    def _sims(self, q, ids):
        ids = np.asarray(ids)
        return _rows_dot(self.q8[ids].astype(np.float32), q) * self.scale[ids]

    def _vec(self, i):
        return self.f16[i].astype(np.float32)

    def add(self, value, meta=None, vector=None):
        if meta is not None and not isinstance(meta, dict):
            raise VectorError("the details for an item must be a map, e.g. {\"source\": \"notes.txt\"}")
        x = embed(vector if vector is not None else value, self.dim)
        if vector is not None and not isinstance(vector, Tensor):
            raise VectorError("vector: must be a tensor of numbers")
        top = float(np.abs(x).max()) or 1.0
        i = len(self.values)
        self.q8 = np.vstack([self.q8, np.round(x / top * 127).astype(np.int8)[None]])
        self.scale = np.append(self.scale, np.float32(top / 127))
        self.f16 = np.vstack([self.f16, x.astype(np.float16)[None]])
        m = {"type": kind_of(value)}
        m.update(meta or {})
        self.values.append(value); self.meta.append(m)
        if isinstance(value, str):
            self.words.add(i, value)
        self.index.insert(i, x)
        return i

    def _matches(self, i, where):
        m = self.meta[i]
        return all(k in m and m[k] == v for k, v in where.items())

    def search(self, query, top=5, where=None, mode="hybrid", vector=None):
        if not isinstance(top, int) or isinstance(top, bool) or top < 1:
            raise VectorError("top: must be a whole number of results, 1 or more")
        if mode not in ("hybrid", "meaning", "keyword"):
            raise VectorError(f"unknown search mode '{mode}'", "use hybrid, meaning or keyword")
        if where is not None and not isinstance(where, dict):
            raise VectorError('where: must be a map, e.g. where: {"type": "image"}')
        if not self.values:
            return []
        allowed = None
        if where:
            allowed = [i for i in range(len(self.values)) if self._matches(i, where)]
            if not allowed:
                return []
        wide = max(top * 4, 20)
        meaning, keyword = {}, {}
        if mode != "keyword":
            q = embed(vector if vector is not None else query, self.dim)
            if allowed is not None and len(allowed) <= 2000:
                cands = allowed                         # few enough: check every allowed item
            else:
                cands = [n for _, n in self.index.search(q, wide, ef=max(64, wide * 2))]
                if allowed is not None:
                    keep = set(allowed); cands = [c for c in cands if c in keep]
            if cands:
                exact = _rows_dot(self.f16[np.asarray(cands)].astype(np.float32), q)   # precise re-check
                for c, s in zip(cands, exact):
                    meaning[c] = float(s)
        if mode != "meaning" and isinstance(query, str):
            keyword = self.words.search(query)
            if allowed is not None:
                keep = set(allowed); keyword = {i: s for i, s in keyword.items() if i in keep}
        if mode == "meaning" or (mode == "hybrid" and not keyword):
            ranked = sorted(meaning.items(), key=lambda kv: -kv[1])
        elif mode == "keyword":
            ranked = sorted(keyword.items(), key=lambda kv: -kv[1])
        else:
            fused = {}
            for scores in (meaning, keyword):
                for rank, (i, _) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1])[:wide]):
                    fused[i] = fused.get(i, 0) + 1 / (60 + rank)
            ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        out = []
        for i, s in ranked[:top]:
            hit = {"id": i, "score": round(s, 4)}
            hit.update(self.meta[i])
            hit["value"] = self.values[i]
            out.append(hit)
        return out

    def describe(self):
        kinds = {}
        for m in self.meta:
            kinds[m["type"]] = kinds.get(m["type"], 0) + 1
        parts = ", ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
        return f"store of {len(self)} items" + (f" ({parts})" if parts else "") + f", {self.dim}-dim"

# ================================================================ building from a folder
def sentence_chunks(text, words):
    """Pieces of about `words` words that keep whole sentences together."""
    if not isinstance(words, int) or isinstance(words, bool) or words <= 0:
        raise VectorError("words: must be a whole number of words per piece")
    out, cur, n = [], [], 0
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        w = len(sent.split())
        if not w:
            continue
        if cur and n + w > words:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(sent); n += w
    if cur:
        out.append(" ".join(cur))
    return out

TEXT_EXT = {".txt", ".md", ".csv", ".nn", ".html", ".json", ".log"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ppm", ".pgm"}

def from_folder(root, folder, words=64, piece=None, dim=DIM):
    path = os.path.join(root, folder)
    if not os.path.isdir(path):
        raise VectorError(f"folder not found: {folder}", "paths start from the program's folder")
    if piece is None:
        piece = Quantity(1, UNITS["s"][1], "s", 1)
    s = Store(dim)
    for dirpath, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            ext = os.path.splitext(name)[1].lower()
            if ext in TEXT_EXT:
                with open(full, encoding="utf-8", errors="replace") as f:
                    parts = sentence_chunks(f.read(), words)
            elif ext in IMAGE_EXT or ext == ".wav":
                v = read_file(rel)
                parts = split_chunks(v, piece) if isinstance(v, Audio) else [v]
            else:
                continue
            for n, part in enumerate(parts):
                s.add(part, {"source": os.path.relpath(full, path), "chunk": n})
    return s
