#!/usr/bin/env python3
"""aios/ai/bert.nn (sentence embeddings from BERT-family models) against numpy and a
reference WordPiece tokenizer, on small random models saved the way sentence-transformers
publishes them.

Two models:
  - "uncased": tokenizer.json (BertNormalizer: lower case, accents stripped), mean
    pooling and a Normalize module (modules.json, 1_Pooling/config.json), GELU with erf,
    sentence_bert_config.json cutting texts to 24 tokens, weights without a prefix;
  - "cased": vocab.txt with tokenizer_config.json (do_lower_case false), [CLS] pooling
    and no Normalize, the tanh GELU (gelu_new), weights named "bert.…".

The reference tokenizer here follows Hugging Face's tokenizers (BertNormalizer,
BertPreTokenizer, WordPiece) with Python's unicodedata; the reference model follows
transformers' BertModel. Checked: the token ids of each text exactly, and each vector
within 1e-4 of numpy's. The interpreter, `nunnc run` and (with --native) a native build
must print the same.

    python3 tests/compare_bert.py [--native]
"""
import json, math, pathlib, struct, subprocess, sys, tempfile, unicodedata as ud

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
CORPUS = (ROOT / "aios" / "ai" / "notes.txt").read_text(encoding="utf-8").replace("|", " ")
TEXTS = ["Water boils at 100 degrees Celsius.", "When does water boil?", "Café naïve RÉSUMÉ, Ångström façade",
         "Hello, world! (x²+y) — fine… don't", "我爱北京天安门 and 東京", "  tabs\tand\nlines   sep  nbsp ",
         "zero​width soft­hyphen ctrl\x07char", "[MASK] is a token [SEP] here", "தமிழ் is old; हिन्दी भी",
         "a" * 120 + " long", "qqqq xyzzy unknownish", "The Sun is a star and the Moon is not " * 3, ""]
MEMORY_LINES = ["Water boils at 100 degrees Celsius.", "The Sun is a star.", "Ice melts at 0 degrees.",
                "The Moon goes round the Earth.", "Cafe resume fine"]
MEMORY_QUESTION = "how hot steam"     # shares no word with any line: only meaning finds them
QUESTIONS = ["How hot is boiling water?", "a cafe resume", "Beijing", "tamil", "unknown words", "[MASK]"]
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# ------------------------------------------------------------------ reference tokenizer

def is_control(c):
    return c not in "\t\n\r" and ud.category(c) in ("Cc", "Cf")

def is_whitespace(c):
    return c in " \t\n\r" or ud.category(c) == "Zs"

def is_punct(c):
    n = ord(c)
    return 33 <= n <= 47 or 58 <= n <= 64 or 91 <= n <= 96 or 123 <= n <= 126 or ud.category(c).startswith("P")

def is_cjk(n):
    return any(a <= n <= b for a, b in [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F),
                                        (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F)])

def normalize(text, lower, strip):
    """tokenizers' BertNormalizer: clean, ideographs apart, accents, lower case."""
    out = []
    for c in text:
        if ord(c) == 0 or ord(c) == 0xFFFD or is_control(c):
            continue
        out.append(" " if is_whitespace(c) else f" {c} " if is_cjk(ord(c)) else c)
    t = "".join(out)
    if strip:
        t = "".join(c for c in ud.normalize("NFD", t) if ud.category(c) != "Mn")
    return t.lower() if lower else t

def pre_tokenize(text):
    """BertPreTokenizer: split at spaces, each punctuation mark a word."""
    words = []
    for w in text.split():
        cur = ""
        for c in w:
            if is_punct(c):
                if cur:
                    words.append(cur)
                words.append(c)
                cur = ""
            else:
                cur += c
        if cur:
            words.append(cur)
    return words

def wordpiece(word, vocab):
    if len(word) > 100:
        return [vocab["[UNK]"]]
    ids, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:
            piece = word[start:end] if start == 0 else "##" + word[start:end]
            if piece in vocab:
                ids.append(vocab[piece])
                break
            end -= 1
        else:
            return [vocab["[UNK]"]]
        start = end
    return ids

def encode(text, vocab, lower, max_len):
    ids, rest = [], text
    while rest:
        found = [(rest.find(s), -len(s), s) for s in SPECIAL if rest.find(s) >= 0]
        at, _, which = min(found) if found else (-1, 0, "")
        plain = rest if at < 0 else rest[:at]
        for w in pre_tokenize(normalize(plain, lower, lower)):
            ids += wordpiece(w, vocab)
        if at < 0:
            break
        ids.append(vocab[which])
        rest = rest[at + len(which):]
    return [vocab["[CLS]"]] + ids[:max_len - 2] + [vocab["[SEP]"]]

def make_vocab(lower, rng):
    words = {}
    for w in pre_tokenize(normalize(CORPUS + " " + " ".join(TEXTS[:9]), lower, lower)):
        words[w] = words.get(w, 0) + 1
    vocab = list(SPECIAL)
    chars = sorted({c for w in words for c in w} - set("qQ"))    # q has no piece: [UNK]
    vocab += chars + ["##" + c for c in chars]
    common = sorted(words, key=lambda w: (-words[w], w))[:150]
    vocab += [w for w in common if w not in vocab]
    for w in common[:60]:   # some pieces inside words
        for k in (2, 3):
            if len(w) > k and "##" + w[-k:] not in vocab:
                vocab.append("##" + w[-k:])
            if len(w) > k and w[:k] not in vocab:
                vocab.append(w[:k])
    return {t: i for i, t in enumerate(vocab)}

# ------------------------------------------------------------------ reference model

def save_file(path, w):
    header, body = {}, b""
    for k, v in w.items():
        raw = np.asarray(v, dtype="<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)

def make_model(rng, V, prefix):
    d, H, L, ff, P = 32, 4, 2, 48, 64
    r = lambda *s: (rng.standard_normal(s) * 0.3).astype("float32")
    e = prefix + "embeddings."
    w = {e + "word_embeddings.weight": r(V, d), e + "position_embeddings.weight": r(P, d),
         e + "token_type_embeddings.weight": r(2, d), e + "LayerNorm.weight": 1 + r(d), e + "LayerNorm.bias": r(d)}
    for l in range(L):
        p = f"{prefix}encoder.layer.{l}."
        for name, (o, i) in {"attention.self.query": (d, d), "attention.self.key": (d, d),
                             "attention.self.value": (d, d), "attention.output.dense": (d, d),
                             "intermediate.dense": (ff, d), "output.dense": (d, ff)}.items():
            w[p + name + ".weight"] = r(o, i)
            w[p + name + ".bias"] = r(o)
        for ln in ("attention.output.LayerNorm", "output.LayerNorm"):
            w[p + ln + ".weight"] = 1 + r(d)
            w[p + ln + ".bias"] = r(d)
    w[prefix + "pooler.dense.weight"] = r(d, d)     # there in many checkpoints; not used
    w[prefix + "pooler.dense.bias"] = r(d)
    cfg = {"architectures": ["BertModel"], "hidden_size": d, "num_attention_heads": H, "num_hidden_layers": L,
           "intermediate_size": ff, "max_position_embeddings": P, "vocab_size": V, "layer_norm_eps": 1e-12,
           "type_vocab_size": 2, "model_type": "bert"}
    return cfg, w

def gelu(x, act):
    if act == "gelu":
        return x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def forward(cfg, w, prefix, ids, pool, normalize):
    d, H = cfg["hidden_size"], cfg["num_attention_heads"]
    hd, T, eps = d // H, len(ids), cfg["layer_norm_eps"]
    ln = lambda x, n: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * w[n + ".weight"] + w[n + ".bias"]
    lin = lambda x, n: x @ w[n + ".weight"].T + w[n + ".bias"]
    e = prefix + "embeddings."
    x = w[e + "word_embeddings.weight"][ids] + w[e + "position_embeddings.weight"][:T] + w[e + "token_type_embeddings.weight"][0]
    x = ln(x.astype("float64"), e + "LayerNorm")
    for l in range(cfg["num_hidden_layers"]):
        p = f"{prefix}encoder.layer.{l}."
        q, k, v = (lin(x, p + "attention.self." + n).reshape(T, H, hd).transpose(1, 0, 2) for n in ("query", "key", "value"))
        att = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = (att @ v).transpose(1, 0, 2).reshape(T, d)
        a = ln(x + lin(o, p + "attention.output.dense"), p + "attention.output.LayerNorm")
        f = lin(gelu(lin(a, p + "intermediate.dense"), cfg["hidden_act"]), p + "output.dense")
        x = ln(a + f, p + "output.LayerNorm")
    v = x.mean(0) if pool == "mean" else x[0]
    return v / max(np.linalg.norm(v), 1e-12) if normalize else v

# ------------------------------------------------------------------ the comparison

def lit(s):
    """A Nunn expression for the text s: a literal, with char(n) for control characters
    (a literal has only the escapes \\n \\t \\r)."""
    parts, cur = [], ""
    for c in s:
        if ord(c) < 32 and c not in "\n\t\r":
            parts += [json.dumps(cur, ensure_ascii=False), f"char({ord(c)})"]
            cur = ""
        else:
            cur += c
    return " + ".join(parts + [json.dumps(cur, ensure_ascii=False)])

def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(7)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        models = {}
        for name, lower, prefix, pool, normalize, act in (("uncased", True, "", "mean", True, "gelu"),
                                                           ("cased", False, "bert.", "cls", False, "gelu_new")):
            folder = tmp / name
            folder.mkdir()
            vocab = make_vocab(lower, rng)
            cfg, w = make_model(rng, len(vocab), prefix)
            cfg["hidden_act"] = act
            save_file(folder / "model.safetensors", w)
            (folder / "config.json").write_text(json.dumps(cfg, indent=2))
            max_len = cfg["max_position_embeddings"]
            if name == "uncased":
                max_len = 24
                (folder / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": max_len, "do_lower_case": False}))
                tk = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in SPECIAL],
                      "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                                     "strip_accents": None, "lowercase": True},
                      "pre_tokenizer": {"type": "BertPreTokenizer"},
                      "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                                "max_input_chars_per_word": 100, "vocab": vocab}}
                (folder / "tokenizer.json").write_text(json.dumps(tk, ensure_ascii=False), encoding="utf-8")
                mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]
                pooling = {"word_embedding_dimension": 32, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True}
            else:
                (folder / "vocab.txt").write_text("".join(t + "\n" for t in vocab), encoding="utf-8")
                (folder / "tokenizer_config.json").write_text(json.dumps({"do_lower_case": False}))
                mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]
                pooling = {"word_embedding_dimension": 32, "pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}
            (folder / "modules.json").write_text(json.dumps(mods))
            (folder / "1_Pooling").mkdir()
            (folder / "1_Pooling" / "config.json").write_text(json.dumps(pooling))
            models[name] = (cfg, w, vocab, lower, prefix, pool, normalize, max_len)
        for f in ("bert.nn", "bert_unicode.nn", "rag.nn", "llm.nn", "models.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import bert", "var out = []"]
        for name in models:
            lines += [f'let m_{name} = bert.load("{tmp / name}")', f'let t_{name} = bert.tokenizer("{tmp / name}")']
            for s in TEXTS:
                lines += [f"print(bert.encode(t_{name}, {lit(s)}, m_{name}.max_len))", "out = []",
                          f"for x in bert.embed(m_{name}, t_{name}, {lit(s)}) {{ push(out, text(x)) }}",
                          'print(join(out, " "))']
            # the model in use, as rag.nn uses it
            lines += [f'bert.use("{tmp / name}")', f"print(bert.dim(), bert.vector({json.dumps(TEXTS[0])}) == "
                      f"bert.embed(m_{name}, t_{name}, {json.dumps(TEXTS[0])}))"]
        # rag.nn with the uncased model as its embedder: notes stored with its vectors;
        # the note closest in meaning to each question (checked against numpy's cosine)
        notes = [TEXTS[i] for i in (0, 1, 2, 3, 4, 7, 8)] + ["The Moon goes round the Earth.", "Ice melts at 0 degrees."]
        (tmp / "notes.txt").write_text("".join(n.replace("\n", " ") + "\n" for n in notes), encoding="utf-8")
        lines += ["import rag", f'print(rag.use_embedder("{tmp / "uncased"}") != "")',
                  f'let notes = rag.notes_from("{tmp / "notes.txt"}")']
        for q in QUESTIONS:
            lines.append(f'print(search(notes, {json.dumps(q, ensure_ascii=False)}, top: 1, mode: "meaning", '
                         f'vector: bert.vector({json.dumps(q, ensure_ascii=False)}))[0]["value"])')
        lines.append(f'print(len(rag.find_notes(notes, {json.dumps(QUESTIONS[0])}, 2)))')
        # the memory petal with the embedding model in use (decision 124): lines that share
        # no word with the question, recalled when their cosine reaches memory.NEAR_MODEL
        (tmp / "lotus").mkdir()
        for f in (ROOT / "aios" / "lotus").glob("*.nn"):
            (tmp / "lotus" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "memory.nn").write_text((ROOT / "aios" / "ai" / "memory.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines += ["import memory", "var master = []", "var mi = 0", "while mi < 32 {", "    push(master, mi)",
                  "    mi = mi + 1", "}", f'var mm = memory.open_memory("{tmp / "mem"}", master)',
                  f'mm = memory.put(mm, "uid-1", "n.md", {json.dumps(chr(10).join(MEMORY_LINES))})',
                  f'let rec = memory.recall(mm, "uid-1", {json.dumps(MEMORY_QUESTION)}, 3)',
                  'print(memory.modelled(), len(rec))', 'for r in rec { print(r) }']
        # models.nn: embedding models are told apart from language models
        lines += ["import models", f'print(models.embedder("{tmp}") == "{tmp / "cased"}", len(models.installed("{tmp}")))']
        prog = tmp / "bert_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "bert_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=900) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                first = next(i for i, (x, y) in enumerate(zip(o.splitlines() + [""], outs["interpreter"].splitlines() + [""]))
                             if x != y)
                print(f"DIFFER: {k} prints something else than the interpreter, from line {first + 1}:\n"
                      f"  {k}: {o.splitlines()[first:first + 2]}\n  interpreter: {outs['interpreter'].splitlines()[first:first + 2]}")
                bad += 1
        got = outs["interpreter"].splitlines()
        if len(got) < (2 * len(TEXTS) + 1) * len(models) + len(QUESTIONS) + 4:
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        at = 0
        for name, (cfg, w, vocab, lower, prefix, pool, normalize, max_len) in models.items():
            for s in TEXTS:
                ids = encode(s, vocab, lower, max_len)
                vec = forward(cfg, w, prefix, ids, pool, normalize)
                mine = np.array([float(x) for x in got[at + 1].split()])
                err = float(np.abs(mine - vec).max() / max(1.0, np.abs(vec).max()))
                ok = got[at] == str(ids).replace("'", '"') and err < 1e-4
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {name} {s[:40]!r}: {len(ids)} tokens, vector within {err:.1e}"
                      + ("" if ok else f"\n  nunn:  {got[at]}\n  numpy: {ids}"))
                at += 2
            ok = got[at] == f"{cfg['hidden_size']} true"
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {name} use() and vector(): {got[at]}")
            at += 1
        cfg, w, vocab, lower, prefix, pool, normalize, max_len = models["uncased"]
        ok = got[at] == "true"
        bad += not ok
        at += 1
        lines_in = [n.replace("\n", " ") for n in notes]
        nv = np.array([forward(cfg, w, prefix, encode(n, vocab, lower, max_len), pool, normalize) for n in lines_in])
        for q in QUESTIONS:
            sims = nv @ forward(cfg, w, prefix, encode(q, vocab, lower, max_len), pool, normalize)
            order = np.argsort(-sims)
            close = sims[order[0]] - sims[order[1]] < 1e-2    # a near tie: f16 vectors may decide
            ok = got[at] == lines_in[order[0]] or (close and got[at] == lines_in[order[1]])
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} rag with the embedder: {q!r} finds {got[at][:40]!r}"
                  + ("" if ok else f"; numpy: {lines_in[order[0]][:40]!r}"))
            at += 1
        ok = got[at] == "2"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} rag.find_notes (hybrid search with the model's vectors): {got[at]} notes")
        at += 1
        mv = np.array([forward(cfg, w, prefix, encode(n, vocab, lower, max_len), pool, normalize) for n in MEMORY_LINES])
        sims = mv @ forward(cfg, w, prefix, encode(MEMORY_QUESTION, vocab, lower, max_len), pool, normalize)
        import re
        BAR = float(re.search(r"let NEAR_MODEL = ([0-9.]+)", (ROOT / "aios" / "ai" / "memory.nn").read_text(encoding="utf-8")).group(1))
        order = [i for i in np.argsort(-sims) if sims[i] >= BAR][:3]
        k = int(got[at].split()[1]) if got[at].startswith("true ") else -1
        recalled = [x.split(": ", 1)[1] for x in got[at + 1:at + 1 + max(k, 0)]]
        unsure = [MEMORY_LINES[i] for i in range(len(sims)) if abs(sims[i] - BAR) < 0.01]   # 8-bit/f16 vectors near the bar
        ok = (k >= 0 and [x for x in recalled if x not in unsure] == [MEMORY_LINES[i] for i in order if MEMORY_LINES[i] not in unsure])
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} memory petal with the embedder: {k} lines recalled by meaning "
              f"(cosines {', '.join(f'{x:.2f}' for x in sorted(sims, reverse=True))}; bar {BAR})"
              + ("" if ok else f"\n  nunn: {recalled}\n  numpy: {[MEMORY_LINES[i] for i in order]}"))
        at += 1 + max(k, 0)
        ok = got[at] == "true 0"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} models.embedder() finds an embedding model; installed() leaves them out: {got[at]}")
    print(f"{len(TEXTS)} texts on 2 models, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
