#!/usr/bin/env python3
"""aios/ai/prefix.nn: each app's prefix caches (decision 84), on a small random Llama model
made as tests/compare_llama.py makes them.

Checked, in the interpreter and native code (which must print the same):
  - a prompt that starts as an earlier one of the same app reuses that start, and its
    answer is exactly the answer worked out whole (f32 caches), also with several
    requests in one batch;
  - another app (another owner) never reuses it;
  - with no memory budget every entry is paged to disk, sealed (the file left at the
    end starts with the sealed-file header and shows no safetensors header), paged back
    in and reused with the same answer;
  - a page that was changed on disk is dropped, never used, and the answer is still right;
  - key rotation deletes the pages sealed with the old key; forget_all() leaves nothing;
  - 8-bit key/value caches reuse too.
The time to answer with and without the reused start is printed (native).

    python3 tests/compare_prefix.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as CL

ROOT = CL.ROOT
NUNNC = CL.NUNNC
N = 8

SYSTEM = ("You are the assistant of AIOS. Answer briefly and only from the notes. " * 6
          + "Notes: The Sun is a star. Water boils at 100 degrees Celsius at sea level. ")
QUESTIONS = ["When does water boil?", "What is the Sun?", "Is the Moon a star?", "How hot is boiling water?"]

PROGRAM = """import llama
import prefix
llama.use("{model}")
let sys = {system}
let qs = {questions}
var whole = []
for q in qs {{ push(whole, llama.complete_line(sys + q, {n})) }}
print("whole:", whole)

// app 1 asks twice: the second reuses the first's start
prefix.setup("", 100000)
let t0 = clock()
let a = prefix.complete([sys + qs[0]], ["line"], [{n}], ["uid-1"])
let t1 = clock()
let b = prefix.complete([sys + qs[1]], ["line"], [{n}], ["uid-1"])
let t2 = clock()
print("same answers:", a[0] == whole[0], b[0] == whole[1])
print("reused:", prefix.STATS["reused"], "tokens:", prefix.STATS["tokens_saved"] > 50)
print("TIME", value(t1 - t0), value(t2 - t1))

// app 2 asks the same: nothing of app 1's is used
let c = prefix.complete([sys + qs[1]], ["line"], [{n}], ["uid-2"])
print("app 2:", c[0] == whole[1], "reused:", prefix.STATS["reused"])

// a batch of both apps and an unknown one
let d = prefix.complete([sys + qs[2], sys + qs[3], sys + qs[0]], ["line", "line", "line"], [{n}, {n}, {n}], ["uid-1", "uid-2", ""])
print("batch:", d[0] == whole[2], d[1] == whole[3], d[2] == whole[0], "reused:", prefix.STATS["reused"])

// no memory budget: every entry is paged out, sealed with the app's key
prefix.forget_all()
prefix.setup("{pages}", 0)
let e = prefix.complete([sys + qs[0]], ["line"], [{n}], ["uid-1"])
print("paged out:", prefix.STATS["paged_out"], len(files("{pages}/uid-1")))
let f = prefix.complete([sys + qs[1]], ["line"], [{n}], ["uid-1"])
print("paged in:", prefix.STATS["paged_in"], f[0] == whole[1], "reused:", prefix.STATS["reused"])

// a page changed on disk is dropped, not used
let page = "{pages}/uid-1/" + files("{pages}/uid-1")[0]
write(page, {{"k0": zeros(2, 2, "f32")}})
let g = prefix.complete([sys + qs[2]], ["line"], [{n}], ["uid-1"])
print("changed page:", g[0] == whole[2], "refused:", prefix.STATS["refused"], "reused:", prefix.STATS["reused"])

// rotation: the old key's pages are deleted before anything is looked up
prefix.set_rotation(0 s)
let h = prefix.complete([sys + qs[3]], ["line"], [{n}], ["uid-1"])
print("rotated:", h[0] == whole[3], prefix.STATS["rotations"] > 0, "reused:", prefix.STATS["reused"])
prefix.set_rotation(900 s)
prefix.forget_all()
print("forgotten:", len(files("{pages}/uid-1")), len(prefix.OWNERS))

// 8-bit caches reuse too
llama.kv_bits(8, 8)
prefix.setup("", 100000)
var whole8 = []
for q in qs {{ push(whole8, llama.complete_line(sys + q, {n})) }}
let i8 = prefix.complete([sys + qs[0], sys + qs[1]], ["line", "line"], [{n}, {n}], ["uid-1", "uid-3"])
let j8 = prefix.complete([sys + qs[1]], ["line"], [{n}], ["uid-1"])
print("8-bit:", i8[0] == whole8[0], j8[0] == whole8[1])
// with an f32 window for the newest tokens (llama.kv_window) the start is still
// reused (its rows all from the 8-bit cache, so answers may differ slightly)
llama.kv_window(4)
let before = prefix.STATS["reused"]
let w1 = prefix.complete([sys + qs[2]], ["line"], [{n}], ["uid-1"])
let w2 = prefix.complete([sys + qs[3]], ["line"], [{n}], ["uid-1"])
print("window:", len(w2) == 1, prefix.STATS["reused"] > before)
llama.kv_window(0)

// one page left on disk for the test to look at
prefix.forget_all()
prefix.setup("{pages}", 0)
let k9 = prefix.complete([sys + qs[0]], ["line"], [{n}], ["uid-9"])
print("left:", len(files("{pages}/uid-9")))
"""

def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(84)
    merges = CL.train_bpe(CL.CORPUS, 300)
    bc = CL.byte_chars()
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in CL.SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in CL.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        folder = tmp / "model"
        folder.mkdir()
        cfg, w = CL.make_model(rng, len(vocab), True, eos)
        CL.save_model(folder, cfg, w)
        (folder / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        for name in ("llama.nn", "prefix.nn", "checked.nn"):
            (tmp / name).write_text((ROOT / "aios" / "ai" / name).read_text(encoding="utf-8"), encoding="utf-8")
        outs = {}
        for way in ["interp", "native"] if native else ["interp", "run"]:
            pages = tmp / f"pages-{way}"
            prog = tmp / f"prefix_{way}.nn"
            prog.write_text(PROGRAM.format(model=folder, system=json.dumps(SYSTEM), questions=json.dumps(QUESTIONS),
                                           n=N, pages=pages), encoding="utf-8")
            if way == "interp":
                cmd = [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)]
            elif way == "run":
                cmd = [str(NUNNC), "run", str(prog)]
            else:
                exe = tmp / "prefix_native"
                b = subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], capture_output=True, text=True)
                if b.returncode:
                    print(b.stderr)
                    sys.exit(1)
                cmd = [str(exe)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=tmp)
            out = r.stdout + r.stderr
            times = [l for l in out.splitlines() if l.startswith("TIME")]
            outs[way] = "\n".join(l for l in out.splitlines() if not l.startswith("TIME"))
            print(f"--- {way}")
            print(outs[way])
            if times:
                first, second = map(float, times[0].split()[1:])
                print(f"    time: whole prompt {first:.3f} s, with its start reused {second:.3f} s")
            if r.returncode:
                bad += 1
            want = ["same answers: true true", "reused: 1 tokens: true", "app 2: true reused: 1",
                    "batch: true true true reused: 3", "paged out: 1 1", "paged in: 1 true reused: 4",
                    "changed page: true refused: 1 reused: 4", "rotated: true true reused: 4",
                    "forgotten: 0 0", "8-bit: true true", "window: true true", "left: 1"]
            for line in want:
                if line not in outs[way].splitlines():
                    print(f"MISSING ({way}): {line}")
                    bad += 1
            for p in pages.rglob("*"):
                if p.is_file() and p.parent.name != "uid-9":
                    print(f"left on disk: {p}")
                    bad += 1
            left = list((pages / "uid-9").glob("*"))
            sealed = [p for p in left if p.read_bytes()[:7] == b"NNSEAL\x01" and b"__metadata__" not in p.read_bytes()
                      and b'"dtype"' not in p.read_bytes()]
            if len(left) != 1 or len(sealed) != 1:
                print(f"the page on disk is not sealed: {left}")
                bad += 1
        ways = list(outs)
        if outs[ways[0]] != outs[ways[1]]:
            print(f"{ways[0]} and {ways[1]} differ")
            bad += 1
    print("prefix caches:", "all agree" if not bad else f"{bad} problems")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
