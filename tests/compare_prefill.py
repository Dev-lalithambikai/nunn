#!/usr/bin/env python3
"""Long prompts through the layers in chunks (llama.prefill_chunk, decision 113).

A random Llama-family model (compare_router.py's) continues a 161-token prompt and a short
one together, with the prompt sent through the layers all at once and then 32, 7 and 1
rows at a time: the ids and the last scores must be the same to the last bit, with whole
caches, with 8/4-bit caches and the f32 window, and with the context paged to disk
(llama.kv_paging). Interpreter, `nunnc run` and (with --native) a native build, which
must also print the same lines.

    python3 tests/compare_prefill.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_router as cr

ROOT = cl.ROOT
NUNNC = cl.NUNNC
N = 12
LONG = " ".join(cr.PROMPTS) + " " + " ".join(reversed(cr.PROMPTS))


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(23)
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in cl.SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in cl.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "m").mkdir()
        (tmp / "pages").mkdir()
        cfg, w = cr.make(rng, len(vocab), eos, 48, 3, 64)
        cl.save_model(tmp / "m", cfg, w)
        (tmp / "m" / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        prog = tmp / "prefill_check.nn"
        prog.write_text(f"""import llama
llama.use("{tmp / 'm'}")
let m = llama.M[0]
let long = llama.encode(llama.T[0], {json.dumps(LONG, ensure_ascii=False)})
let short = llama.encode(llama.T[0], "The Sun is")
print("long prompt", len(long), "tokens")
for s in ["whole", "8/4 bits, window 5", "paged"] {{
    llama.kv_bits(0, 0)
    llama.kv_window(0)
    llama.kv_paging(0, "")
    if s == "8/4 bits, window 5" {{
        llama.kv_bits(8, 4)
        llama.kv_window(5)
    }}
    if s == "paged" {{ llama.kv_paging(16, "{tmp / 'pages'}") }}
    llama.prefill_chunk(256)
    let a = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
    for c in [32, 7, 1] {{
        llama.prefill_chunk(c)
        let b = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
        let same = a[0][0] == b[0][0] and a[1][0] == b[1][0] and max(abs(a[0][1] - b[0][1])) == 0 and max(abs(a[1][1] - b[1][1])) == 0
        print(s, "chunks of", c, "same", same)
    }}
}}
""", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "prefill_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {}
        for name, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3000)
            outs[name] = r.stdout
            if r.returncode != 0:
                print(f"{name}: failed\n{r.stdout}{r.stderr[-2000:]}")
                bad += 1
                continue
            for line in r.stdout.splitlines():
                if " chunks of " in line:
                    ok = line.endswith("same true")
                    bad += not ok
                    print(f"{'ok ' if ok else 'BAD'} {name}: {line}")
        if len(set(outs.values())) > 1:
            print("BAD: the ways of running print different lines")
            bad += 1
    print("prefill in chunks:", "the same to the last bit" if bad == 0 else f"{bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
