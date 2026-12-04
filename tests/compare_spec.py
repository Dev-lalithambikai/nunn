#!/usr/bin/env python3
"""Speculative decoding (llama.speculate, decision 101): the text must be exactly the
text the model writes alone.

Two random Llama-family models as compare_router.py makes them. The larger one writes
each prompt's continuation alone, then with a draft guessing 1, 2, 4 and 7 tokens ahead:
the small model (few guesses kept), the larger model in 8 bits (most kept) and the
larger model itself (all kept). Ids, lines and llama.CONF must be the same to the last
bit, in the interpreter, `nunnc run` and (with --native) a native build, which must also
print the same as each other. How many guesses were kept is reported.

    python3 tests/compare_spec.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_router as cr

ROOT = cl.ROOT
NUNNC = cl.NUNNC
N = 24


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(11)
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
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for name, d, L, ff in (("small", 32, 2, 48), ("large", 64, 3, 96)):
            (tmp / name).mkdir()
            cfg, w = cr.make(rng, len(vocab), eos, d, L, ff)
            cl.save_model(tmp / name, cfg, w)
            (tmp / name / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        prompts = "[" + ", ".join(json.dumps(p, ensure_ascii=False) for p in cr.PROMPTS) + "]"
        prog = tmp / "spec_check.nn"
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        prog.write_text(f"""import llama
let prompts = {prompts}
let small = llama.load("{tmp / 'small'}")
let eight = llama.load_bits("{tmp / 'large'}", 8)
llama.use("{tmp / 'large'}")
let large = llama.M[0]
// alone
var ids = []
var lines = []
var sure = []
for p in prompts {{
    let e = llama.encode(llama.T[0], p)
    push(ids, llama.run(large, e, {N}))
    push(sure, llama.CONF[0])
    push(lines, llama.complete_line(p, {N}))
}}
var bad = 0
for draft in [["small", small], ["8-bit", eight], ["itself", large]] {{
    for k in [1, 2, 4, 7] {{
        llama.speculate(draft[1], k)
        let before = [llama.SPEC["rounds"], llama.SPEC["drafted"], llama.SPEC["kept"]]
        var i = 0
        var same = 0
        for p in prompts {{
            let e = llama.encode(llama.T[0], p)
            let got = llama.run(large, e, {N})
            let s = llama.CONF[0]
                    let line = llama.complete_line(p, {N})
            if got == ids[i] and s == sure[i] and line == lines[i] {{ same = same + 1 }} else {{
                bad = bad + 1
                if k == 1 {{ print("  differs:", draft[0], i, got == ids[i], s, sure[i], line == lines[i], got, ids[i]) }}
            }}
            i = i + 1
        }}
        print(draft[0], "k", k, "same:", same, "of", len(prompts), "rounds", llama.SPEC["rounds"] - before[0], "guesses", llama.SPEC["drafted"] - before[1], "kept", llama.SPEC["kept"] - before[2])
    }}
}}
llama.no_speculation()
print("bad", bad)
print(ids)
""", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "spec_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {}
        for way, cmd in runs.items():
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            outs[way] = (r.stdout + r.stderr, r.returncode, time.time() - t0)
        bad = 0
        first = outs["interpreter"][0]
        for way, (o, rc, secs) in outs.items():
            lines = o.splitlines()
            ok = rc == 0 and "bad 0" in lines and o == first
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {way} ({secs:.1f} s): " + ("every text the same as the model alone" if ok else o[-2000:]))
        for l in first.splitlines():
            if " k " in l:
                print("     " + l)
        print(f"speculative decoding: {len(cr.PROMPTS)} prompts x 3 drafts x 4 lengths, {len(outs)} ways of running Nunn: {bad} differ")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
