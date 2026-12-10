#!/usr/bin/env python3
"""Paging one long live context to disk (llama.kv_pages, decision 108).

A random Llama-family model (compare_router.py's) continues a long prompt and a short one
together, first with every key and value row in memory, then with only `resident` rows a
cache in memory and the older ones in sealed page files, in every cache setting (f32;
8/8 bits; 8/4 and 4/4 bits with the f32 window; rows around their midpoints) and with the
run's key replaced at every page; the long prompt goes through the layers 32 rows at a
time (llama.prefill_chunk), which must give the same numbers to the last bit as all at
once. The ids must be the same and the last scores the same
within 1e-4 (one softmax taken over pages instead of one matrix only changes the order of
the sums). Also: pages were written and read, none is left after the run, the prompt kept
only `resident` rows in memory, a short prompt in the same batch does not page, and a page
changed during the run (overwritten, or sealed with another key) stops the run instead of
being used. Interpreter, `nunnc run` and (with --native) a native build.

    python3 tests/compare_kvpages.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_router as cr

ROOT = cl.ROOT
NUNNC = cl.NUNNC
N = 24
RESIDENT, BLOCK = 16, 4
SETTINGS = [(0, 0, 0), (8, 8, 0), (8, 4, 5), (4, 4, 3)]   # key bits, value bits, window
LONG = " ".join(cr.PROMPTS) + " " + " ".join(reversed(cr.PROMPTS))
SHORT = "The Sun is"


def runners(prog, tmp, native, name):
    r = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
         "nunnc run": [str(NUNNC), "run", str(prog)]}
    if native:
        exe = tmp / name
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
        r["native"] = [str(exe)]
    return r


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(21)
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
        pages = tmp / "pages"
        settings = "[" + ", ".join(f"[{k}, {v}, {win}]" for k, v, win in SETTINGS) + "]"
        prog = tmp / "pages_check.nn"
        prog.write_text(f"""import llama
llama.use("{tmp / 'm'}")
let m = llama.M[0]
let long = llama.encode(llama.T[0], {json.dumps(LONG, ensure_ascii=False)})
let short = llama.encode(llama.T[0], {json.dumps(SHORT)})
print("long prompt", len(long), "tokens")
// a long prompt through the layers in chunks: the same numbers to the last bit
let whole = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
llama.prefill_chunk(32)
let chunked = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
print("chunked prefill", whole[0][0] == chunked[0][0] and whole[1][0] == chunked[1][0] and max(abs(whole[0][1] - chunked[0][1])) == 0 and max(abs(whole[1][1] - chunked[1][1])) == 0)
for s in {settings} {{
    for rotate in [false, true] {{
        llama.kv_bits(s[0], s[1])
        llama.kv_window(s[2])
        llama.kv_pages("", 0, 0)
        let a = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
        llama.kv_pages("{pages}", {RESIDENT}, {BLOCK})
        if rotate {{ llama.kv_page_rotation(0 s) }} else {{ llama.kv_page_rotation(900 s) }}
        let before = [llama.PAGE_STATS["written"], llama.PAGE_STATS["read"], llama.PAGE_STATS["rotations"]]
        let p = llama.run_all(m, [long, short], [{N}, {N}], [{{}}, {{}}])
        var worst = 0.0
        var i = 0
        while i < 2 {{
            let d = max(abs(a[i][1] - p[i][1])) / max(abs(a[i][1]))
            if d > worst {{ worst = d }}
            i = i + 1
        }}
        let same = a[0][0] == p[0][0] and a[1][0] == p[1][0]
        print("bits", s[0], s[1], "window", s[2], "rotate", rotate, "same ids", same, "worst", worst < 0.0001,
              "pages", llama.PAGE_STATS["written"] - before[0] > 0, llama.PAGE_STATS["read"] - before[1] > 0,
              "rotated", llama.PAGE_STATS["rotations"] - before[2] > 0, "left", len(files("{pages}")))
    }}
}}
// while a run is under way: rows in memory, which prompts page
llama.kv_bits(0, 0)
llama.kv_window(0)
llama.kv_page_rotation(900 s)
llama.kv_pages("{pages}", {RESIDENT}, {BLOCK})
let rows = llama.start([long, short], [{N}, 8])
let X = llama.forward_rows(rows)
print("rows in memory", len(llama.KEYS[0][0]), len(llama.KEYS[1][0]), "paged", llama.PAGED, "files", len(files("{pages}")) > 0)
llama.end_run([long, short])
print("after the run", len(files("{pages}")), "files, key kept", len(llama.PKEY))
""", encoding="utf-8")
        tamper = {}
        for how in ("unsealed", "other key"):
            t = tmp / f"pages_tamper_{how.replace(' ', '_')}.nn"
            spoil = 'write(f, {"k0": zeros(4, 12, "f32")})' if how == "unsealed" else "write(f, {\"k0\": zeros(4, 12, \"f32\")}, key: random_bytes(32))"
            t.write_text(f"""import llama
llama.use("{tmp / 'm'}")
let long = llama.encode(llama.T[0], {json.dumps(LONG, ensure_ascii=False)})
llama.kv_pages("{pages}", {RESIDENT}, {BLOCK})
let rows = llama.start([long], [{N}])
let X = llama.forward_rows(rows)
let f = llama.PFILES[0][0][0]
{spoil}
print("spoiled", f)
let Y = llama.forward_rows([[0, len(long), 5]])
print("USED A SPOILED PAGE")
""", encoding="utf-8")
            tamper[how] = t
        outs = {}
        for name, cmd in runners(prog, tmp, native, "pages_check").items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            outs[name] = r.stdout
            if r.returncode != 0:
                print(f"{name}: failed\n{r.stdout}{r.stderr[-3000:]}")
                bad += 1
                continue
            for line in r.stdout.splitlines():
                ok = True
                if line.startswith("bits"):
                    ok = "same ids true worst true pages true true" in line and line.endswith("left 0") and \
                        ("rotate true" not in line or "rotated true" in line)
                elif line.startswith("rows in memory"):
                    ok =line.split()[3] == str(RESIDENT) and int(line.split()[4]) <= RESIDENT and "[true, false]" in line \
                        and line.endswith("files true")
                elif line.startswith("chunked prefill"):
                    ok = line == "chunked prefill true"
                elif line.startswith("after the run"):
                    ok = line == "after the run 0 files, key kept 0"
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {name}: {line}")
        if len(set(outs.values())) > 1:
            print("BAD: the ways of running print different lines")
            bad += 1
        for how, t in tamper.items():
            for name, cmd in runners(t, tmp, native, t.stem).items():
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                ok = r.returncode != 0 and "spoiled" in r.stdout and "USED A SPOILED PAGE" not in r.stdout
                bad += not ok
                why = (r.stderr.strip().splitlines() or [""])[0][:110]
                print(f"{'ok ' if ok else 'BAD'} {name}: a page {'overwritten unsealed' if how == 'unsealed' else 'sealed with another key'} stops the run ({why})")
    print("kv pages:", "all match" if bad == 0 else f"{bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
