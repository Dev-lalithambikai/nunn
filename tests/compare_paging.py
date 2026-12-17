#!/usr/bin/env python3
"""Paging one long live context (llama.kv_paging, decision 108) against numpy.

Small Llama models as tests/compare_llama.py writes them; each prompt is continued
greedily with whole key/value caches and again with pages of 3 rows (all but the newest
page sealed to disk with a key made for the run): the same ids, the scores within 1e-4 of
numpy's (relative), every page deleted when the run ends, nothing refused. Several
prompts at once page each their own caches. Then a page's file is changed while a run
holds it: attention refuses it (llama.page_error()) instead of using it. Last, every
cache setting pages (decision 123): keys and values in 8 or 4 bits, kept around their
midpoints or not, with and without the f32 window: paged runs give the same ids as whole
caches with the same setting, scores within 1e-5.

    python3 tests/compare_paging.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from compare_llama import (CORPUS, SPECIAL, PROMPTS, byte_chars, train_bpe, encode, make_model,  # noqa: E402
                           save_model, forward)

N = 10
PAGE = 3
# (key bits, value bits, f32 window, midpoints)
SETTINGS = [(8, 8, 0, True), (8, 4, 3, True), (4, 4, 0, False), (4, 4, 2, False), (0, 8, 4, True)]


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(11)
    merges = train_bpe(CORPUS, 300)
    vocab = {c: i for i, c in enumerate(byte_chars())}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    for t in SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        folder = tmp / "m"
        folder.mkdir()
        cfg, w = make_model(rng, len(vocab), False, eos)
        w = save_model(folder, cfg, w)
        (folder / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        pages = tmp / "pages"
        pages.mkdir()
        for f in ("llama.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        prompts = PROMPTS[:4]
        lines = ["import llama", f'let m = llama.load("{folder}")', f'let t = llama.tokenizer("{folder}")', "var out = []"]
        for j, p in enumerate(prompts):
            lit = json.dumps(p, ensure_ascii=False)
            lines += [f"let ids{j} = llama.encode(t, {lit})", f"print(ids{j})",
                      'llama.kv_paging(0, "")',
                      f"let a{j} = llama.run_all(m, [ids{j}], [{N}], [{{}}])[0]",
                      f'llama.kv_paging({PAGE}, "{pages}")',
                      f"let b{j} = llama.run_all(m, [ids{j}], [{N}], [{{}}])[0]",
                      f"print(a{j}[0] == b{j}[0], b{j}[0])",
                      "out = []", f"for x in b{j}[1] {{ push(out, text(x)) }}", 'print(join(out, " "))',
                      'print(llama.page_error() == "", len(files("' + str(pages) + '")))']
        # several prompts at once, paged
        many = ", ".join(f"llama.encode(t, {json.dumps(p, ensure_ascii=False)})" for p in prompts)
        lines += [f"let together = llama.run_all(m, [{many}], [{', '.join([str(N)] * len(prompts))}], [{', '.join(['{}'] * len(prompts))}])",
                  'llama.kv_paging(0, "")',
                  f"let apart = llama.run_all(m, [{many}], [{', '.join([str(N)] * len(prompts))}], [{', '.join(['{}'] * len(prompts))}])",
                  "var same = true",
                  "var i = 0",
                  f"while i < {len(prompts)} {{",
                  "    if together[i][0] != apart[i][0] { same = false }",
                  "    i = i + 1",
                  "}",
                  "print(same, llama.page_stats()[\"sealed\"] > 0, llama.page_stats()[\"read\"] > 0)"]
        # the key replaced before every page is sealed (kv_page_rotate(0)): the same ids
        lines += ["llama.kv_page_rotate(0.0)", f'llama.kv_paging({PAGE}, "{pages}")',
                  f"let rot = llama.run_all(m, [ids0], [{N}], [{{}}])[0]",
                  'print(rot[0] == a0[0], llama.page_stats()["rekeyed"] > 1, llama.page_error() == "", '
                  f'len(files("{pages}")))']
        # a page changed while the run holds it is refused
        lines += [f'llama.kv_paging(2, "{pages}")',
                  "let rows = llama.start([[1, 2, 3, 4, 5]], [0])",
                  "var k = 0",
                  "while k < 5 {",
                  "    llama.page_put(0, 0, k, zeros(8, \"f32\") + k, zeros(8, \"f32\") + 1)",
                  "    k = k + 1",
                  "}",
                  "let q = zeros(8, \"f32\") + 0.1",
                  'print(llama.page_attend(0, 0, q, 1.0), llama.page_error() == "")',
                  f'let sealed = files("{pages}")',
                  f'write("{pages}/" + sealed[0], {{"k": zeros(2, 8, "f32"), "v": zeros(2, 8, "f32")}})',
                  "let r2 = llama.page_attend(0, 0, q, 1.0)",
                  'print(llama.page_error() != "")',
                  "llama.end_run([[1, 2, 3, 4, 5]])",
                  # a page changed before the key is replaced stays refused (never sealed again)
                  "let rows2 = llama.start([[1, 2, 3, 4, 5, 6, 7]], [0])",
                  "k = 0",
                  "while k < 5 {",
                  "    llama.page_put(0, 0, k, zeros(8, \"f32\") + k, zeros(8, \"f32\") + 1)",
                  "    k = k + 1",
                  "}",
                  f'let sealed2 = files("{pages}")',
                  f'write("{pages}/" + sealed2[0], {{"k": zeros(2, 8, "f32"), "v": zeros(2, 8, "f32")}})',
                  "llama.page_put(0, 0, 5, q, q)",
                  "llama.page_put(0, 0, 6, q, q)",
                  "let r3 = llama.page_attend(0, 0, q, 1.0)",
                  'print(llama.page_error() != "")',
                  "llama.end_run([[1, 2, 3, 4, 5, 6, 7]])",
                  f'print(len(files("{pages}")))']
        # every cache setting pages (decision 123): fewer-bit caches, midpoints, the f32 window
        lines += ["llama.kv_page_rotate(900.0)"]
        for k, v, win, mid in SETTINGS:
            lines += [f"llama.kv_bits({k}, {v})", f"llama.kv_window({win})", f"llama.kv_mid({str(mid).lower()})",
                      'llama.kv_paging(0, "")', f"let wa{k}{v}{win} = llama.run_all(m, [ids1], [{N}], [{{}}])[0]",
                      f'llama.kv_paging({PAGE}, "{pages}")', f"let wb{k}{v}{win} = llama.run_all(m, [ids1], [{N}], [{{}}])[0]",
                      f'print(wa{k}{v}{win}[0] == wb{k}{v}{win}[0], llama.page_error() == "", len(files("{pages}")))',
                      "out = []", f"for x in wa{k}{v}{win}[1] {{ push(out, text(x)) }}", 'print(join(out, " "))',
                      "out = []", f"for x in wb{k}{v}{win}[1] {{ push(out, text(x)) }}", 'print(join(out, " "))']
        prog = tmp / "paging.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = tmp / "paging"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800) for k, c in runs.items()}
        outs = {k: r.stdout + r.stderr for k, r in outs.items()}
        for k, o in outs.items():
            if o != outs["interpreter"]:
                bad += 1
                print(f"DIFF: {k} prints otherwise than the interpreter:\n{o[-1500:]}")
        got = outs["interpreter"].splitlines()
        if len(got) != 4 * len(prompts) + 6 + 3 * len(SETTINGS):
            print("the Nunn program failed:\n" + outs["interpreter"][-3000:])
            sys.exit(1)
        at, worst = 0, 0.0
        for p in prompts:
            ids = encode(p, vocab, ranks)
            same, cont = got[at + 1].split(" ", 1)
            cont_ids = json.loads(cont)
            # the scores after the last token the paged run read (its continuation but the last)
            seq = ids + cont_ids[:-1]
            want = forward(cfg, w, seq)
            scores = np.array([float(x) for x in got[at + 2].split()])
            err = float(np.abs(scores - want).max() / max(1.0, np.abs(want).max()))
            greedy_ok = int(np.argmax(want)) == cont_ids[-1]
            worst = max(worst, err)
            ok = got[at] == str(ids) and same == "true" and greedy_ok and err < 1e-4 and got[at + 3] == "true 0"
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {p!r}: {len(seq) + 1} tokens in pages of {PAGE}, the same ids as whole "
                  f"caches, scores within {err:.1e} of numpy's, pages deleted after the run" +
                  ("" if ok else f"  {got[at:at + 4]}"))
            at += 4
        ok = got[at] == "true true true"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {len(prompts)} prompts at once: each the same paged as whole ({got[at]})")
        ok = got[at + 1] == "true true true 0"
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} the key replaced before every page: the same ids, pages deleted ({got[at + 1]})")
        at += 1
        tamper = (got[at + 1].endswith("true") and got[at + 2] == "true" and got[at + 3] == "true"
                  and got[at + 4] == "0")
        bad += not tamper
        print(f"{'ok  ' if tamper else 'DIFF'} a page changed during the run is refused, also after the key is "
              f"replaced; every page deleted after it ({got[at + 1:at + 5]})")
        at += 5
        for k, v, win, mid in SETTINGS:
            sa = np.array([float(x) for x in got[at + 1].split()])
            sb = np.array([float(x) for x in got[at + 2].split()])
            err = float(np.abs(sa - sb).max() / max(1.0, np.abs(sa).max()))
            ok = got[at] == "true true 0" and err < 1e-5
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} keys {k or 32} bits, values {v or 32} bits, f32 window {win}, midpoints "
                  f"{'on' if mid else 'off'}: paged = whole caches (ids the same, scores within {err:.1e}), "
                  f"pages deleted ({got[at]})")
            at += 3
    print(f"paging: {len(prompts)} prompts, {len(runs)} ways of running Nunn, scores within {worst:.1e}: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
