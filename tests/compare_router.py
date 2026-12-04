#!/usr/bin/env python3
"""The model router (aios/ai/service.nn and router.nn, decisions 99 and 104) against numpy.

Two random Llama-family models, a small and a larger one (written as compare_llama.py
writes them). For each request numpy works out how sure the small model is of the line
it writes (the mean probability of its greedy tokens, as llama.CONF gives it); Nunn
must give the same, and the router must give the small model's own answer when that
reaches the bar and the larger model's own answer otherwise (every request here is
easy, so each goes to the small model first). With speculative decoding the answers
must not change.

    python3 tests/compare_router.py [--native]
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl

ROOT = cl.ROOT
NUNNC = cl.NUNNC
PROMPTS = ["The Sun is a star.", "Water boils at 100 degrees", "Nunn's compiler, nunnc; it's fast!",
           "x²+y = 3.14 ✓ don't", "The meeting moved to", "தமிழ் is old"]
N = 64   # the service's line length


def sureness(cfg, w, ids, eos, newlines):
    """The small model's greedy line after ids and how sure it was: [new ids, sureness]."""
    ids, out, p = list(ids), [], 0.0
    while len(out) < N:
        s = cl.forward(cfg, w, ids).astype("float64")
        nxt = int(np.argmax(s))
        p += np.exp(s[nxt] - s.max()) / np.exp(s - s.max()).sum()
        out.append(nxt)
        ids.append(nxt)
        if nxt == eos or nxt in newlines:
            break
    return out, float(p / len(out))


def make(rng, V, eos, d, L, ff):
    cfg, w = cl.make_model(rng, V, True, eos)
    if d == 32 and L == 2:
        return cfg, w
    # a larger model: wider and deeper (make_model's shapes, other sizes)
    H, KV = 4, 2
    hd = d // H
    cfg.update({"hidden_size": d, "num_hidden_layers": L, "intermediate_size": ff})
    r = lambda *s: rng.standard_normal(s).astype("float32") * 0.3
    w = {"model.embed_tokens.weight": r(V, d)}
    for l in range(L):
        p = f"model.layers.{l}."
        w[p + "input_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "self_attn.q_proj.weight"] = r(H * hd, d)
        w[p + "self_attn.k_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.v_proj.weight"] = r(KV * hd, d)
        w[p + "self_attn.o_proj.weight"] = r(d, H * hd)
        w[p + "post_attention_layernorm.weight"] = 1 + r(d) * 0.3
        w[p + "mlp.gate_proj.weight"] = r(ff, d)
        w[p + "mlp.up_proj.weight"] = r(ff, d)
        w[p + "mlp.down_proj.weight"] = r(d, ff)
    w["model.norm.weight"] = 1 + r(d) * 0.3
    return cfg, w


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(9)
    bc = cl.byte_chars()
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    ranks = {m: i for i, m in enumerate(merges)}
    for t in cl.SPECIAL:
        vocab[t] = len(vocab)
    newlines = {i for t, i in vocab.items() if bc[10] in t}
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in cl.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        models = {}
        for name, d, L, ff in (("small", 32, 2, 48), ("large", 64, 3, 96)):
            (tmp / name).mkdir()
            cfg, w = make(rng, len(vocab), eos, d, L, ff)
            models[name] = (cfg, cl.save_model(tmp / name, cfg, w))
            (tmp / name / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        cfg, w = models["small"]
        sure = [sureness(cfg, w, cl.encode(p, vocab, ranks), eos, newlines)[1] for p in PROMPTS]
        bar = float(np.median(sure))     # about half the answers go on to the larger model
        reqs = "[" + ", ".join(json.dumps("complete: " + p, ensure_ascii=False) for p in PROMPTS) + "]"
        prog = ROOT / "aios" / "ai" / "_router_check.nn"
        prog.write_text(f"""import service
import llama
let reqs = {reqs}
print(service.use_model_bits("{tmp / 'small'}", 0))
let a = service.answer_all(reqs)
var sa = []
for x in service.LAST_CONF {{ push(sa, x) }}
print(sa)
print(service.use_model_bits("{tmp / 'large'}", 0))
let b = service.answer_all(reqs)
// the router: every request is easy (difficulty below 11), so the small model answers first
service.router_settings(11, {bar!r})
print(service.use_models(["{tmp / 'small'}", "{tmp / 'large'}"], 0))
let c = service.answer_all(reqs)
var same = []
var moved = 0
var i = 0
while i < len(reqs) {{
    if sa[i] >= {bar!r} {{ push(same, c[i] == a[i]) }} else {{
        push(same, c[i] == b[i])
        moved = moved + 1
    }}
    i = i + 1
}}
print(same)
print([len(reqs) - moved, moved])
print(service.answer(reqs[0]) == c[0])
print(llama.M[0].layers)
// the larger model writing with the smaller guessing ahead: the same answers
let spec_line = service.use_speculation(2)
let before = llama.SPEC["rounds"]
print(service.answer_all(reqs) == c and (moved == 0 or llama.SPEC["rounds"] > before))
""", encoding="utf-8")
        try:
            runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                    "nunnc run": [str(NUNNC), "run", str(prog)]}
            if native:
                exe = tmp / "router_check"
                subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
                runs["native"] = [str(exe)]
            outs = {k: subprocess.run(c, capture_output=True, text=True, timeout=1800, cwd=ROOT) for k, c in runs.items()}
        finally:
            prog.unlink()
        bad = 0
        want_routed = [sum(s >= bar for s in sure), sum(s < bar for s in sure)]
        for way, r in outs.items():
            got = (r.stdout + r.stderr).splitlines()
            moved = [l for l in got if " asked again of model " in l]   # the router's log lines
            got = [l for l in got if l not in moved]
            if r.returncode or len(got) < 9:
                print(f"DIFF {way}: the Nunn program failed:\n" + "\n".join(got[-20:]))
                bad += 1
                continue
            nunn_sure = json.loads(got[1])
            err = max(abs(x - y) for x, y in zip(nunn_sure, sure))
            checks = {"sureness = numpy's": err < 1e-4 and len(nunn_sure) == len(sure),
                      "each answer from the right model": got[4] == "[" + ", ".join(["true"] * len(PROMPTS)) + "]",
                      "answers counted per model": json.loads(got[5]) == want_routed,
                      "the router logs each request it moves": len(moved) >= want_routed[1] and
                          all(l.startswith("model router: request ") for l in moved),
                      "one request alone, the same": got[6] == "true",
                      "the small model in use after": got[7] == str(models["small"][0]["num_hidden_layers"]),
                      "the same answers with speculative decoding": got[8:9] == ["true"]}
            ok = all(checks.values())
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {way}: sureness within {err:.1e} of numpy's "
                  f"({', '.join(f'{s:.3f}' for s in sure)}; bar {bar:.3f}); {got[3]}; "
                  f"answers by model {got[5]}" + ("" if ok else f"  {checks}"))
        print(f"model router: {len(PROMPTS)} requests, {len(outs)} ways of running Nunn: {bad} differ")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
