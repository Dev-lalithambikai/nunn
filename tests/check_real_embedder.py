#!/usr/bin/env python3
"""aios/ai/bert.nn on a real published embedding model, against numpy.

    python3 tests/check_real_embedder.py <model folder> [--run]

The folder is a sentence-transformers model as Hugging Face publishes it (config.json,
model.safetensors, tokenizer.json, modules.json, 1_Pooling/config.json), for example
all-MiniLM-L6-v2. A Nunn program built natively with nunnc (and with --run also
`nunnc run`) prints the token ids and the vector of each text; the reference tokenizer
and the numpy BertModel of tests/compare_bert.py compute the same from the same files.
The ids must be equal and the vectors within 1e-4. Then the notes of aios/ai/notes.txt
are searched by meaning with the model (rag.nn): each question must find the note
numpy's cosine ranks first.

CI downloads all-MiniLM-L6-v2 and runs this (.github/workflows/native.yml, job
real-model); the sandbox the project is developed in cannot download models.
"""
import json, pathlib, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_bert as ref  # noqa: E402
from check_real_model import read_safetensors  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
TEXTS = ["When does water boil?", "Water boils at 100 degrees Celsius at sea level.",
         "The Thirukkural was written by Thiruvalluvar.", "Café au lait, naïve façade — and a résumé!",
         "Nunn's compiler is called nunnc; programs end in .nn", "東京 is the capital of Japan"]
QUESTIONS = ["When does water boil?", "Who wrote the Thirukkural?", "How far away is the Moon?"]


RELATED = [("When do we ship?", "release Nunn 0.2 on Friday"), ("my car broke down", "the vehicle needs repairs"),
           ("I feel sick", "doctor appointment for a fever"), ("buy groceries", "get milk and bread from the shop"),
           ("the laptop is slow", "computer performance problems")]
UNRELATED = [("When do we ship?", "my cat likes fish"), ("my car broke down", "the Thirukkural has 1330 couplets"),
             ("buy groceries", "ML-KEM-1024 key exchange"), ("the laptop is slow", "water boils at 100 degrees"),
             ("I feel sick", "the meeting moved to room 4")]


def main():
    folder = pathlib.Path(sys.argv[1]).resolve()
    run_too = "--run" in sys.argv
    cfg = json.loads((folder / "config.json").read_text())
    spec = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = dict(spec["model"]["vocab"])
    for a in spec.get("added_tokens", []):
        vocab[a["content"]] = a["id"]
    lower = (spec.get("normalizer") or {}).get("lowercase", True)
    max_len = cfg.get("max_position_embeddings", 512)
    if (folder / "sentence_bert_config.json").exists():
        max_len = min(max_len, json.loads((folder / "sentence_bert_config.json").read_text())["max_seq_length"])
    pool, normalize = "mean", True
    if (folder / "modules.json").exists():
        mods = json.loads((folder / "modules.json").read_text())
        normalize = any("Normalize" in m["type"] for m in mods)
        for m in mods:
            if "Pooling" in m["type"] and (folder / m["path"] / "config.json").exists():
                if json.loads((folder / m["path"] / "config.json").read_text()).get("pooling_mode_cls_token"):
                    pool = "cls"
    w = read_safetensors(folder / "model.safetensors")
    prefix = "bert." if "bert.embeddings.word_embeddings.weight" in w else ""
    cfg.setdefault("layer_norm_eps", 1e-12)
    cfg.setdefault("hidden_act", "gelu")
    notes = [l.split("|")[0] for l in (ROOT / "aios" / "ai" / "notes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("bert.nn", "bert_unicode.nn", "rag.nn", "llm.nn", "checked.nn", "notes.txt"):
            (tmp / f).write_bytes((ROOT / "aios" / "ai" / f).read_bytes())
        lines = ["import bert", "import rag", f'bert.use("{folder}")', "var out = []"]
        for s in TEXTS:
            lit = json.dumps(s, ensure_ascii=False)
            lines += [f"print(bert.encode(bert.TOK[0], {lit}, bert.B[0].max_len))", "out = []",
                      f"for x in bert.vector({lit}) {{ push(out, text(x)) }}", 'print(join(out, " "))']
        lines += [f'print(rag.use_embedder("{folder}"))', f'let notes = rag.notes_from("{tmp / "notes.txt"}")']
        for q in QUESTIONS:
            lines.append(f'print(search(notes, {json.dumps(q)}, top: 1, mode: "meaning", vector: bert.vector({json.dumps(q)}))[0]["value"])')
        prog = tmp / "embed_check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        exe = tmp / "embed_check"
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True)
        runs = {"native": [str(exe)]}
        if run_too:
            runs["nunnc run"] = [str(NUNNC), "run", str(prog)]
        for how, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3000)
            got = (r.stdout + r.stderr).splitlines()
            if len(got) != 2 * len(TEXTS) + 1 + len(QUESTIONS):
                print(f"the Nunn program failed ({how}):\n" + (r.stdout + r.stderr)[-3000:])
                sys.exit(1)
            for i, s in enumerate(TEXTS):
                ids = ref.encode(s, vocab, lower, max_len)
                vec = ref.forward(cfg, w, prefix, ids, pool, normalize)
                mine = np.array([float(x) for x in got[2 * i + 1].split()])
                err = float(np.abs(mine - vec).max())
                ok = got[2 * i] == str(ids) and err < 1e-4
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {how} {s!r}: {len(ids)} tokens, vector within {err:.1e}"
                      + ("" if ok else f"\n  nunn:  {got[2 * i]}\n  numpy: {ids}"))
            at = 2 * len(TEXTS)
            print(f"     {how}: {got[at]}")
            nv = np.array([ref.forward(cfg, w, prefix, ref.encode(n, vocab, lower, max_len), pool, normalize) for n in notes])
            for k, q in enumerate(QUESTIONS):
                sims = nv @ ref.forward(cfg, w, prefix, ref.encode(q, vocab, lower, max_len), pool, normalize)
                order = np.argsort(-sims)
                found = got[at + 1 + k]
                ok = found == notes[order[0]] or (sims[order[0]] - sims[order[1]] < 1e-2 and found == notes[order[1]])
                bad += not ok
                print(f"{'ok  ' if ok else 'DIFF'} {how} {q!r} finds {found!r}" + ("" if ok else f"; numpy: {notes[order[0]]!r}"))
    # for the memory petal's meaning bar with this embedder (decision 100 set 0.2 for the
    # built-in one): cosines of memory-style pairs that share no words, related and not
    # (informative: printed for a later decision, no pass or fail)
    vec = lambda t: ref.forward(cfg, w, prefix, ref.encode(t, vocab, lower, max_len), pool, normalize)
    rel = [float(vec(a) @ vec(b)) for a, b in RELATED]
    unrel = [float(vec(a) @ vec(b)) for a, b in UNRELATED]
    print(f"     memory bar: related pairs {min(rel):.2f}-{max(rel):.2f}, unrelated {min(unrel):.2f}-{max(unrel):.2f}"
          f" (a bar between {max(unrel):.2f} and {min(rel):.2f} separates them)")
    # memory.NEAR_MODEL (decisions 124, 141), as aios/ai/memory.nn sets it: does it separate them?
    import re
    bar = float(re.search(r"let NEAR_MODEL = ([0-9.]+)", (ROOT / "aios" / "ai" / "memory.nn").read_text(encoding="utf-8")).group(1))
    split = max(unrel) < bar <= min(rel)
    print(f"{'ok  ' if split else 'NOTE'} memory.NEAR_MODEL = {bar} {'separates' if split else 'does NOT separate'}"
          " related from unrelated pairs" + ("" if split else ": set it between the two ranges above"))
    print(f"{len(TEXTS)} texts, {len(QUESTIONS)} questions: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
