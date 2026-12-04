#!/usr/bin/env python3
"""The language model written in Nunn (aios/ai/llm.nn) against a numpy version of the
same transformer, written here independently from the weights file.

For each prompt, the interpreter, `nunnc run` and (with --native) a native build must
print the same continuation, character for character, and that continuation must be
the numpy model's; the next-character scores must agree with numpy's to 1e-4.

    python3 tests/compare_llm.py [--native]
"""
import json, pathlib, struct, subprocess, sys, tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "aios" / "ai" / "tiny.safetensors"
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["Nunn is", "AIOS ", "Water boils", "The planner", "A task is", "Tamil", "xyz?", "Force is mass"]
N = 48

def load(path):
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    body = data[8 + n:]
    w = {}
    for k, info in header.items():
        if k == "__metadata__":
            continue
        a, b = info["data_offsets"]
        if info["dtype"] == "BF16":
            arr = (np.frombuffer(body[a:b], "<u2").astype("uint32") << 16).view("<f4")
        else:
            arr = np.frombuffer(body[a:b], {"I32": "<i4", "F32": "<f4"}[info["dtype"]])
        w[k] = arr.reshape(info["shape"])
    return w

def numpy_run(w, ids, n):
    """Greedy continuation and the last logits, the whole sequence at once (no cache)."""
    heads = int(w["heads"])
    layers = sum(1 for k in w if k.endswith(".wq"))
    ids = list(ids)
    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
    def logits_of(seq):
        T = len(seq)
        x = w["embed"][seq] + w["position"][:T]
        d = x.shape[1]
        hd = d // heads
        for l in range(layers):
            a = rms(x, w[f"l{l}.norm1"])
            q, k, v = (a @ w[f"l{l}.w{c}"] for c in "qkv")
            o = np.zeros_like(x)
            for h in range(heads):
                s = slice(h * hd, (h + 1) * hd)
                att = q[:, s] @ k[:, s].T / np.sqrt(hd) + np.triu(np.full((T, T), -1e9), 1)
                att = np.exp(att - att.max(-1, keepdims=True))
                att /= att.sum(-1, keepdims=True)
                o[:, s] = att @ v[:, s]
            x = x + o @ w[f"l{l}.wo"]
            x = x + np.maximum(rms(x, w[f"l{l}.norm2"]) @ w[f"l{l}.up"], 0) @ w[f"l{l}.down"]
        return (rms(x, w["norm"]) @ w["out"])[-1]
    out = []
    ctx = w["position"].shape[0]
    last = logits_of(ids)
    for _ in range(n):
        if len(ids) >= ctx:
            break
        nxt = int(np.argmax(last))
        out.append(nxt)
        ids.append(nxt)
        if len(ids) < ctx:
            last = logits_of(ids)
    return out, logits_of(ids[:len(ids) - len(out)])

def nunn_program(tmp):
    lines = ["import llm", f'let m = llm.load("{MODEL}")', "var out = []"]
    for p in PROMPTS:
        lines.append(f'print(replace(llm.generate(m, {json.dumps(p)}, {N}), "\\n", "|"))')
        lines.append("out = []")
        lines.append(f"for x in llm.next_scores(m, {json.dumps(p)}) {{ push(out, text(x)) }}")
        lines.append('print(join(out, " "))')
    prog = pathlib.Path(tmp) / "llm_check.nn"
    (pathlib.Path(tmp) / "llm.nn").write_text((ROOT / "aios" / "ai" / "llm.nn").read_text())
    (pathlib.Path(tmp) / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text())
    prog.write_text("\n".join(lines) + "\n")
    return prog

def main():
    native = "--native" in sys.argv
    w = load(MODEL)
    vocab = [chr(c) for c in w["vocab"]]
    at = {c: i for i, c in enumerate(vocab)}
    with tempfile.TemporaryDirectory() as tmp:
        prog = nunn_program(tmp)
        runs = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                "nunnc run": [str(NUNNC), "run", str(prog)]}
        if native:
            exe = pathlib.Path(tmp) / "llm_check"
            subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True, capture_output=True)
            runs["native"] = [str(exe)]
        outs = {}
        for name, cmd in runs.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            outs[name] = r.stdout + r.stderr
        first = outs["interpreter"]
        bad = 0
        for name, out in outs.items():
            if out != first:
                print(f"DIFFER: {name} prints something else than the interpreter")
                bad += 1
        lines = first.splitlines()
        if len(lines) != 2 * len(PROMPTS):
            print("the Nunn program failed:\n" + first)
            sys.exit(1)
        for i, p in enumerate(PROMPTS):
            ids = [at.get(c, at[" "]) for c in p]
            cont, last = numpy_run(w, ids, N)
            want = (p + "".join(vocab[i] for i in cont)).replace("\n", "|")
            got = lines[2 * i]
            scores = np.array([float(x) for x in lines[2 * i + 1].split()])
            err = float(np.abs(scores - last).max())
            ok = got == want and err < 1e-4
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {got!r}" + ("" if got == want else f"  numpy: {want!r}")
                  + f"  (scores within {err:.1e})")
    print(f"{len(PROMPTS)} prompts, {len(runs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
