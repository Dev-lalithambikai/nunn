#!/usr/bin/env python3
"""The AI service (aios/ai/service.nn) under load (decision 182), on a small random Llama
model made as tests/compare_llama.py makes them.

Checked, in the interpreter, `nunnc run` and (with --native) native code, which must print
the same:
  - requests waiting together are answered eight at a time, the apps in turn: an app that
    sends hundreds waits for its own;
  - with room for a number of tokens (service.use_room), requests are worked on together
    only as far as they fit, and every answer is what it is with no limit;
  - a request that needs more than there is room for is refused with the numbers, and the
    others are still answered;
  - fewer-bit key/value caches make the room larger;
  - one app holds 32 connections and no more.

    python3 tests/compare_service.py [--native]
"""
import json, pathlib, shutil, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as CL

ROOT, NUNNC = CL.ROOT, CL.NUNNC

PROGRAM = """import service
import llama

// ---- whose turn it is
fn picks(owners: list, room: int) -> list {
    let t = service.turns(owners, room)
    var out = []
    var i = 0
    while i < len(owners) {
        if has(t, i) { push(out, i) }
        i = i + 1
    }
    return out
}
print("turns:", picks(["a", "a", "a", "a", "b", "c", "a", "c"], 4), picks(["a", "a", "b"], 8), picks([], 8), picks(["a", "a", "a"], 2))

// ---- room
service.use_model("MODEL")
var long = "complete: "
for i in 1..30 { long = long + "The Sun is a star. " }
let asks = ["complete: Water boils at", "complete: The Sun", "complete: Nunn programs", long, "complete: நீர்", "complete: x"]
let free = service.answer_all(asks)
let need = service.tokens_of(service.plan(long))
print("the long one needs", need > 200, "tokens")
service.use_room(need)
print("room for the longest: the same answers", service.answer_all(asks) == free)
service.use_room(2 * need)
print("room for two: the same answers", service.answer_all(asks) == free)
service.use_room(need - 1)
let tight = service.answer_all(asks)
print("the long one:", replace(replace(tight[3], text(need), "N"), text(need - 1), "N - 1"))
var same = 0
for i in [0, 1, 2, 4, 5] { if tight[i] == free[i] { same = same + 1 } }
print("the others: the same", same, "of 5")
service.use_room(0)
let f32 = service.tokens_in(1000)
service.use_kv_bits(8, 8)
print("room in tokens for the memory of 1000 in f32:", f32, "in f32,", service.tokens_in(1000), "in 8 bits")
service.use_kv_bits(0, 0)

// ---- eight at a time
service.prepare("FOLDER")
let server = service.open_socket("FOLDER")
var apps = []
for i in 0..19 {
    push(apps, connect("FOLDER/socket"))
    send(apps[i], service.pack(asks[i % 3]))
}
var got = []
for i in 1..4 { push(got, service.serve(server)) }
var right = 0
for i in 0..19 {
    if trim(service.unpack(receive(apps[i]))) == trim(free[i % 3]) { right = right + 1 }
    close(apps[i])
}
print("answered", got, "right", right, "waiting", len(service.PENDING))

// ---- one app holds so many connections and no more; the next is told so
var held = []
for i in 1..34 { push(held, connect("FOLDER/socket")) }
print("asked", service.serve(server), "held", len(service.PENDING), receive(held[32]))
for c in held { close(c) }
service.serve(server)
print("held after they hung up", len(service.PENDING))
close(server)
"""

WANT = """turns: [0, 1, 4, 5] [0, 1, 2] [] [0, 1]
the long one needs true tokens
room for the longest: the same answers true
room for two: the same answers true
the long one: (request too long for this machine: it needs N tokens with its answer, the most is N - 1)
the others: the same 5 of 5
room in tokens for the memory of 1000 in f32: 1000 in f32, 2000 in 8 bits
answered [8, 8, 4, 0] right 20 waiting 0
asked 0 held 32 (not answered: too many requests at once)
held after they hung up 24
"""


def main():
    native = "--native" in sys.argv
    bc = CL.byte_chars()
    merges = CL.train_bpe(CL.CORPUS, 200)
    vocab = {c: i for i, c in enumerate(bc)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in CL.SPECIAL:
        vocab[t] = len(vocab)
    bad, outs = 0, {}
    ways = ["interpreter", "nunnc run"] + (["native"] if native else [])
    for way in ways:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            shutil.copytree(ROOT / "aios" / "ai", tmp / "ai")
            shutil.copytree(ROOT / "aios" / "lotus", tmp / "ai" / "lotus", dirs_exist_ok=True)
            (tmp / "m").mkdir()
            cfg, w = CL.make_model(np.random.default_rng(182), len(vocab), True, eos)
            CL.save_model(tmp / "m", cfg, w)
            (tmp / "m" / "tokenizer.json").write_text(json.dumps({
                "version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in CL.SPECIAL],
                "pre_tokenizer": {"type": "ByteLevel"},
                "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}), encoding="utf-8")
            prog = tmp / "ai" / "zz_check.nn"
            prog.write_text(PROGRAM.replace("MODEL", str(tmp / "m")).replace("FOLDER", str(tmp / "run")), encoding="utf-8")
            cmd = {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                   "nunnc run": [str(NUNNC), "run", str(prog)], "native": [str(tmp / "check")]}[way]
            if way == "native":
                subprocess.run([str(NUNNC), "build", str(prog), "-o", str(tmp / "check")], check=True, capture_output=True)
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            outs[way] = r.stdout + r.stderr
    for way, o in outs.items():
        if o != WANT:
            bad += 1
            print(f"DIFF {way}:")
            for a, b in zip(o.splitlines() + [""] * 9, WANT.splitlines()):
                if a != b:
                    print(f"  got  {a}\n  want {b}")
    print(f"the AI service's turns and room, {len(outs)} ways of running Nunn: {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
