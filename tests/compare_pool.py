#!/usr/bin/env python3
"""Device pooling (aios/ai/pool.nn, decision 132): a model's layers split between two
devices (here two processes on this machine, over TCP on 127.0.0.1).

A random Llama-family model of 4 layers is split with pool.split_layers(): the worker
keeps layers 2-3 only, the head layers 0-1 with the embeddings and the output. The head
joins the worker with the pool key and writes each prompt's continuation; the ids and the
scores must be exactly (to the last bit) those of the whole model on one machine. Then:
a head with another pool key is refused (and the worker says why); a message changed on
the way (a proxy flips one bit of the head's third message) is refused by the worker,
which stops; nothing the worker sent is readable without the keys (the proxy sees no
plaintext of the rows). Public-key cryptography is slow interpreted, so the runs are
`nunnc run` (and native code with --native).

    python3 tests/compare_pool.py [--native]
"""
import json, pathlib, socket, subprocess, sys, tempfile, threading, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_llama as cl
import compare_router as cr

ROOT = cl.ROOT
NUNNC = cl.NUNNC
N = 6
PROCS = []      # the workers started, stopped at the end whatever happens


def nunn(prog, native, tmp, name):
    if native:
        exe = tmp / (name + ".exe")
        r = subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"could not build {prog.name}:\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
        return [str(exe)]
    return [str(NUNNC), "run", str(prog)]


def proxy(listen_port, target_port, flip_at, seen):
    """A man in the middle: passes bytes both ways, flips one bit in the head's
    flip_at-th line (0: none), and keeps what it saw."""
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", listen_port))
    srv.listen(1)

    def run():
        a, _ = srv.accept()
        b = socket.create_connection(("127.0.0.1", target_port))

        def pipe(src, dst, flip):
            n, buf = 0, b""
            while True:
                try:
                    got = src.recv(65536)
                except OSError:
                    break
                if not got:
                    break
                seen.append(got)
                if flip:
                    buf += got
                    out = b""
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        n += 1
                        if n == flip_at:
                            line = line[:-3] + (b"0" if line[-3:-2] != b"0" else b"1") + line[-2:]
                        out += line + b"\n"
                    got = out
                try:
                    dst.sendall(got)
                except OSError:
                    break
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        t1 = threading.Thread(target=pipe, args=(a, b, flip_at > 0), daemon=True)
        t2 = threading.Thread(target=pipe, args=(b, a, False), daemon=True)
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        srv.close()
    threading.Thread(target=run, daemon=True).start()


def main():
    native = "--native" in sys.argv
    rng = np.random.default_rng(13)
    merges = cl.train_bpe(cl.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(cl.byte_chars())}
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
        for f in ("llama.nn", "checked.nn", "pool.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "lotus").mkdir()
        for f in (ROOT / "aios" / "lotus").glob("*.nn"):
            (tmp / "lotus" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        full = tmp / "full"
        full.mkdir()
        cfg, w = cr.make(rng, len(vocab), eos, 48, 4, 64)
        cl.save_model(full, cfg, w)
        (full / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
        split = tmp / "split.nn"
        split.write_text(f'import pool\nprint(pool.split_layers("{full}", "{tmp / "head"}", 0, 2, true), '
                         f'pool.split_layers("{full}", "{tmp / "worker"}", 2, 4, false), '
                         f'pool.split_layers("{full}", "{tmp / "head1"}", 0, 1, true), '
                         f'pool.split_layers("{full}", "{tmp / "worker1"}", 1, 2, false))\n', encoding="utf-8")
        r = subprocess.run([str(NUNNC), "run", str(split)], capture_output=True, text=True, cwd=tmp)
        print(f"split: {r.stdout.strip()} tensors (head, worker)")
        prompts = cl.PROMPTS[:3]
        key, other = "11" * 32, "22" * 32
        ask = "".join(f"let r{i} = llama.run_all(llama.M[0], [llama.encode(llama.T[0], {json.dumps(p, ensure_ascii=False)})], "
                      f"[{N}], [{{}}])[0]\nprint(r{i}[0])\nout = []\nfor x in r{i}[1] {{ push(out, text(bits(float(x)))) }}\n"
                      f'print(join(out, " "))\n' for i, p in enumerate(prompts))
        whole = tmp / "whole.nn"
        whole.write_text(f'import llama\nllama.use("{full}")\nvar out = []\n' + ask, encoding="utf-8")
        want = subprocess.run(nunn(whole, native, tmp, "whole"), capture_output=True, text=True, cwd=tmp, timeout=900)

        def worker(port, k, folder="worker", a=2, b=4):
            prog = tmp / f"worker{port}.nn"
            prog.write_text(f'import llama\nimport pool\nllama.use("{tmp / folder}")\n'
                            f'print(pool.serve("tcp:127.0.0.1:{port}", "{k}", {a}, {b}, 1))\n', encoding="utf-8")
            wp = subprocess.Popen(nunn(prog, native, tmp, f"worker{port}"), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, cwd=tmp)
            PROCS.append(wp)
            return wp

        def head(port, k, name, folder="head", joins=None):
            joins = joins or [(port, 2, 4)]
            prog = tmp / f"{name}.nn"
            j = "".join(f'why = why + pool.join("tcp:127.0.0.1:{pt}", "{k}", {a}, {b})\n' for pt, a, b in joins)
            prog.write_text(f'import llama\nimport pool\nllama.use("{tmp / folder}")\nvar why = ""\n' + j +
                            f'print("joined:", why == "", why)\n'
                            f'var out = []\nif why == "" {{\n' + ask + '}\nprint("error:", pool.pool_error())\npool.leave()\n',
                            encoding="utf-8")
            return subprocess.run(nunn(prog, native, tmp, name), capture_output=True, text=True, cwd=tmp, timeout=900)

        # the pool gives the whole model's answers, to the last bit
        wp = worker(47301, key)
        time.sleep(2)
        t0 = time.time()
        got = head(47301, key, "head")
        took = time.time() - t0
        wout = wp.communicate(timeout=120)[0]
        lines = got.stdout.splitlines()
        ok = (lines[0] == "joined: true " and lines[1:-1] == want.stdout.splitlines() and lines[-1] == "error: "
              and wout.strip() == '[1, "the head left"]')
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {len(prompts)} prompts on a pool of two (layers 2-3 on the worker): the same ids "
              f"and the same bits of every score as the whole model ({took:.1f} s; worker: {wout.strip()})"
              + ("" if ok else f"\n  head: {got.stdout[-1500:]}{got.stderr[-800:]}\n  whole: {want.stdout[-500:]}"))

        # a chain of three devices: layer 0 and the ends on the head, layer 1 on one
        # worker, layers 2-3 on another
        wa = worker(47305, key, "worker1", 1, 2)
        wb = worker(47306, key)
        time.sleep(2)
        got = head(0, key, "chain", "head1", [(47305, 1, 2), (47306, 2, 4)])
        outs = [wa.communicate(timeout=120)[0].strip(), wb.communicate(timeout=120)[0].strip()]
        lines = got.stdout.splitlines()
        ok = (lines[0] == "joined: true " and lines[1:-1] == want.stdout.splitlines() and lines[-1] == "error: "
              and outs == ['[1, "the head left"]'] * 2)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a chain of three devices (layer 1 on one worker, 2-3 on another): the same bits "
              f"as the whole model (workers: {outs})" + ("" if ok else f"\n  head: {got.stdout[-1200:]}{got.stderr[-600:]}"))

        # a head with another pool key is refused
        wp = worker(47302, key)
        time.sleep(2)
        got = head(47302, other, "stranger")
        wout = wp.communicate(timeout=120)[0]
        ok = "joined: false" in got.stdout and "does not open" in wout and wout.strip().startswith("[1,")
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a head without the pool key is refused: head {got.stdout.splitlines()[:1]}, "
              f"worker {wout.strip()[-120:]!r}")

        # a message changed on the way is refused; the proxy sees no plaintext
        wp = worker(47303, key)
        time.sleep(2)
        seen = []
        proxy(47304, 47303, 4, seen)
        time.sleep(0.5)
        got = head(47304, key, "tampered")
        wout = wp.communicate(timeout=120)[0]
        raw = b"".join(seen)
        leaked = any(json.dumps(p).encode()[1:12] in raw for p in prompts)
        ok = "does not open" in wout and wout.strip().startswith("[1,") and not leaked
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a message changed on the way is refused (worker {wout.strip()[-110:]!r}); "
              f"nothing readable on the wire ({len(raw)} bytes seen)")
    print("compare_pool: " + ("all agree" if not bad else f"{bad} problems"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    try:
        main()
    finally:
        for wp in PROCS:
            if wp.poll() is None:
                wp.kill()
