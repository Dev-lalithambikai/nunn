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

        def worker(port, k, folder="worker", a=2, b=4, heads=1):
            prog = tmp / f"worker{port}.nn"
            prog.write_text(f'import llama\nimport pool\nllama.use("{tmp / folder}")\n'
                            f'print(pool.serve("tcp:127.0.0.1:{port}", "{k}", {a}, {b}, {heads}))\n', encoding="utf-8")
            wp = subprocess.Popen(nunn(prog, native, tmp, f"worker{port}"), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, cwd=tmp)
            PROCS.append(wp)
            return wp

        def head(port, k, name, folder="head", joins=None, questions=None):
            joins = joins or [(port, 2, 4)]
            prog = tmp / f"{name}.nn"
            j = "".join(f'why = why + pool.join("tcp:127.0.0.1:{pt}", "{k}", {a}, {b})\n' for pt, a, b in joins)
            prog.write_text(f'import llama\nimport pool\nllama.use("{tmp / folder}")\nvar why = ""\n' + j +
                            f'print("joined:", why == "", why)\n'
                            f'var out = []\nif why == "" {{\n' + (questions or ask) +
                            '}\nprint("error:", llama.remote_error())\npool.leave()\n', encoding="utf-8")
            return subprocess.run(nunn(prog, native, tmp, name), capture_output=True, text=True, cwd=tmp, timeout=900)

        def last(out):
            lines = out.strip().splitlines()
            return lines[-1] if lines else ""

        # the pool gives the whole model's answers, to the last bit
        wp = worker(47301, key)
        time.sleep(2)
        t0 = time.time()
        got = head(47301, key, "head")
        took = time.time() - t0
        wout = wp.communicate(timeout=120)[0]
        lines = got.stdout.splitlines()
        ok = (lines[0] == "joined: true " and lines[1:-1] == want.stdout.splitlines() and lines[-1] == "error: "
              and last(wout) == '[1, "the head left"]')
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
              and [last(o) for o in outs] == ['[1, "the head left"]'] * 2)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a chain of three devices (layer 1 on one worker, 2-3 on another): the same bits "
              f"as the whole model (workers: {outs})" + ("" if ok else f"\n  head: {got.stdout[-1200:]}{got.stderr[-600:]}"))

        # refused, without stopping the worker for the owner's own head: a head without the
        # pool key, a head asking for other layers, and a connection that says nothing
        # (dropped after the key exchange's 30 s); none counts as served
        wp = worker(47302, key)
        time.sleep(2)
        got = head(47302, other, "stranger")
        got2 = head(47302, key, "wrongrange", "head1", [(47302, 1, 4)])
        silent = socket.create_connection(("127.0.0.1", 47302))
        time.sleep(0.5)
        t0 = time.time()
        got3 = head(47302, key, "after")
        took = time.time() - t0
        silent.close()
        wout = wp.communicate(timeout=120)[0]
        lines3 = got3.stdout.splitlines()
        ok = ("joined: false" in got.stdout and "joined: false" in got2.stdout and "does not open" in wout
              and "asked for other layers" in wout and "did not answer the key exchange" in wout
              and lines3[1:-1] == want.stdout.splitlines() and last(wout) == '[1, "the head left"]')
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} refused: a head without the pool key, a head asking for other layers, a silent "
              f"connection (dropped in {took:.0f} s); then the owner's head is served as before"
              + ("" if ok else f"\n  worker: {wout[-900:]}\n  heads: {got.stdout[-200:]} | {got2.stdout[-200:]} | "
                               f"{got3.stdout[-300:]}{got3.stderr[-300:]}"))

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
        lines = got.stdout.splitlines()
        # the head gives nothing rather than answers without the worker's layers
        withheld = lines[1:-1] == ["[]", "0"] * len(prompts) and "failed" in lines[-1]
        ok = "does not open" in wout and last(wout).startswith("[1,") and not leaked and withheld
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a message changed on the way is refused (worker {last(wout)[:90]!r}); the head "
              f"withholds its answers ({lines[-1][:70]!r}); nothing readable on the wire ({len(raw)} bytes seen)"
              + ("" if ok else f"\n  head: {got.stdout[-600:]}{got.stderr[-300:]}"))

        # a head with the key that sends what no head sends: each ends its connection, the
        # worker stays up and then serves the owner's head as before
        evil = tmp / "evil.nn"
        cases = {"a forward step before a start": 'by.concat(by.utf8("F"), by.concat(pool.int_bytes([0, 0, 5]), pool.matrix_bytes(zeros(1, 48, "f32"))))',
                 "a start with a count of -1": 'by.concat(by.utf8("S"), by.be64(-1))',
                 "a start of 100000 tokens": 'by.concat(by.utf8("S"), by.concat(pool.int_bytes([100000]), pool.int_bytes([1, 2])))',
                 "an unknown message": 'by.utf8("Z")'}
        good_start = 'by.concat(by.utf8("S"), by.concat(pool.int_bytes([2]), pool.int_bytes([1, 2, 3])))'
        after_start = {"rows not in threes": 'by.concat(by.utf8("F"), by.concat(pool.int_bytes([0, 0, 5, 1]), pool.matrix_bytes(zeros(1, 48, "f32"))))',
                       "a row of the wrong width": 'by.concat(by.utf8("F"), by.concat(pool.int_bytes([0, 0, 5]), pool.matrix_bytes(zeros(1, 7, "f32"))))',
                       "a position past the run": 'by.concat(by.utf8("F"), by.concat(pool.int_bytes([0, 99, 5]), pool.matrix_bytes(zeros(1, 48, "f32"))))'}
        lines_e = ["import llama", "import pool", "import lotus.bytes as by", f'llama.use("{tmp / "head"}")']
        lines_e += ["var c = pool.Channel(0, [], [], 0, 0, \"\")", "var r = []"]
        for label, msg in list(cases.items()) + list(after_start.items()):
            lines_e += [f'c = pool.dial_channel(connect("tcp:127.0.0.1:47309"), pool.key_bytes("{key}"), pool.hello_for(2, 4))']
            if label in after_start:
                lines_e += [f"c = pool.put(c, {good_start})"]
            lines_e += [f"c = pool.put(c, {msg})", "r = pool.take(c, 30.0)",
                        f'print({json.dumps(label)}, r[0].error)', "close(c.conn)"]
        evil.write_text("\n".join(lines_e) + "\n", encoding="utf-8")
        n_bad = len(cases) + len(after_start)
        wp = worker(47309, key, heads=n_bad + 1)
        time.sleep(2)
        ev = subprocess.run(nunn(evil, native, tmp, "evil"), capture_output=True, text=True, cwd=tmp, timeout=900)
        got = head(47309, key, "after_evil")
        wout = wp.communicate(timeout=120)[0]
        ended = [x for x in wout.splitlines() if x.startswith("pool: a head's connection ended:")]
        lines = got.stdout.splitlines()
        ok = (len(ended) == n_bad + 1 and all("left" not in x for x in ended[:-1]) and ended[-1].endswith("the head left")
              and lines[1:-1] == want.stdout.splitlines())
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {n_bad} kinds of message no head sends each end their connection; the worker "
              f"stays up and serves the owner's head as before" +
              ("" if ok else f"\n  worker: {wout[-1500:]}\n  evil: {ev.stdout[-800:]}{ev.stderr[-800:]}\n  head: {got.stdout[-300:]}"))
        for x in ended[:-1]:
            print("       " + x)

        # a long prompt: messages far over one line's 1 MiB travel in sealed pieces
        if native:
            big = tmp / "big"
            big.mkdir()
            cfg2, w2 = cr.make(np.random.default_rng(17), len(vocab), eos, 512, 2, 64)
            cl.save_model(big, cfg2, w2)
            (big / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
            split2 = tmp / "split2.nn"
            split2.write_text(f'import pool\nprint(pool.split_layers("{big}", "{tmp / "bighead"}", 0, 1, true), '
                              f'pool.split_layers("{big}", "{tmp / "bigworker"}", 1, 2, false))\n', encoding="utf-8")
            subprocess.run([str(NUNNC), "run", str(split2)], capture_output=True, text=True, cwd=tmp)
            long_text = json.dumps(" ".join(cl.CORPUS.split()[:400]))
            q = (f"let rb = llama.run_all(llama.M[0], [llama.encode(llama.T[0], {long_text})], [3], [{{}}])[0]\n"
                 "print(len(llama.encode(llama.T[0], " + long_text + ")), rb[0])\nout = []\n"
                 "for x in rb[1] { push(out, text(bits(float(x)))) }\nprint(join(out, \" \"))\n")
            wholeb = tmp / "wholebig.nn"
            wholeb.write_text(f'import llama\nllama.use("{big}")\nvar out = []\n' + q, encoding="utf-8")
            wantb = subprocess.run(nunn(wholeb, native, tmp, "wholebig"), capture_output=True, text=True, cwd=tmp, timeout=1800)
            wp = worker(47310, key, "bigworker", 1, 2)
            time.sleep(2)
            got = head(47310, key, "bighead_run", "bighead", [(47310, 1, 2)], q)
            wout = wp.communicate(timeout=600)[0]
            lines = got.stdout.splitlines()
            n_tok = int(wantb.stdout.split()[0]) if wantb.stdout.strip() else 0
            ok = lines[1:-1] == wantb.stdout.splitlines() and lines[-1] == "error: " and n_tok * 512 * 8 > 1048576
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} a prompt of {n_tok} tokens 512 wide ({n_tok * 512 * 8 / 1048576:.1f} MiB of rows "
                  f"in one message): the same bits as the whole model"
                  + ("" if ok else f"\n  head: {got.stdout[-500:]}{got.stderr[-500:]}\n  whole: {wantb.stdout[-300:]}\n  worker: {wout[-500:]}"))
    print("compare_pool: " + ("all agree" if not bad else f"{bad} problems"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    try:
        main()
    finally:
        for wp in PROCS:
            if wp.poll() is None:
                wp.kill()
