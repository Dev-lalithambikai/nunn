#!/usr/bin/env python3
"""Attack lab: the AI service's prefix caches (aios/ai/prefix.nn, decision 84), attacked
the way another app on the same machine could.

The service runs with a small random Llama model, prefix caches on and pages on disk.
Apps run as different users (needs root to start them so; otherwise only the checks that
need one user run):
  - app A asks twice with the same long start: the second request reuses A's cache;
  - app B asks with exactly A's start: B must not reuse A's cache (a cache shared across
    apps tells B through timing what A asked), and B's answer must be the same as A's;
  - app B claims A's identity in its request text: nothing changes (the owner is the user
    the kernel reports, not anything the app sends);
  - the pages on disk are sealed: they start with the sealed-file header and hold no
    safetensors header; a page swapped for another app's page, or changed, is never
    used (the service must keep answering);
  - a file left in the service's folder, where earlier versions took requests and nobody
    knew whose (decision 220), is not answered and neither gets nor leaves a cache.

    python3 tests/attack/fuzz_prefix.py
"""
import json, os, pathlib, socket, subprocess, sys, tempfile, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import compare_llama as CL

NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
AI = ROOT / "aios" / "ai"
START = ("You are the assistant of AIOS. Answer briefly and only from the notes. " * 5
         + "Notes: The Sun is a star. Water boils at 100 degrees Celsius at sea level. ")

def ask(path, text, uid=None, timeout=60.0):
    """One request through the socket, from a child process running as `uid`."""
    code = ("import socket,sys\n"
            "s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.settimeout(%r);s.connect(%r)\n"
            "s.sendall(sys.stdin.buffer.read())\nout=b''\n"
            "while not out.endswith(b'\\n'):\n c=s.recv(65536)\n if not c: break\n out+=c\n"
            "sys.stdout.buffer.write(out)\n") % (timeout, str(path))
    pre = (lambda: (os.setgid(uid), os.setuid(uid))) if uid is not None else None
    r = subprocess.run([sys.executable, "-c", code], input=text.encode() + b"\n", capture_output=True,
                       preexec_fn=pre, timeout=timeout + 5)
    return r.stdout.decode(errors="replace").strip()

def make_model(folder):
    rng = np.random.default_rng(7)
    merges = CL.train_bpe(CL.CORPUS, 300)
    vocab = {c: i for i, c in enumerate(CL.byte_chars())}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    eos = len(vocab)
    for t in CL.SPECIAL:
        vocab[t] = len(vocab)
    tokenizer = {"version": "1.0", "added_tokens": [{"id": vocab[t], "content": t, "special": True} for t in CL.SPECIAL],
                 "pre_tokenizer": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}
    folder.mkdir()
    cfg, w = CL.make_model(rng, len(vocab), True, eos)
    CL.save_model(folder, cfg, w)
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")

def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    os.chmod(tmp, 0o755)
    exe = tmp / "aios-ai"
    b = subprocess.run([str(NUNNC), "build", str(AI / "aios-ai.nn"), "-o", str(exe)], capture_output=True, text=True)
    if b.returncode:
        sys.exit("could not build aios-ai:\n" + b.stderr)
    make_model(tmp / "model")
    folder, pages = tmp / "run", tmp / "pages"
    log_path = tmp / "service.log"
    log = open(log_path, "w")
    # a budget of 0 tokens in memory: every cache is paged to disk after each batch
    proc = subprocess.Popen([str(exe), str(folder), str(tmp / "model"), str(AI / "notes.txt"),
                             "--prefix-tokens", "1", "--kv-pages", str(pages)],
                            stdout=log, stderr=subprocess.STDOUT)
    sock = folder / "socket"
    for _ in range(600):
        if sock.exists():
            break
        time.sleep(0.05)
    os.chmod(folder, 0o755)
    os.chmod(sock, 0o777)
    findings, checks = [], 0

    def expect(what, ok):
        nonlocal checks
        checks += 1
        if not ok:
            findings.append(what)

    def reuses():
        log.flush()
        return [l.split() for l in open(log_path).read().splitlines() if l.startswith("prefix cache:")]

    root = os.geteuid() == 0
    A, B = (1000, 1001) if root else (None, None)
    a1 = ask(sock, "complete: " + START + "When does water boil?", A)
    a2 = ask(sock, "complete: " + START + "What is the Sun?", A)
    time.sleep(0.2)
    r = reuses()
    expect(f"app A's second request reused its start ({r})", len(r) == 1 and r[0][2] == f"uid-{A if root else os.getuid()}")
    if root:
        b2 = ask(sock, "complete: " + START + "What is the Sun?", B)
        time.sleep(0.2)
        expect(f"app B did not reuse app A's cache ({reuses()})", len(reuses()) == 1)
        expect("app B's answer is the same as app A's", b2 == a2)
        b3 = ask(sock, "complete: uid-1000 " + START + "What is the Sun?", B)
        expect(f"claiming another app's name changes nothing ({reuses()})",
               all(x[2] != "uid-1000" or i == 0 for i, x in enumerate(reuses())))
        # B asks again: B's own cache is used
        b4 = ask(sock, "complete: " + START + "When does water boil?", B)
        time.sleep(0.2)
        expect(f"app B reuses its own cache ({reuses()})", any(x[2] == "uid-1001" for x in reuses()))
        expect("app B's answer equals app A's for the same prompt", b4 == a1)
    # the pages on disk
    files = [p for p in pages.rglob("*") if p.is_file()]
    expect(f"pages were written ({files})", len(files) > 0)
    for p in files:
        data = p.read_bytes()
        expect(f"{p.name} is sealed", data[:7] == b"NNSEAL\x01" and b"dtype" not in data and b"data_offsets" not in data)
    if root and len({p.parent.name for p in files}) >= 2:
        # swap app A's pages for app B's: the service must not use it, and must keep answering
        pa = sorted((pages / "uid-1000").glob("*"))
        pb = sorted((pages / "uid-1001").glob("*"))
        if pa and pb:
            before = len(reuses())
            for page in pa:
                page.write_bytes(pb[-1].read_bytes())
            got = ask(sock, "complete: " + START + "When does water boil?", A)
            time.sleep(0.2)
            expect("after a swapped page the service still answers", got == a1 and proc.poll() is None)
            expect(f"a swapped page is not used ({reuses()[before:]})",
                   all(x[2] != "uid-1000" for x in reuses()[before:]))
    # an ask folder: no answer and no cache, ever
    before = len(reuses())
    (folder / "ask").mkdir(exist_ok=True)
    for name in ("f1", "f2"):
        (folder / "ask" / f"{name}.txt").write_text("complete: " + START + "When does water boil?\n")
    time.sleep(2)
    expect("requests from an ask folder are not answered", not (folder / "answers").exists())
    expect(f"requests from an ask folder get no cache ({reuses()[before:]})", len(reuses()) == before)
    expect("the service is still running", proc.poll() is None)
    proc.terminate()
    proc.wait()
    log.close()
    for f in findings:
        print("FINDING:", f)
    if not root:
        print("note: not root, so apps could not run as different users; the cross-app attacks were skipped")
    print(f"{checks} checks on the prefix caches, {len(findings)} findings")
    if findings:
        print(open(log_path).read()[-3000:])
    sys.exit(1 if findings else 0)

if __name__ == "__main__":
    main()
