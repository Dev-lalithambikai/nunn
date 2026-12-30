#!/usr/bin/env python3
"""Attack lab: speech to text (aios/ai/speech.nn, aios-hear.nn, aios-listen; decision 323).

1. Files that lie, given to aios-hear: broken and odd WAV files, settings, pieces of text
   and tensors changed one at a time. It must print words or a plain reason: no crash, no
   hang, no memory far beyond what the files explain, and nothing on the screen that
   steers a terminal.
2. (root, util-linux) aios-listen: what runs is in a petal without network and without the
   owner's files; the recording is in memory only and gone afterwards, also after a kill;
   names with odd characters, links, missing and signed models.

    python3 tests/attack/fuzz_speech.py [how many changed files, default 600] [seed]
"""
import json, os, pathlib, random, shutil, signal, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tests" / "attack")]
import compare_speech as cs
import fuzz_files as ff
import fuzz_model as fm

AI = ROOT / "aios" / "ai"


def build(source, out):
    subprocess.run([str(ff.NUNNC), "build", str(source), "-o", str(out)], check=True)


def files(n, rng, tmp, hear):
    nprng = np.random.default_rng(323)
    good = tmp / "good"
    good.mkdir()
    cfg, w = cs.CFG, cs.make_model(nprng, cs.CFG)
    (good / "config.json").write_text(json.dumps(cfg))
    (good / "tokens.json").write_text(json.dumps(cs.TOKENS))
    cs.save(good / "model.safetensors", w)
    x = cs.speechlike(nprng, 0.6)
    cs.wav(tmp / "good.wav", x)
    code, out, secs, mb = ff.run([hear, good, tmp / "good.wav"])
    assert code == 0 and "refused" not in out, out
    print(f"the good model and recording: {secs:.1f} s, {mb} MB: {out.strip()[:60]!r}")
    sound, weights = (tmp / "good.wav").read_bytes(), (good / "model.safetensors").read_bytes()
    size = len(weights) + len(sound)
    head = struct.unpack("<Q", weights[:8])[0]
    body = sound[44:]
    wavs = {"empty file": b"", "RIFF only": b"RIFF", "no samples": ff.wav(body=b""), "one sample": ff.wav(body=b"\1\0"), "half a sample": ff.wav(body=b"\1"),
            "says 4 GB": ff.wav(body=body, size=(1 << 32) - 1), "0 channels": ff.wav(ch=0), "65535 channels": ff.wav(ch=65535, body=body), "7 channels": ff.wav(ch=7, body=body),
            "0 Hz": ff.wav(rate=0), "1 Hz": ff.wav(rate=1, body=body), "4 GHz": ff.wav(rate=(1 << 32) - 1, body=body), "8001 Hz": ff.wav(rate=8001, body=body),
            "44100 Hz": ff.wav(rate=44100, body=body), "192 kHz": ff.wav(rate=192000, body=body), "24 bits": ff.wav(bits=24, body=body), "8 bits": ff.wav(bits=8, body=body),
            "float": ff.wav(fmt=3, bits=32, body=body), "all loudest": ff.wav(body=b"\xff\x7f" * 9000), "noise": ff.wav(body=os.urandom(20000)),
            "text": b"hello\n" * 100, "cut": sound[:60]}
    toks = {"steering": ["\x1b[2J\x07" + t + "\u202e\x9b" for t in cs.TOKENS], "empty": [""] * 40, "long": ["▁" + "a" * 20000] * 40, "nested": [[t] for t in cs.TOKENS],
            "same": {t: 0 for t in cs.TOKENS}, "none": None, "number": 7, "huge numbers": {t: 1 << 62 for t in cs.TOKENS}, "brackets": ["<", ">", "<>", "<a"] * 10}
    jobs = [("wav", k, v) for k, v in wavs.items()] + [("tokens", k, v) for k, v in toks.items()]
    jobs += [("config", at, v) for at in fm.places(cfg) for v in fm.ODD]
    first, rest = jobs[:len(wavs) + len(toks)], jobs[len(wavs) + len(toks):]
    rng.shuffle(rest)
    jobs = first + rest[:n // 2]
    for i in range(n // 8):
        b = bytearray(sound)
        for _ in range(rng.choice([1, 1, 3])):
            b[rng.randrange(0, 48)] = rng.choice([0, 1, 127, 128, 255, rng.randrange(256)])
        jobs.append(("wav", f"changed {i}", bytes(b)))
    # (made when its turn comes: a program's peak memory starts at that of whoever started
    # it, so this one may not hold hundreds of models)
    jobs += [("weights", f"{('list', 'numbers', 'cut')[i % 3]} {i}", rng.randrange(1 << 30)) for i in range(n - len(jobs))]

    def changed(kind, seed):
        b, rng = bytearray(weights), random.Random(seed)
        if kind == "list":          # the list of tensors
            b[rng.randrange(0, 8 + head)] = rng.randrange(256)
        elif kind == "numbers":     # numbers that are not numbers, or far too large
            for _ in range(40):
                at = 8 + head + 4 * rng.randrange((len(b) - 8 - head) // 4)
                b[at:at + 4] = struct.pack("<I", rng.choice([0x7F800000, 0xFF800000, 0x7FC00000, 0x7F7FFFFF, 0xFF7FFFFF, 1]))
        else:
            b = b[:rng.randrange(len(b))]
        return bytes(b)

    def one(job):
        i, (what, name, new) = job
        d = tmp / f"m{i}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(fm.put(cfg, name, new) if what == "config" else cfg))
        (d / "tokens.json").write_text(json.dumps(new if what == "tokens" else cs.TOKENS))
        (d / "model.safetensors").write_bytes(changed(name.split()[0], new) if what == "weights" else weights)
        (d / "a.wav").write_bytes(new if what == "wav" else sound)
        got = ff.run([hear, d, d / "a.wav", *(["--bits", "8"] if i % 4 == 0 else [])])
        ff.judge(f"speech {what} {name if isinstance(name, str) else '.'.join(map(str, name))} = {str(new)[:30] if what == 'config' else ''}", "native", size, got, 200)
        if any(ord(c) < 32 and c not in "\n\t" or 127 <= ord(c) < 160 or c == "\u202e" for c in got[1]):
            ff.findings.append(f"{what} {name}: steers the terminal")
            print("FAILED ", ff.findings[-1])
        shutil.rmtree(d)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(one, enumerate(jobs)))
    print(f"{len(jobs)} changed files")


def petal(tmp, hear):
    """aios-listen as the owner runs it, with a stand-in for aios-hear that looks around."""
    if os.geteuid() != 0 or not all(shutil.which(t) for t in ("unshare", "setpriv", "prlimit")):
        print("aios-listen: needs root and util-linux; not looked at")
        return
    if not (pathlib.Path("/usr/lib/aios/aios-confine").exists() or shutil.which("aios-confine")):
        os.makedirs("/usr/lib/aios", exist_ok=True)
        shutil.copy(ROOT / "compiler/target/release/aios-confine", "/usr/lib/aios/aios-confine")
        os.chmod("/usr/lib/aios/aios-confine", 0o755)
        placed = ["/usr/lib/aios/aios-confine"]
    else:
        placed = []
    bins = pathlib.Path("/usr/lib/aios-listen-test")
    bins.mkdir()
    os.chmod(bins, 0o755)

    def check(ok, what, got=""):
        ff.done += 1
        print(("ok      " if ok else "FAILED  ") + what + ("" if ok else f"   {got!r}"))
        if not ok:
            ff.findings.append(what)

    memory = [d for d in ("/run", "/dev/shm") if subprocess.run(["stat", "-f", "-c", "%T", d], capture_output=True, text=True).stdout.strip() == "tmpfs"]
    boxes = lambda: [p for d in memory for p in pathlib.Path(d).glob("aios-listen.*")]
    try:
        for n, p in {"aios-hear": hear, "aios-petal": ROOT / "aios/lotus/aios-petal"}.items():
            shutil.copy(p, bins / n)
            os.chmod(bins / n, 0o755)
        env = {"PATH": f"{bins}:{os.environ['PATH']}", "AIOS_KEYS": str(tmp / "nokeys")}
        cmd = ["sh", str(AI / "aios-listen")]
        run = lambda *a, **k: subprocess.run([*cmd, *map(str, a)], capture_output=True, text=True, timeout=120, env=env | k)
        sound, model = tmp / "good.wav", tmp / "good"
        plain = subprocess.run([str(hear), str(model), str(sound)], capture_output=True, text=True).stdout
        r = run(sound, "--model", model)
        check(r.returncode == 0 and r.stdout == plain, "the words, as aios-hear alone gives them", r.stdout + r.stderr)
        r = run(sound, "--model", model, "--bits", "8")
        check(r.returncode == 0 and "refused" not in r.stdout, "in 8 bits", r.stdout + r.stderr)
        check(not boxes(), "nothing of it is left", boxes())
        odd = tmp / "a b;$(touch hacked) 'x'\n.wav"
        shutil.copy(sound, odd)
        r = run(odd, "--model", model)
        check(r.stdout == plain and not list(tmp.glob("*hacked")) and not pathlib.Path("hacked").exists(), "a name with spaces, quotes and commands in it", r.stdout + r.stderr)
        r = run(tmp / "none.wav", "--model", model)
        check(r.returncode == 1 and "there is no recording" in r.stderr, "no such recording", r.stderr)
        r = run(sound, "--model", tmp / "nowhere")
        check(r.returncode == 1 and "there is no speech model" in r.stderr, "no model", r.stderr)
        r = run(sound, "--model", model, "--modle", "x")
        check(r.returncode == 1 and "unknown option" in r.stderr, "an unknown option", r.stderr)
        (tmp / "text.wav").write_text("not a sound")
        r = run(tmp / "text.wav", "--model", model)
        check("cannot read this WAV file" in r.stdout + r.stderr and not boxes(), "a text called .wav", r.stdout + r.stderr)
        # the owner's keys are there: an unsigned model is refused
        keys = tmp / "keys"
        keys.mkdir()
        (keys / "owner.pub").write_text("00" * 2592)
        r = run(sound, "--model", model, AIOS_KEYS=str(keys))
        check("is refused: it is not signed" in r.stdout, "with the owner's keys, an unsigned model", r.stdout + r.stderr)
        # a stand-in that looks around from where aios-hear is
        secret = tmp / "owner-secret.txt"
        secret.write_text("k")
        os.chmod(secret, 0o644), os.chmod(tmp, 0o755)
        look = f"""#!/bin/sh
echo "uid $(id -u)"
echo "nets $(tail -n +3 /proc/net/dev | grep -vc 'lo:')"
[ -e {secret} ] && echo "sees the secret"
ls /run /home
( : > /usr/x ) 2>/dev/null && echo "writes /usr"
( : > /home/model/config.json ) 2>/dev/null && echo "its own copy"
grep -E 'NoNewPrivs|Seccomp:|CapBnd' /proc/self/status
echo end
"""
        (bins / "aios-hear").write_text(look)
        r = run(sound, "--model", model)
        t = r.stdout
        check("end" in t and "uid 0" not in t and "nets 0" in t, "the work is done by a user of its own, without network", t + r.stderr)
        check("sees the secret" not in t and "writes /usr" not in t and "aios-listen" not in t, "it sees and changes nothing of the owner's", t)
        check("NoNewPrivs:\t1" in t and "Seccomp:\t2" in t and "CapBnd:\t0000000000000000" in t, "no privileges, the kernel's filter on", t)
        check(json.loads((model / "config.json").read_text()) == cs.CFG, "the model itself is not changed by it")
        # stopped in the middle
        (bins / "aios-hear").write_text("#!/bin/sh\necho started\nsleep 60\n")
        for how in (signal.SIGTERM, signal.SIGINT, signal.SIGKILL):
            p = subprocess.Popen([*cmd, str(sound), "--model", str(model)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True)
            p.stdout.readline()
            there = len(boxes())
            t0 = time.time()
            p.send_signal(how)
            p.wait(20)
            if how == signal.SIGKILL:
                check(len(boxes()) == 1, "killed outright: the box stays in memory", boxes())
                subprocess.run(["pkill", "-KILL", "-f", "^sleep 60$"])
                (bins / "aios-hear").write_text("#!/bin/sh\necho next\n")
                r = run(sound, "--model", model)
                check("next" in r.stdout and not boxes(), "and the next start takes it away", (r.stdout + r.stderr, boxes()))
            else:
                time.sleep(0.3)
                left = subprocess.run(["pgrep", "-f", "^sleep 60$"], capture_output=True, text=True).stdout
                check(there == 1 and not boxes() and time.time() - t0 < 5 and not left, f"{how.name}: it stops at once and nothing is left", (there, boxes(), left))
    finally:
        shutil.rmtree(bins)
        for p in placed:
            os.remove(p)
        for b in boxes():
            shutil.rmtree(b)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 323)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        hear = tmp / "aios-hear"
        build(AI / "aios-hear.nn", hear)
        files(n, rng, tmp, hear)
        petal(tmp, hear)
    print(f"{ff.done} looked at, {len(ff.findings)} findings")
    return 1 if ff.findings else 0


if __name__ == "__main__":
    sys.exit(main())
