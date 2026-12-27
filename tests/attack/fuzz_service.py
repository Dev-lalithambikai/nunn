#!/usr/bin/env python3
"""Attack lab: the AIOS AI service (aios/ai/aios-ai.nn), attacked the way a hostile app
on the same machine could: through its socket, and through the ask/answers folders
earlier versions had (decision 220: whatever is put there must have no effect).

Each attack is followed by an honest question; the service must still answer it (a
service that one app can stop is a denial of service for every app). Attacks:
  - bytes that are not UTF-8, on the socket and in an ask file
  - requests with nothing in them, and hundreds of odd ones
  - a very long line, a line with no end, a connection that never sends
  - many connections at once
  - an answers file planted as a symbolic link to a file outside the service's folder
    (the service must not write through it: that would let any app overwrite any file
    the service may write)
  - an ask file that is a symbolic link to a secret file (the service must not read it)

    python3 tests/attack/fuzz_service.py
"""
import os, pathlib, random, socket, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
AI = ROOT / "aios" / "ai"

def ask_socket(path, data, timeout=20.0):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(str(path))
    s.sendall(data)
    out = b""
    try:
        while not out.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            out += chunk
    except socket.timeout:
        out += b"<timeout>"
    s.close()
    return out

def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    exe = tmp / "aios-ai"
    b = subprocess.run([str(NUNNC), "build", str(AI / "aios-ai.nn"), "-o", str(exe)], capture_output=True, text=True)
    if b.returncode:
        sys.exit("could not build aios-ai:\n" + b.stderr)
    folder = tmp / "run"
    log = open(tmp / "service.log", "w")
    proc = subprocess.Popen([str(exe), str(folder), str(AI / "tiny.safetensors"), str(AI / "notes.txt")],
                            stdout=log, stderr=subprocess.STDOUT)
    sock = folder / "socket"
    for _ in range(300):
        if sock.exists():
            break
        time.sleep(0.05)
    findings = []

    def alive(after):
        if proc.poll() is not None:
            findings.append(f"the service stopped after: {after} (exit {proc.returncode})")
            return False
        try:
            got = ask_socket(sock, b"When does water boil?\n")
        except OSError as e:
            findings.append(f"no answer after: {after} ({e})")
            return False
        if not got.strip() or b"<timeout>" in got:
            findings.append(f"no answer after: {after}")
            return False
        return True

    if not alive("starting"):
        print(open(tmp / "service.log").read())
        sys.exit("the service did not start")
    attacks = [
        ("bytes that are not UTF-8 on the socket", lambda: ask_socket(sock, b"\xff\xfe\xc3(\x80 boil?\n", 5)),
        ("a NUL byte on the socket", lambda: ask_socket(sock, b"wa\x00ter\n", 5)),
        ("a 1 MB line", lambda: ask_socket(sock, b"a" * 1_000_000 + b"\n", 30)),
        ("a line with no end, then hanging up", lambda: ask_socket(sock, b"no newline here", 1)),
        ("connections that never send", lambda: [socket.socket(socket.AF_UNIX).connect(str(sock)) for _ in range(20)]),
        ("50 connections at once", lambda: [ask_socket(sock, b"hi\n", 20) for _ in range(50)]),
    ]
    for name, attack in attacks:
        try:
            attack()
        except OSError:
            pass
        alive(name)
    # requests with nothing in them, and with characters programs get wrong (decision 254)
    rng, odd = random.Random(5), [chr(c) for c in (0x130, 0xDF, 0x149, 0x345, 0x200D, 0xFEFF, 0x1F468, 0, 0x7F, 0x2028, 11, 13)]
    odd += ["{", "\\ud800", "<tool_call>", "<|im_end|>", "%", "=", "-1", "9" * 20, "//", "..", '"', " ", "\t", ":", "water", "boil"]
    starts = ["", "complete:", "complete: ", "complete:complete:", "agent:", "agent: ", "picture: ", "READ ", "WRITE ", "SEND "]
    for i in range(300):
        q = starts[i % len(starts)] + "".join(rng.choice(odd) for _ in range(rng.choice([0, 1, 2, 5, 40]) if i >= len(starts) else 0))
        try:
            got = ask_socket(sock, q.encode() + b"\n", 20)
        except OSError:
            got = b""
        if proc.poll() is not None or b"<timeout>" in got:
            alive(f"the request {q[:60]!r}")
            break
    many = tmp / "hold"      # one app holding more connections than a process may have files
    many.write_text("import resource, socket, sys, time\nresource.setrlimit(resource.RLIMIT_NOFILE, (4096, 4096))\nheld = []\n"
                    "end = time.time() + 6\nwhile time.time() < end:\n    s = socket.socket(socket.AF_UNIX); s.setblocking(False)\n"
                    "    try: s.connect(sys.argv[1]); held.append(s)\n    except OSError: s.close(); time.sleep(0.005)\n"
                    "    if len(held) > 3000: held = held[1500:]\n")
    subprocess.run([sys.executable, str(many), str(sock)])
    alive("thousands of connections held open")
    # the folders earlier versions had, planted by an app where the service would look
    for sub in ("ask", "answers"):
        (folder / sub).mkdir(exist_ok=True)
    # files that are not UTF-8
    (folder / "ask" / "bad.txt").write_bytes(b"\xff\xfe broken \xc3")
    time.sleep(1.0)
    alive("an ask file that is not UTF-8")
    # an answers file planted as a link to a file outside the folder
    victim = tmp / "victim.txt"
    victim.write_text("precious\n")
    os.symlink(victim, folder / "answers" / "q.txt")
    (folder / "ask" / "q.txt").write_text("When does water boil?\n")
    time.sleep(1.5)
    if victim.read_text() != "precious\n":
        findings.append("the service wrote through a symbolic link planted in answers/ (it can be made "
                        "to overwrite any file it may write)")
    alive("a link planted in answers/")
    # an ask file that is a link to a secret
    secret = tmp / "secret.txt"
    secret.write_text("the owner's secret: 4242\n")
    os.symlink(secret, folder / "ask" / "s.txt")
    time.sleep(1.5)
    answered = folder / "answers" / "s.txt"
    if answered.exists() and not answered.is_symlink():
        findings.append("the service read a symbolic link in ask/ that points outside its folder "
                        "(an app can make it read any file it may read)")
    alive("a link planted in ask/")
    if any((folder / "answers" / n).exists() and not (folder / "answers" / n).is_symlink() for n in ("bad.txt", "q.txt", "s.txt")):
        findings.append("the service answered a file (nobody knows which app left it)")
    proc.terminate()
    proc.wait()
    for f in findings:
        print("FINDING:", f)
    print(f"{len(attacks) + 4} attacks on the AI service, {len(findings)} findings")
    sys.exit(1 if findings else 0)

if __name__ == "__main__":
    main()
