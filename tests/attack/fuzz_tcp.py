#!/usr/bin/env python3
"""Attack lab: TCP sockets reach only this machine and the owner's own network (decision 131).

Every address that is not tcp:HOST:PORT with HOST an IPv4 address in 127/8, 10/8,
172.16/12 or 192.168/16 and PORT 1-65535 must be refused by listen() and connect() with
the same message in the interpreter and `nunnc run`, before any connection is tried:
public addresses, names (which would need a DNS lookup), IPv6, odd spellings that some
parsers read as other addresses (octal, hex, short forms, leading zeros, spaces, signs),
ports out of range. Allowed ones that nothing listens at must fail only with
"nothing is listening".

    python3 tests/attack/fuzz_tcp.py
"""
import pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"

REFUSED = ["tcp:8.8.8.8:53", "tcp:1.1.1.1:443", "tcp:172.32.0.1:80", "tcp:172.15.255.255:80", "tcp:192.169.0.1:80",
           "tcp:11.0.0.1:80", "tcp:0.0.0.0:80", "tcp:255.255.255.255:80", "tcp:169.254.1.1:80", "tcp:100.64.0.1:80",
           "tcp:localhost:80", "tcp:example.com:80", "tcp:[::1]:80", "tcp:::1:80", "tcp:0177.0.0.1:80",
           "tcp:0x7f.0.0.1:80", "tcp:127.1:80", "tcp:2130706433:80", "tcp:127.0.0.1", "tcp:127.0.0.1:",
           "tcp:127.0.0.1:0", "tcp:127.0.0.1:65536", "tcp:127.0.0.1:-1", "tcp:127.0.0.1:+80", "tcp: 127.0.0.1:80",
           "tcp:127.0.0.1 :80", "tcp:127.0.0.256:80", "tcp:1270.0.0.1:80", "tcp:127.0.0.1:080000", "tcp:",
           "tcp:127..0.1:80", "tcp:127.0.0.1:80:80", "tcp:10.0.0.1:99999", "tcp:192.168.1.1:8a",
           # leading zeros, which the C library reads as octal (010.010.010.010 is 8.8.8.8),
           # and digits that are not ASCII (found by the review of 18 Dec 2026)
           "tcp:010.010.010.010:53", "tcp:172.016.0.1:80", "tcp:10.0.0.08:80", "tcp:127.0.0.010:80",
           "tcp:10.0.0.1:080", "tcp:10.0.0.1:00080", "tcp:\uff11\uff12\uff17.0.0.1:80", "tcp:\u0661\u0660.0.0.1:80",
           "tcp:127.0.0.1:\u00b2", "tcp:127.0.0.\u0661:80"]
UNREACHED = ["tcp:127.0.0.1:1", "tcp:127.255.255.254:9", "tcp:10.0.0.0:9"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def main():
    findings = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for i, addr in enumerate(REFUSED + UNREACHED):
            for fn in ("connect", "listen"):
                if addr in UNREACHED and fn == "listen":
                    continue
                prog = tmp / f"t{i}{fn}.nn"
                prog.write_text(f'let s = {fn}("{addr}")\nprint("opened")\n', encoding="utf-8")
                outs = [run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)]),
                        run([str(NUNNC), "run", str(prog)])]
                texts = [o.stdout + o.stderr for o in outs]
                want = "is not an address on this machine" if addr in REFUSED else "nothing is listening"
                ok = all(want in t and "opened" not in t for t in texts) and texts[0] == texts[1]
                if not ok:
                    findings += 1
                    print(f"FOUND: {fn}({addr!r}):\n  interpreter: {texts[0][-200:]!r}\n  nunnc run: {texts[1][-200:]!r}")
    print(f"tcp addresses: {len(REFUSED)} refused, {len(UNREACHED)} allowed but unreached, 2 ways of running Nunn: "
          f"{findings} findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
