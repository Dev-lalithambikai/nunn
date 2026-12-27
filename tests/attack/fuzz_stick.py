#!/usr/bin/env python3
"""Attack lab: the owner's files on the AIOS stick (aios/image/aios-keep and the part of
/init that brings them back; decisions 214 and 253), on a file system in memory that
stands in for the stick, without an emulator (tests/check_image.py keep starts the image).

  - Ctrl+C, or a stopped program, in the middle of aios-keep: the stick is read-only
    again and what was kept before is whole
  - files that do not all fit into memory at the next start: the owner is told, and
    aios-keep then refuses to put the few that did fit in the place of all of them
  - aios-report shows no serial number, address or question

Needs root (it mounts); otherwise it says so and passes.

    sudo python3 tests/attack/fuzz_stick.py
"""
import os, pathlib, re, signal, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
IMAGE = ROOT / "aios" / "image"


def main():
    if os.geteuid() != 0:
        print("fuzz_stick: needs root (it mounts file systems in memory); skipped")
        return 0
    failures = []

    def check(name, ok, got=None):
        print(("ok      " if ok else "FAILED  ") + name + ("" if ok else f"   got {got!r}"))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        stick, files, run = tmp / "stick", tmp / "files", tmp / "run"
        for d in (stick, files, run):
            d.mkdir()
        subprocess.run(["mount", "-t", "tmpfs", "-o", "ro,size=400m", "stick", str(stick)], check=True)
        subprocess.run(["mount", "-t", "tmpfs", "-o", "size=3m", "small", str(run)], check=True)
        env = dict(os.environ, AIOS_STICK=str(stick), AIOS_FILES=str(files), AIOS_PARTIAL=str(tmp / "partial"))
        keep = ["sh", str(IMAGE / "aios-keep")]

        def mode():
            return next(l.split()[3].split(",")[0] for l in open("/proc/mounts") if f" {stick} " in l)
        try:
            (files / "one.txt").write_text("my own words")
            r = subprocess.run(keep, env=env, capture_output=True, text=True)
            check("aios-keep keeps", r.returncode == 0 and (stick / "my-files" / "one.txt").read_text() == "my own words" and mode() == "ro",
                  (r.stdout, r.stderr, mode()))
            for i in range(200):
                (files / f"big{i}").write_bytes(b"x" * (1 << 20))
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                p = subprocess.Popen(keep, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                until = time.time() + 20
                while not (stick / "my-files.new").exists() and p.poll() is None and time.time() < until:
                    pass
                os.killpg(p.pid, sig)
                p.wait()
                check(f"stopped half way by {sig.name}: read-only again, the last copy whole",
                      p.returncode != 0 and mode() == "ro" and (stick / "my-files" / "one.txt").read_text() == "my own words", (p.returncode, mode()))
                subprocess.run(["mount", "-o", "remount,ro", str(stick)])

            # the next start, in a memory that holds less than what was kept
            r = subprocess.run(keep, env=env, capture_output=True, text=True)
            before = sorted(x.name for x in (stick / "my-files").iterdir())
            init = (IMAGE / "init").read_text()
            part = init[init.index("# the owner's files, if aios-keep"):init.index("aios-plan > ")]
            part = part.replace("/run/aios/stick", str(stick)).replace("/run/aios/partial", str(tmp / "partial")).replace("/root", str(run))
            r = subprocess.run(["sh", "-c", part], capture_output=True, text=True)
            check("files that do not fit into memory: the owner is told", "NOT ALL" in r.stdout and "are in" not in r.stdout, r.stdout + r.stderr[-300:])
            r = subprocess.run(keep, env=dict(env, AIOS_FILES=str(run / "files")), capture_output=True, text=True)
            check("the few that fit do not replace all of them", r.returncode != 0 and len(before) == 201 and mode() == "ro"
                  and sorted(x.name for x in (stick / "my-files").iterdir()) == before, (r.stdout, r.stderr, mode()))
        finally:
            subprocess.run(["umount", str(stick)])
            subprocess.run(["umount", str(run)])
        # aios-report: what it leaves out of the last errors
        text = (IMAGE / "aios-report").read_text()
        part = re.search(r"\| grep -vi serial.*?cut -c1-79", text, re.S).group()
        lines = ["usb 1-1: SerialNumber: 4C530001", "eth0: 00:1a:2b:3c:4d:5e down", "efi: 8be4df61-93ca-11d2-aa0d-00e098032b8c", "a harmless line"]
        r = subprocess.run(["sh", "-c", "cat " + part], input="\n".join(lines) + "\n", capture_output=True, text=True).stdout
        check("aios-report leaves out serial numbers, addresses and ids", "harmless" in r and not re.search(r"4C53|1a:2b|8be4df61", r), r)
        check("aios-report asks for no serial number or id", not re.search(r"product_serial|board_serial|chassis_serial|asset_tag|product_uuid|machine-id|/address\b", text))
    print(f"{len(failures)} findings" if failures else "0 findings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
