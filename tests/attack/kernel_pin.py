#!/usr/bin/env python3
"""Attack lab: the pinned kernel (tools/get_kernel.sh, aios/image/kernel.pin; decision 191)
and where Secure Boot keys may be made (tools/make_secure_keys.sh; decision 192).

A copy of the tool is given a pin of ours and a "download" of ours. The right package gives
the right kernel, once; another package, a changed kernel in a package with the pinned
name, a changed file left in the folder, a machine without a pin or a broken line must
give no kernel at all. Keys are never made inside a git repository nor written over.

    python3 tests/attack/kernel_pin.py          (needs dpkg-deb and curl)
"""
import hashlib, os, pathlib, platform, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def main():
    failures = []

    def check(what, ok, got=""):
        print(("ok      " if ok else "FAILED  ") + what + ("" if ok else f"   {got!r}"))
        if not ok:
            failures.append(what)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / "tools").mkdir()
        (t / "aios" / "image").mkdir(parents=True)
        shutil.copy(ROOT / "tools" / "get_kernel.sh", t / "tools")

        def package(name, kernel):
            d = t / name
            (d / "DEBIAN").mkdir(parents=True)
            (d / "boot").mkdir()
            (d / "DEBIAN" / "control").write_text("Package: k\nVersion: 1\nArchitecture: all\nMaintainer: x\nDescription: x\n")
            (d / "boot" / "vmlinuz-9.9.9-test").write_bytes(kernel)
            subprocess.run(["dpkg-deb", "--root-owner-group", "-b", str(d), str(t / f"{name}.deb")], check=True, capture_output=True)
            return t / f"{name}.deb", sha(d / "boot" / "vmlinuz-9.9.9-test")
        good, good_kernel = package("good", b"kernel" * 1000)
        evil, _ = package("evil", b"kernel" * 999 + b"kernal")
        out = t / "out"

        def get(line, fresh=True):
            (t / "aios" / "image" / "kernel.pin").write_text("# a comment\n" + line + "\n")
            if fresh:
                shutil.rmtree(out, ignore_errors=True)
            r = subprocess.run(["sh", str(t / "tools" / "get_kernel.sh"), str(out)], capture_output=True, text=True)
            return r.returncode, r.stdout.strip(), r.stderr
        m = platform.machine()
        pin = lambda k=good_kernel, d=sha(good), u=good, mm=m: f"{mm} 9.9.9-test {k} {d} file://{u}"
        c, path, err = get(pin())
        check("the pinned kernel is fetched", c == 0 and path == str(out / "vmlinuz-9.9.9-test") and sha(pathlib.Path(path)) == good_kernel, err)
        check("nothing else is left behind", os.listdir(out) == ["vmlinuz-9.9.9-test"], os.listdir(out))
        c, path, err = get(pin(u=t / "gone.deb"), fresh=False)
        check("a second time it is not fetched again", c == 0 and path == str(out / "vmlinuz-9.9.9-test"), err)
        (out / "vmlinuz-9.9.9-test").write_bytes(b"changed")
        c, path, err = get(pin(), fresh=False)
        check("a changed file in the folder is replaced by the right one", c == 0 and sha(pathlib.Path(path)) == good_kernel, err)
        for what, line in {"another package": pin(u=evil), "a package with another kernel": pin(d=sha(evil), u=evil),
                           "no line for this machine": pin(mm="m68k"), "a line without its SHA-256s": f"{m} 9.9.9-test file://{good}",
                           "nothing to fetch": pin(u=t / "gone.deb")}.items():
            c, path, err = get(line)
            left = [f for f in os.listdir(out)] if out.exists() else []
            check(f"{what}: no kernel", c != 0 and path == "" and left == [], (c, path, left))
        real = [l.split() for l in (ROOT / "aios" / "image" / "kernel.pin").read_text().splitlines() if l and l[0] != "#"]
        check("the repository's own pins are whole", {r[0] for r in real} == {"x86_64", "aarch64"} and all(
            len(r) == 5 and len(r[2]) == len(r[3]) == 64 and r[4].startswith("https://") for r in real), real)
        # keys
        if shutil.which("cert-to-efi-sig-list") and shutil.which("sign-efi-sig-list"):
            keys = lambda d: subprocess.run(["sh", str(ROOT / "tools" / "make_secure_keys.sh"), str(d)], capture_output=True, text=True)
            repo = t / "repo"
            (repo / ".git").mkdir(parents=True)
            r = keys(repo / "a" / "b")
            check("no keys inside a git repository", r.returncode != 0 and not list(repo.rglob("*.key")), r.stderr)
            r = keys(t / "k")
            files = {f.name: f.stat().st_mode & 0o777 for f in (t / "k").iterdir()}
            check("keys readable by the owner alone", r.returncode == 0 and len(files) == 16 and all(v == 0o600 for v in files.values()), files)
            before = sha(t / "k" / "db.key")
            r = keys(t / "k")
            check("keys are never written over", r.returncode != 0 and sha(t / "k" / "db.key") == before, r.stderr)
        else:
            print("note: no efitools here, so the key tool was not checked")
    print(f"{len(failures)} findings")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
