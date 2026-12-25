#!/usr/bin/env python3
"""Packs nunnc, built already, as what a user installs (docs/install.md):

    python3 tools/make_package.py linux-x86-64 OUT [folder with nunnc]

writes OUT/nunn-linux-x86-64.tar.gz (a .zip for windows-*) and its SHA-256 line in
OUT/nunn-linux-x86-64.sha256. In it: nunnc, the same program as nunn (which runs a program:
nunn hello.nn), the library `nunnc build` links (Linux only), the examples, Nunn's own
library (lib/), the tools for programmers (nunn test, nunn fmt), the VS Code extension and the installer.
"""
import hashlib, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
# examples, Nunn's own library, tools and extension; the parts of the compiler in Nunn that the tools import
FOLDERS = ["examples", "lib", "devtools", "editor/vscode"] + [f"selfhost/{m}.nn" for m in (
    "lexer", "parser", "checker", "habits", "similar", "packages")]

def main():
    name, out = sys.argv[1], pathlib.Path(sys.argv[2])
    built = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "compiler" / "target" / "release"
    windows = name.startswith("windows")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        top = pathlib.Path(tmp) / "nunn"
        top.mkdir()
        if windows:
            for exe in ("nunnc.exe", "nunn.exe"):   # (links need a right most Windows users lack)
                shutil.copy2(built / "nunnc.exe", top / exe)
            extra = ["tools/install.ps1", "tools/install.cmd", "tools/uninstall.cmd"]
        else:
            shutil.copy2(built / "nunnc", top)
            subprocess.run(["strip", top / "nunnc"], check=True)
            (top / "nunn").symlink_to("nunnc")
            if name.startswith("linux"):
                shutil.copy2(built / "libnunn_rt.a", top)
                subprocess.run(["strip", "-g", top / "libnunn_rt.a"], check=True)
            extra = ["tools/install.sh"]
        for f in extra + ["docs/install.md", "docs/guide.md", "docs/tools.md", "docs/library.md"]:
            shutil.copy2(ROOT / f, top)
        for f in subprocess.run(["git", "-C", ROOT, "ls-files", *FOLDERS], check=True, capture_output=True,
                                text=True).stdout.split("\n"):
            if f:
                (top / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, top / f)
        pack = pathlib.Path(shutil.make_archive(str(out / f"nunn-{name}"), "zip" if windows else "gztar", tmp, "nunn"))
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    (out / f"nunn-{name}.sha256").write_bytes(f"{digest}  {pack.name}\n".encode())
    print(f"{pack} {pack.stat().st_size} bytes\nSHA-256 {digest}")

if __name__ == "__main__":
    main()
