#!/usr/bin/env python3
"""The installers (docs/install.md) as a user meets them, on Windows, Linux and macOS:

    python3 tests/check_install.py OUT PACKAGE     (made by tools/make_package.py, in OUT)

installs PACKAGE in a home folder of its own whose name has a space and Tamil in it, from a
web server on this machine, runs programs with it, sees a damaged package refused, and
removes it again. On Windows a program also prints Tamil in a real console window, and the
user's Path, the one thing outside that home, must end as it was."""
import functools, hashlib, http.server, json, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
WINDOWS = sys.platform == "win32"
bad = 0

def ok(what, good, more=""):
    global bad
    bad += not good
    print(("ok       " if good else "FAIL     ") + what + ("" if good else f"\n{more}"))

def run(cmd, env=None, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, encoding="utf-8", errors="replace",
                       env=env, timeout=300, stdin=subprocess.DEVNULL, **kw)
    return r.returncode, r.stdout + r.stderr

def user_path():
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, "Path")
    except FileNotFoundError:
        return "", winreg.REG_EXPAND_SZ

# runs in a new console window: the program writes to the screen, whose text is read back
SCREEN = r"""
import ctypes, subprocess, sys
from ctypes import wintypes
subprocess.run(sys.argv[2:])
k = ctypes.windll.kernel32
k.CreateFileW.restype = wintypes.HANDLE
h = wintypes.HANDLE(k.CreateFileW("CONOUT$", 0xC0000000, 3, None, 3, 0, None))
buf, n = ctypes.create_unicode_buffer(4000), wintypes.DWORD()
k.ReadConsoleOutputCharacterW(h, buf, 2000, wintypes._COORD(0, 0), ctypes.byref(n))
open(sys.argv[1], "w", encoding="utf-8").write(f"{k.GetConsoleOutputCP()}\n" + buf.value)
"""

def tools(nunn, nunnc, folder):
    """nunn test, nunn fmt and the language server VS Code starts, as installed (docs/tools.md)."""
    shapes = folder / "வடிவம் shapes"
    shapes.mkdir()
    (shapes / "area.nn").write_bytes(b"fn square(a) { return a*a }\r\n")   # as Notepad saves it
    (shapes / "area_test.nn").write_bytes(b"import area as a\r\nfn test_right() { a.square(3) == 9 }\r\nfn test_wrong() { a.square(3) == 8 }\r\n")
    said = "\n  ok    test_right\n  FAIL  test_wrong\n        line 3: fn test_wrong() { a.square(3) == 8 }\n          left:  9\n          right: 8\n\n1 passed, 1 failed\n"
    for where, word, name in [(folder, shapes.name, shapes.name + "/area_test.nn"), (shapes, ".", "area_test.nn"),
                              (folder, os.path.realpath(shapes / "area_test.nn"), shapes.name + "/area_test.nn")]:
        got = run([nunn, "test", word], cwd=where)
        ok(f"nunn test {word}", got[0] == 1 and got[1].startswith(name + said), got)
    got = run([nunn, "test", shapes, "--only", "right"])
    ok("nunn test --only right", got[0] == 0 and "1 passed, 0 failed" in got[1], got)
    got = run([nunn, "fmt", "--check", shapes.name], cwd=folder)
    ok("nunn fmt --check", got[0] == 1 and "2 to format" in got[1], got)
    got = run([nunn, "fmt", shapes.name], cwd=folder)
    ok("nunn fmt", got[0] == 0 and (shapes / "area.nn").read_bytes() == b"fn square(a) { return a * a }\n", got)
    ok("the tools leave no file behind", len(list(shapes.iterdir())) == 2, list(shapes.iterdir()))
    (folder / "test").write_bytes(b'print("mine")')
    got = run([nunn, "test"], cwd=folder)
    ok("a program of the user's called test comes first", got == (0, "mine\n"), got)
    (folder / "test").unlink()
    top = pathlib.Path(os.path.realpath(nunnc)).parent
    ok("the VS Code extension", (top / "editor" / "vscode" / "extension.js").exists() and (top / "tools.md").exists())
    with socket.create_server(("127.0.0.1", 0)) as listener:   # as extension.js does on Windows
        listener.settimeout(60)
        server = subprocess.Popen([str(nunnc), "run", str(top / "devtools" / "lsp.nn"), f"tcp:127.0.0.1:{listener.getsockname()[1]}"])
        try:
            c, _ = listener.accept()
            c.settimeout(60)
            text = "import dates\nlet x = 5 kg + 3 m\n"   # (it must find lib/ too, or it stops at line 1)
            for m in ({"id": 1, "method": "initialize", "params": {"processId": None, "rootUri": None, "capabilities": {}}},
                      {"method": "initialized", "params": {}},
                      {"method": "textDocument/didOpen", "params": {"textDocument": {"uri": (folder / "bad.nn").as_uri(), "version": 1, "languageId": "nunn", "text": text}}}):
                body = json.dumps({"jsonrpc": "2.0", **m}).encode()
                c.sendall(b"Content-Length: %d\r\n\r\n" % len(body) + body)
            heard = b""
            while b"cannot use '+' on mass and length" not in heard:
                more = c.recv(65536)
                if not more: break
                heard += more
            ok("the language server finds a mistake", b"cannot use '+' on mass and length" in heard, heard)
            c.close()
        except OSError as e:
            ok("the language server answers", False, e)
        finally:
            server.kill()
            server.wait()

def programs(nunn, nunnc, folder):
    """What a user does first, in a folder whose name has a space and Tamil in it."""
    folder.mkdir(parents=True)
    hello = folder / "வணக்கம் hello.nn"
    hello.write_bytes('print("வணக்கம்", args())\nwrite("out/நுண்.txt", "a\\nb")\nprint(read("out/நுண்.txt") == "a\\nb", files("out"), exists("out/."), exists("out/நுண்.txt/."))\n'.encode())
    got = run([nunn, hello, "two words", "நுண்"])
    ok("a program and its words, with spaces and Tamil",
       got == (0, 'வணக்கம் ["two words", "நுண்"]\ntrue ["நுண்.txt"] true false\n'), got)
    got = run([nunn, "வணக்கம் hello.nn"], cwd=folder)
    ok("from its own folder", got[0] == 0 and got[1].startswith("வணக்கம் []\n"), got)
    got = run([nunn, "helo.nn"], cwd=folder)
    ok("a name that is not there is explained", got[0] == 2 and "cannot read helo.nn" in got[1] and "shows the files here" in got[1], got)
    got = run([nunn, "--help"])
    ok("nunn --help", got[0] == 0 and "run it with:  nunn hello.nn" in got[1], got)
    (folder / "bad.nn").write_bytes(b"let x = 5 kg + 3 m\r\n")
    got = run([nunn, folder / "bad.nn"])
    ok("a mistake is explained", got[0] == 1 and "cannot use '+' on mass and length" in got[1], got)
    got = run([nunnc, "check", folder / "bad.nn"])
    ok("nunnc check finds it", got[0] == 1 and "cannot use '+' on mass and length" in got[1], got)
    (folder / "utf16.nn").write_bytes('print("hi")\r\n'.encode("utf-16"))
    got = run([nunn, folder / "utf16.nn"])
    ok("a file that is not UTF-8 is explained", got[0] == 2 and "Encoding: UTF-8" in got[1], got)
    (folder / "net.nn").write_bytes(b'''let s = listen("tcp:127.0.0.1:47831")
let c = connect("tcp:127.0.0.1:47831")
let d = accept(s)
print(send(c, "hello"), receive(d), len(random_bytes(32)), random_bytes(32) != random_bytes(32), peer(d))
close(c)
print(receive(d) == "")
''')
    got = run([nunn, folder / "net.nn"])
    ok("sockets on this machine, random numbers", got == (0, "true hello 32 true -1\ntrue\n"), got)
    # Nunn's own library (docs/library.md), found from the user's folder
    (folder / "lib.nn").write_bytes("""import dates
import csv
import statistics
import texts
import lists
import linear
import exact
print(dates.written(dates.add_days(dates.date(2026, 12, 25), 10)))
""".encode())
    got = run([nunn, folder / "lib.nn"])
    ok("import dates, csv, ... finds Nunn's own library", got == (0, "2027-01-04\n"), got)
    got = run([nunnc, "check", folder / "lib.nn"])
    ok("nunnc check finds it too", got[0] == 0, got)
    tools(nunn, nunnc, folder)
    if WINDOWS:
        (folder / "exe.nn").write_bytes(b'let r = execute(["C:/Windows/System32/cmd.exe", "/c", "echo hi& exit 3"])\nprint(r[0], trim(r[1]))\n')
        got = run([nunn, folder / "exe.nn"])
        ok("execute()", got == (0, "3 hi\n"), got)
        screen = folder / "screen.txt"
        subprocess.run([sys.executable, "-c", SCREEN, str(screen), str(nunn), str(hello)],
                       creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=60)
        text = screen.read_text(encoding="utf-8") if screen.exists() else ""
        ok("Tamil on a console screen (code page " + text.split("\n")[0] + ")",   # (newer consoles keep க் in one cell and give it back as U+FFFD)
           "வணக்கம்" in text or "வண\ufffdக\ufffd" in text, repr(text[:300]))
    if sys.platform == "linux":
        got = run([nunnc, "build", ROOT / "examples" / "hello.nn", "-o", folder / "hello"])
        ok("nunnc build", got == (0, "") and run([folder / "hello"]) == run([nunn, ROOT / "examples" / "hello.nn"]), got)
    else:
        got = run([nunnc, "build", hello])
        ok("nunnc build says it needs Linux", got[0] == 1 and "for Linux only" in got[1], got)

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out, pack = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
    tmp = pathlib.Path(tempfile.mkdtemp())
    home = tmp / "a home நுண்"
    site = tmp / "site"
    home.mkdir(); site.mkdir()
    shutil.copy2(out / pack, site)
    digest = hashlib.sha256((site / pack).read_bytes()).hexdigest()
    (site / "SHA256SUMS").write_bytes(f"{'0' * 64}  other.zip\n{digest}  {pack}\n".encode())
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict(os.environ, NUNN_URL=f"http://127.0.0.1:{server.server_port}")
    if WINDOWS:
        env.update(LOCALAPPDATA=str(home), TEMP=str(tmp), TMP=str(tmp))
        folder = home / "Programs" / "Nunn"
        bin, exe = folder, ".exe"
        path_before = user_path()
        # as the one line in docs/install.md does it
        text = str(ROOT / "tools" / "install.ps1").replace("'", "''")
        install = ["powershell", "-NoProfile", "-Command", f"[IO.File]::ReadAllText('{text}') | iex"]
        remove = ["cmd", "/c", str(folder / "uninstall.cmd")]
        from_file = lambda f: ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ROOT / "tools" / "install.ps1", "-From", f]
    else:
        env.update(HOME=str(home), SHELL="/bin/bash", PATH="/usr/bin:/bin:/usr/sbin")
        rc = home / (".bash_profile" if sys.platform == "darwin" else ".bashrc")
        rc.write_text("export MINE=1")   # (no newline at its end)
        folder = home / ".local" / "share" / "nunn"
        bin, exe = home / ".local" / "bin", ""
        install = ["sh", "-c", 'sh < "$0"', ROOT / "tools" / "install.sh"]
        remove = ["sh", folder / "install.sh", "--remove"]
        from_file = lambda f: ["sh", ROOT / "tools" / "install.sh", "--from", f]
    nunn, nunnc = bin / ("nunn" + exe), bin / ("nunnc" + exe)

    whole = (site / pack).read_bytes()
    (site / pack).write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
    got = run(install, env)
    ok("a damaged package is refused", got[0] != 0 and "is damaged or was changed" in got[1] and not folder.exists(), got)
    (site / pack).write_bytes(whole)
    got = run(install, env)
    ok("the one-line install", got[0] == 0 and "Nunn 0." in got[1] and nunn.exists(), got)
    print(got[1])
    got = run(install, env)
    ok("installing again replaces it", got[0] == 0 and nunn.exists(), got)
    if WINDOWS:
        ok("the user's Path has it, once", user_path()[0].split(";").count(str(folder)) == 1, user_path())
    else:
        ok("the shell's file has it, once", rc.read_text().count("Nunn's installer") == 1 and rc.read_text().startswith("export MINE=1\n"), rc.read_text())
        got = run(["bash", "-lc" if sys.platform == "darwin" else "-ic", "nunn --version; echo $MINE"], env)
        ok("a new shell finds nunn", "Nunn 0." in got[1] and "1\n" in got[1], got)
    got = run([nunn, folder / "examples" / "hello.nn"])
    ok("examples/hello.nn", got == (0, (ROOT / "tests" / "expected" / "hello.out").read_text(encoding="utf-8")), got)
    programs(nunn, nunnc, home / "my programs நுண்")
    got = run(remove, env)
    ok("removing it leaves nothing", got[0] == 0 and not folder.exists() and not nunn.exists() and not nunn.is_symlink(), got)
    if WINDOWS:
        ok("the user's Path is as it was", user_path()[0].strip(";") == path_before[0].strip(";"), (path_before, user_path()))
    else:
        ok("the shell's file is as it was", rc.read_text() == "export MINE=1\n", rc.read_text())
    env.pop("PSMODULEPATH", None)   # PowerShell 7's, on GitHub: above with it, from here without
    (site / "sub").mkdir()
    shutil.copy2(site / pack, site / "sub")
    got = run(from_file(site / "sub" / pack), env)
    ok("a file without its SHA-256 is refused", got[0] != 0 and "SHA256SUMS must be next to" in got[1], got)
    got = run(from_file(site / pack), env)
    ok("from a file", got[0] == 0 and nunn.exists(), got)
    run(remove, env)
    # an unpacked package installs itself
    shutil.unpack_archive(site / pack, tmp / "unpacked")
    inside = tmp / "unpacked" / "nunn"
    got = run(["cmd", "/c", inside / "install.cmd"] if WINDOWS else ["sh", inside / "install.sh"], env)
    ok("from an unpacked package", got[0] == 0 and nunn.exists() and run([nunn, "--version"])[0] == 0, got)
    run(remove, env)
    ok("and removed again", not folder.exists(), "")
    server.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"install: {bad} wrong")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
