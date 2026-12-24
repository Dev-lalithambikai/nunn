#!/usr/bin/env python3
"""The Nunn prompt (interpreter/prompt.py): a whole session to the letter through a pipe, and
on a terminal the keys: history, also from the session before, Tab and Ctrl-C.

    python3 tests/check_prompt.py"""
import os, pathlib, re, select, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]

# what is typed after each prompt, and what comes back
SESSION = [
    ("2 + 3 * 4", "14\n"),
    ('"ab" + "cd"', '"abcd"\n'),
    ("let x = 5 km", ""),
    ("x to m", "5000 m\n"),
    ("let x = 6", ""),                         # declared again
    ("let x = 1 / 0", "Error on line 6: division by zero\n    6 | let x = 1 / 0\n  Hint: check the divisor is not 0 before dividing\n"),
    ("x", "6\n"),                              # and still there after a mistake
    ("fn f(n) {\n    if n < 2 { return n }\n\n    return f(n - 1) + f(n - 2)\n}", ""),
    ("f(20)", "6765\n"),
    ("print(f(3),\n      f(4))", "2 3\n"),
    ("let total =\n  1 + 2", ""),
    ("total +", None),
    ("1", "4\n"),
    ('print("{")', "{\n"),
    ('let s = "never closed', "Error on line 21: text is missing its closing quote\n    21 | let s = \"never closed\n  Hint: end the text with \"\n"),
    ("fn g(a) { return a + b }", ""),
    ("g(1)", "Error on line 22: 'b' has not been declared\n    22 | fn g(a) { return a + b }\n  Hint: declare it first: let b = ...\n"),
    ("def f(x)", "Error on line 24: 'def' has not been declared\n    24 | def f(x)\n  Hint: write functions as fn name(a, b) { ... }\n"),
    ("let xs = [1, 2\n\n", "Error on line 28: expected ',' but found the end of the program\n  Hint: separate list items with commas, or close the [ from line 25\n"),
    ("import area", ""),
    ("area.square(3)", "9\n"),
    ("var m = {\"a\": 1}", ""),
    (":v", "  x = 6\n  total = 3\n  m = {\"a\": 1}\n"),
    ("fn deep(n) { return deep(n) }\ndeep(1)", None),
    (":s work.nn", "  17 entries saved in work.nn\n"),
    (":s work.nn", "  work.nn is there already: choose another name\n"),
    (":x", "  :v, :s FILE and :h are the commands here\n"),
    ("exit", ""),
]

def main():
    bad = 0
    def check(what, got, want):
        nonlocal bad
        if got != want: bad += 1
        print("ok  " if got == want else "FAIL", what, "" if got == want else f"\n--- got\n{got}\n--- wanted\n{want}")
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "area.nn").write_text("fn square(a) { return a² }\n")
        r = subprocess.run(NUNN, input="\n".join(t for t, _ in SESSION) + "\n", capture_output=True, text=True, cwd=tmp, timeout=120)
        answers = re.split(r"nunn> ", r.stdout)[1:]
        check("nothing on standard error", r.stderr, "")
        k = 0
        for typed, want in SESSION:
            if want is None:      # more prompts than one, or a long answer
                if typed.startswith("fn deep"):
                    check("a function without an end", answers[k + 1].startswith("Error"), True); k += 2
                continue
            check(typed.replace("\n", " / "), answers[k].replace("...   ", "") if k < len(answers) else None, want)
            k += 1
        saved = subprocess.run(NUNN + ["work.nn"], capture_output=True, text=True, cwd=tmp)
        check("what was saved runs until a name is declared twice", saved.stderr.split("\n")[0], "Error on line 5: 'x' is already declared here")
        r = subprocess.run(NUNN, input="let a = [1,\n2]\na", capture_output=True, text=True, cwd=tmp, timeout=60)
        check("the end of the input ends it", r.stdout.split("nunn> ")[-2:], ["[1, 2]\n", "\n"])
        keys(check, tmp)
    print(f"{bad} wrong" if bad else "all right")
    sys.exit(1 if bad else 0)

def keys(check, tmp):
    try:
        import pty, readline
    except ImportError:
        print("no terminal or readline here: the keys were not checked"); return
    env = {**os.environ, "HOME": tmp, "TERM": "dumb"}
    def session(*typed):
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(tmp); os.execvpe(NUNN[0], NUNN, env)
        out = b""
        def until(what, limit=20):
            nonlocal out
            end = time.time() + limit
            start = len(out)
            while what not in out[start:] and time.time() < end:
                if not select.select([fd], [], [], 0.2)[0]: continue
                try: out += os.read(fd, 4096)
                except OSError: return
        until(b"nunn> ")
        for keys_, wait in typed:
            time.sleep(0.5)      # the prompt is on the screen a moment before the keys are read
            os.write(fd, keys_.encode())
            if wait == "pause": time.sleep(1.5)
            else: until(wait.encode())
        os.write(fd, b"exit\r"); until(b"never", 1); os.waitpid(pid, 0)
        return out.decode()
    out = session(("40 + 2\r", "42\r\nnunn> "), ("\x1b[A\r", "42\r\nnunn> "), ("let counted = 5\r", "nunn> "), ("coun\t + 1\r", "6\r\nnunn> "))
    check("arrow up", out.count("42\r\n"), 2)
    check("Tab finishes a name", "6\r\n" in out, True)
    out = session(("\x1b[A\x1b[A\x1b[A\x1b[A\r", "42\r\nnunn> "))
    check("the lines of the session before", "42\r\n" in out, True)
    check("the history is the owner's alone", oct((pathlib.Path(tmp) / ".nunn_history").stat().st_mode & 0o777), "0o600")
    out = session(("while true { }\r", "pause"), ("\x03", "nunn> "), ("6 * 7\r", "42\r\nnunn> "), ("1 + ", "+ "), ("\x03", "\r\nnunn> "), ("5 * 5\r", "25\r\nnunn> "))
    check("Ctrl-C stops what runs, then the line being typed", ("stopped" in out, "42\r\n" in out, "25\r\n" in out), (True, True, True))

if __name__ == "__main__":
    main()
