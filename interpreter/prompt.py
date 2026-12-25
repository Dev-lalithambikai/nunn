"""The Nunn prompt: `python3 interpreter/nunn.py` without a file. It runs each line as it is
typed and shows its value; a line that is not finished (an open bracket or block, `let x =`)
goes on on the next one. Arrow keys bring back earlier lines, in later sessions too
(~/.nunn_history), and Tab finishes a name. docs/tools.md describes it.

It is in Python because a Nunn program cannot read what is typed (decision 173)."""
import ctypes, os, sys, threading

HELP = """  Type any Nunn: 2 + 3, let x = 5 km, x to m, fn f(n) { return n * 2 }, import shapes.area
  A line that is not finished goes on on the next one; two empty lines end it.
  The same name can be declared again. Files and imports are found from this folder.
  :v         the variables, with their values
  :s FILE    save the lines that worked so far as a program
  :h         this help
  exit       leave (Ctrl-D too); Ctrl-C stops what is running"""
DECLARES = {"decl": 2, "fn": 2, "task": 2, "record": 2, "import": 3}   # where a statement has its name

class Prompt:
    def __init__(self, N):
        self.N = N
        self.interp = N.Interpreter()
        self.interp.root = N.SOCKET_ROOT[0] = os.getcwd()
        if N.M is not None: N.M.ROOT = os.getcwd()
        self.lines = []          # every line typed, so that a mistake can show its own
        self.good = []           # the entries that worked, for :s

    def unfinished(self, text):
        """Is there more to come after this text?"""
        try:
            toks = self.N.lex(text)
            self.N.Parser(toks).program()
            return False
        except self.N.NunnError as err:
            # the parser met the end where it wanted more, or a bracket is still open
            if err.msg.endswith("found the end of the program"): return True
            if "missing its closing quote" in err.msg or "recognise the character" in err.msg: return False
            ops = [t.val for t in toks if t.kind == "op"]
            return sum(ops.count(b) for b in "([{") > sum(ops.count(b) for b in ")]}")

    def run(self, text):
        """Runs one entry, whose lines are the last ones of self.lines."""
        N, interp = self.N, self.interp
        before = len(self.lines) - text.count("\n")
        top, replaced = interp.globals, {}
        result = None
        try:
            for st in N.Parser(N.lex("\n" * before + text)).program():
                name = st[DECLARES[st[0]]] if st[0] in DECLARES else None
                if name in top.vars:      # declared again: the new one takes its place
                    replaced[name] = (top.vars.pop(name), top.mut.get(name), top.types.pop(name, None))
                if st[0] == "import": interp.modules.clear()       # the file may have changed
                result = interp.exec(st, top)
            if result is not None: print(N.show_inner(result))
            self.good.append(text)
        except N.NunnError as err:
            print(err.pretty(self.lines))
        except RecursionError:
            print("Error: a function called itself too many times\n  Hint: check that the recursion has a stopping case")
        except KeyboardInterrupt:
            print("stopped")
        finally:
            interp.regions.clear(); interp.loading.clear()
            for name, (value, mutable, kind) in replaced.items():
                if name not in top.vars:
                    top.vars[name], top.mut[name] = value, mutable
                    if kind is not None: top.types[name] = kind
            sys.stdout.flush()

    def stoppable(self, text):
        """run() on a thread with room for deep code; Ctrl-C ends it, not the prompt."""
        def work():
            if self.N.T.np is not None: self.N.T.np.seterr(all="ignore")
            self.run(text)
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        while worker.is_alive():
            try: worker.join()
            except KeyboardInterrupt:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(worker.ident), ctypes.py_object(KeyboardInterrupt))

    def command(self, line):
        word, _, rest = line.strip().partition(" ")
        if word == ":h": print(HELP)
        elif word == ":v":
            for k, v in self.interp.globals.vars.items():
                if not callable(v) and not isinstance(v, (self.N.Function, self.N.RecordType, self.N.Module)):
                    shown = self.N.show_inner(v)
                    print(f"  {k} = {shown if len(shown) <= 160 else shown[:160] + '...'}")
        elif word == ":s" and rest.strip():
            path = rest.strip()
            if os.path.exists(path): print(f"  {path} is there already: choose another name"); return
            try:
                with open(path, "w", encoding="utf-8") as fh: fh.write("".join(self.good))
                print(f"  {len(self.good)} entries saved in {path}")
            except OSError as err: print(f"  could not write {path} ({err.strerror})")
        else: print("  :v, :s FILE and :h are the commands here")

    def names(self, start, k):
        """Tab: the k-th name that begins with start."""
        import re
        owner, dot, last = start.rpartition(".")
        if dot:
            m = self.interp.globals.vars.get(owner)
            found = [f"{owner}.{n}" for n in getattr(getattr(m, "env", None), "vars", ()) if not n.startswith("_")] if isinstance(m, self.N.Module) else []
            if isinstance(m, self.N.Record): found = [f"{owner}.{n}" for n in m.fields]
        else: found = list(self.interp.globals.all_names()) + sorted(self.N.KEYWORDS)
        found = sorted(set(n for n in found if n.startswith(start)))
        return found[k] if k < len(found) else None

def history():
    """Arrow keys and earlier lines, where Python has readline (not on Windows)."""
    try: import readline
    except ImportError: return None
    path = os.path.join(os.path.expanduser("~"), ".nunn_history")
    try: readline.read_history_file(path)
    except OSError: pass
    readline.set_history_length(2000)
    def save():
        try:
            readline.write_history_file(path)
            os.chmod(path, 0o600)
        except OSError: pass
    import atexit
    atexit.register(save)
    return readline

def main(N):
    print("Nunn v0.1  -  type code; :h for help, exit to leave")
    p = Prompt(N)
    line_editor = history() if sys.stdin.isatty() else None
    if line_editor:
        line_editor.set_completer(p.names)
        line_editor.set_completer_delims(" \t\n()[]{}+-*/%^=<>,:·²³√∑")
        # Python is built with one of two libraries for this, which are told in different words
        line_editor.parse_and_bind("bind ^I rl_complete" if "libedit" in (line_editor.__doc__ or "") else "tab: complete")
    entry = ""
    while True:
        try: line = input("...   " if entry else "nunn> ")
        except EOFError:
            print()
            if entry: p.stoppable(entry)
            return
        except KeyboardInterrupt:      # forget the line being typed
            print(); entry = ""
            continue
        if not entry:
            if line.strip() == "exit": return
            if not line.strip(): continue
            if line.strip().startswith(":"): p.command(line); continue
        p.lines.append(line)
        entry += line + "\n"
        if p.unfinished(entry) and not entry.endswith("\n\n\n"): continue
        p.stoppable(entry)
        entry = ""
