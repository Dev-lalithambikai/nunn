"""Watching a Nunn program run (decision 171), in the interpreter:

    python3 interpreter/nunn.py --trace program.nn [words]   every line it runs, and what changed
    python3 interpreter/nunn.py --debug program.nn [words]   stops at the first line and asks

Debugger is the interpreter with a look before each statement, so what a program does and
prints is exactly what it does without it. Only a task's latency limit is not kept: the
time spent at the prompt would count."""
import copy, os, sys

HELP = """  s or Enter   run this line; stop at the next one, inside a function too
  n            run this line; stop at the next one here, not inside the functions it calls
  o            run to the end of this function
  c            carry on until a line you marked with b
  b 12         stop at line 12 (b area.nn 12: in a module); b alone lists the lines
  d 12         do not stop at line 12 any more
  v            the variables here
  w            where we are: the functions being run
  l            the lines around this one
  p CODE       run some Nunn: p marks, p len(marks), p x = 5; CODE alone works too, unless
               it is one of these letters
  q            stop the program"""

def shorten(text, most=160):
    text = text.replace("\n", "\\n")
    return text if len(text) <= most else text[:most] + "..."

def statement_lines(body, out):
    """The lines on which a statement starts, in a parsed program."""
    for st in body:
        if isinstance(st, tuple) and st and isinstance(st[0], str):
            if st[0] in STATEMENTS: out.add(st[1])
            for part in st[2:]:
                if isinstance(part, list): statement_lines(part, out)
    return out
STATEMENTS = {"expr", "decl", "assign", "fn", "task", "record", "import", "return", "break", "continue", "if", "while", "for"}

def debugger(N, path, trace):
    """An interpreter that watches the program at path. N is the nunn module."""
    class Debugger(N.Interpreter):
        def __init__(self):
            super().__init__()
            self.files = {id(self.globals): os.path.abspath(path)}   # a file's top scope -> the file
            self.sources = {}
            self.frames = []           # [name of the function, line that called it, its file]
            self.stops = set()         # (file, line)
            self.mode, self.level = "trace" if trace else "step", 0
            self.busy = False          # running code typed at the prompt

        # ---- where a statement is
        def file_of(self, env):
            while env.parent is not self.base:
                env = env.parent
            if id(env) not in self.files:
                self.files[id(env)] = self.loading[-1]   # a module's first statement
            return self.files[id(env)]

        def lines(self, file):
            if file not in self.sources:
                with open(file, encoding="utf-8", newline="") as fh:
                    self.sources[file] = N.source_lines(fh.read())
            return self.sources[file]

        def shown(self, file, line):
            name = "" if file == os.path.abspath(path) else os.path.basename(file) + " "
            return f"{name}{line} | {self.lines(file)[line - 1].strip()}"

        # ---- variables
        def variables(self, env):
            """name -> text for the values in sight, the nearest scope first."""
            out = {}
            while env is not self.base:
                for k, v in env.vars.items():
                    if k not in out and not isinstance(v, (N.Function, N.RecordType, N.Module)) and not callable(v):
                        out[k] = shorten(N.show_inner(v))
                env = env.parent
            return out

        def changes(self, env):
            """Prints what is new or different since the last look from this scope."""
            now = self.variables(env)
            top = env
            before = {}
            while top is not self.base:
                before = {**getattr(top, "seen", {}), **before}
                top = top.parent
            for k, v in now.items():
                if before.get(k) != v: print(f"        {k} = {v}")
            top = env
            while top is not self.base:
                top.seen = {k: now[k] for k in top.vars if k in now}
                top = top.parent

        # ---- running
        def run(self, prog):
            self.known = statement_lines(prog, set())
            result = super().run(prog)
            if self.mode == "trace": self.changes(self.globals)
            return result

        def exec(self, st, env):
            if self.busy: return super().exec(st, env)
            file, line = self.file_of(env), st[1]
            if self.mode == "trace":
                self.changes(env)
                print(f"{'  ' * len(self.frames)}{self.shown(file, line)}", flush=True)
            elif (self.mode == "step" or self.mode == "next" and len(self.frames) <= self.level
                    or (file, line) in self.stops):
                self.changes(env)
                self.ask(env, file, line)
            try:
                return super().exec(st, env)
            except N.NunnError as err:
                if self.mode not in ("trace", "off") and not getattr(err, "looked_at", False):
                    err.looked_at = True
                    print(f"a mistake stops the program here: {err.msg}")
                    self.ask(env, file, line)
                raise

        def _call_function(self, f, args, line):
            self.frames.append((f.name, line))
            try: return super()._call_function(f, args, line)
            finally: self.frames.pop()

        def call_task(self, t, args, line):
            t = copy.copy(t)
            t.contracts = {k: v for k, v in t.contracts.items() if k != "latency"}
            return super().call_task(t, args, line)

        # ---- the prompt
        def ask(self, env, file, line):
            print(f"-> {self.shown(file, line)}")
            while True:
                print("debug> ", end="", flush=True)
                typed = sys.stdin.readline()
                if not typed:              # no more to read: let the program finish
                    print(); self.mode = "off"; self.stops.clear(); return
                word, _, rest = typed.strip().partition(" ")
                rest = rest.strip()
                if word in ("", "s") and not rest:
                    self.mode = "step"; return
                if word in ("n", "o") and not rest:
                    self.mode, self.level = "next", len(self.frames) - (word == "o"); return
                if word == "c" and not rest:
                    self.mode = "go"; return
                if word == "q" and not rest: raise SystemExit(0)
                if word == "h" and not rest: print(HELP)
                elif word == "b" and not rest:
                    for f, n in sorted(self.stops): print("  " + self.shown(f, n))
                elif word in ("b", "d") and rest and rest.split()[-1].isdigit(): self.mark(word, rest.split(), file)
                elif word == "v" and not rest:
                    for k, v in self.variables(env).items(): print(f"  {k} = {v}")
                elif word == "w" and not rest:
                    for name, at in self.frames: print(f"  {name}(), called on line {at}")
                    print(f"  {self.shown(file, line)}")
                elif word == "l" and not rest:
                    lines = self.lines(file)
                    for n in range(max(1, line - 4), min(len(lines), line + 4) + 1):
                        print(f"{'->' if n == line else '  '} {n} | {lines[n - 1]}")
                else:
                    self.type_code(rest if word == "p" else typed.strip(), env)

        def mark(self, word, where, file):
            line = int(where[-1])
            if len(where) > 1:             # b area.nn 12
                known = [f for f in self.files.values() if os.path.basename(f) == where[0]]
                if not known:
                    print(f"  no file {where[0]} has been read yet"); return
                file = known[-1]
            if not 1 <= line <= len(self.lines(file)):
                print(f"  there is no line {line}"); return
            if word == "d":
                self.stops.discard((file, line)); return
            if file == os.path.abspath(path) and line not in self.known:
                later = [n for n in self.known if n > line]
                if not later:
                    print(f"  nothing runs on line {line} or after it"); return
                print(f"  nothing starts on line {line}: stopping at the next line that runs")
                line = min(later)
            self.stops.add((file, line))
            print(f"  stops at {self.shown(file, line)}")

        def type_code(self, text, env):
            self.busy = True
            try:
                for st in N.Parser(N.lex(text)).program():
                    v = self.exec(st, env)
                    if v is not None: print(f"  {N.show_inner(v)}")
            except (N.NunnError, N.BreakSignal, N.ContinueSignal, RecursionError) as err:
                print(f"  {err.pretty([text]) if isinstance(err, N.NunnError) else 'this cannot be used here'}")
            finally:
                self.busy = False

    if not trace: print("Nunn debugger: Enter runs a line, v shows the variables, h lists the rest")
    return Debugger()
