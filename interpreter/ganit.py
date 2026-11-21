#!/usr/bin/env python3
"""
Ganit v0.1 - the first interpreter (bootstrap stage).

This is temporary scaffolding written in Python. Its job is to let us design
and test the language quickly. Later it is replaced by a real compiler, and
finally by a compiler written in Ganit itself (self-hosting).

Run a file:   python3 ganit.py program.gn
Interactive:  python3 ganit.py
"""
import difflib, math, sys
from units import UNITS, KINDS, ZERO, Quantity, UnitError, parse_unit_atoms, describe

# ============================================================ errors
class GanitError(Exception):
    def __init__(self, msg, line=None, hint=None):
        self.msg, self.line, self.hint = msg, line, hint
        super().__init__(msg)

    def pretty(self, src_lines=None):
        out = f"Error{f' on line {self.line}' if self.line else ''}: {self.msg}"
        if src_lines and self.line and 0 < self.line <= len(src_lines):
            out += f"\n    {self.line} | {src_lines[self.line - 1].strip()}"
        if self.hint:
            out += f"\n  Hint: {self.hint}"
        return out

# ============================================================ lexer
KEYWORDS = {"let", "var", "fn", "return", "if", "else", "while", "for", "in",
            "and", "or", "not", "true", "false", "none", "break", "continue"}
SYMBOLS = ["->", "..", "==", "!=", "<=", ">=", "**", "+", "-", "*", "/", "%", "^",
           "=", "<", ">", "(", ")", "[", "]", "{", "}", ",", ":", ".",
           "²", "³", "·", "√", "∑", "≤", "≥", "≠", "×", "÷"]
ALIASES = {"≤": "<=", "≥": ">=", "≠": "!=", "×": "*", "÷": "/", "**": "^"}

DIGITS = "0123456789"

class Tok:
    def __init__(self, kind, val, line, nl):
        self.kind, self.val, self.line, self.nl = kind, val, line, nl
    def __repr__(self):
        return f"{self.kind}:{self.val!r}"

def lex(src):
    toks, i, line, nl = [], 0, 1, True
    while i < len(src):
        c = src[i]
        if c == "\n":
            line += 1; nl = True; i += 1; continue
        if c in " \t\r":
            i += 1; continue
        if src.startswith("//", i):
            while i < len(src) and src[i] != "\n":
                i += 1
            continue
        if c in DIGITS:
            j = i
            while j < len(src) and (src[j] in DIGITS or src[j] == "_"):
                j += 1
            if j < len(src) - 1 and src[j] == "." and src[j + 1] in DIGITS:
                j += 1
                while j < len(src) and src[j] in DIGITS:
                    j += 1
                toks.append(Tok("num", float(src[i:j].replace("_", "")), line, nl))
            else:
                toks.append(Tok("num", int(src[i:j].replace("_", "")), line, nl))
            i, nl = j, False; continue
        if c == '"':
            j, buf = i + 1, []
            while j < len(src) and src[j] != '"':
                if src[j] == "\\" and j + 1 < len(src):
                    buf.append({"n": "\n", "t": "\t"}.get(src[j + 1], src[j + 1])); j += 2
                else:
                    if src[j] == "\n":
                        raise GanitError("text is missing its closing quote", line, 'end the text with "')
                    buf.append(src[j]); j += 1
            if j >= len(src):
                raise GanitError("text is missing its closing quote", line, 'end the text with "')
            toks.append(Tok("str", "".join(buf), line, nl)); i, nl = j + 1, False; continue
        if c.isalpha() or c == "_" or c in "πτ∞":
            j = i + 1
            while j < len(src) and (src[j].isalnum() or src[j] == "_") and src[j] not in "²³":
                j += 1
            word = src[i:j]
            toks.append(Tok("kw" if word in KEYWORDS else "id", word, line, nl))
            i, nl = j, False; continue
        for s in SYMBOLS:
            if src.startswith(s, i):
                toks.append(Tok("op", ALIASES.get(s, s), line, nl))
                i += len(s); nl = False; break
        else:
            raise GanitError(f"I don't recognise the character '{c}'", line)
    toks.append(Tok("eof", None, line, True))
    return toks

# ============================================================ parser -> tuples
# Each node is a tuple: (kind, line, ...fields)
class Parser:
    def __init__(self, toks):
        self.t, self.p = toks, 0

    def peek(self, k=0): return self.t[self.p + k]
    def at(self, val): return self.peek().val == val and self.peek().kind in ("op", "kw")
    def next(self):
        tok = self.t[self.p]; self.p += 1; return tok

    def expect(self, val, hint=None):
        tok = self.peek()
        if not self.at(val):
            found = "the end of the program" if tok.kind == "eof" else f"'{tok.val}'"
            raise GanitError(f"expected '{val}' but found {found}", tok.line, hint)
        return self.next()

    def ident(self, what="a name"):
        tok = self.peek()
        if tok.kind != "id":
            raise GanitError(f"expected {what} but found '{tok.val}'", tok.line)
        return self.next().val

    def program(self):
        body = []
        while self.peek().kind != "eof":
            body.append(self.statement())
        return body

    def block(self):
        self.expect("{", "blocks of code go inside { }")
        body = []
        while not self.at("}"):
            if self.peek().kind == "eof":
                raise GanitError("a block was opened with { but never closed", self.peek().line, "add a closing }")
            body.append(self.statement())
        self.next()
        return body

    def skip_type(self):
        # Types are written for clarity; v0.1 checks them only lightly.
        name = self.ident("a type")
        depth = 0
        if self.at("<"):
            while True:
                tok = self.next()
                if tok.val == "<": depth += 1
                elif tok.val == ">":
                    depth -= 1
                    if depth == 0: break
                elif tok.kind == "eof":
                    raise GanitError("type is missing its closing >", tok.line)
        return name

    def statement(self):
        tok = self.peek()
        line = tok.line
        if self.at("let") or self.at("var"):
            mut = self.next().val == "var"
            name = self.ident("a variable name")
            typ = None
            if self.at(":"):
                self.next(); typ = self.skip_type()
            self.expect("=", f"give {name} a value, e.g. let {name} = 0")
            return ("decl", line, name, self.expr(), mut, typ)
        if self.at("fn"):
            self.next()
            name = self.ident("a function name")
            self.expect("(")
            params = []
            while not self.at(")"):
                params.append(self.ident("a parameter name"))
                if self.at(":"):
                    self.next(); self.skip_type()
                if not self.at(")"):
                    self.expect(",", "separate parameters with commas")
            self.next()
            if self.at("->"):
                self.next(); self.skip_type()
            return ("fn", line, name, params, self.block())
        if self.at("return"):
            self.next()
            if self.at("}"):
                return ("return", line, None)
            return ("return", line, self.expr())
        if self.at("break"):
            self.next(); return ("break", line)
        if self.at("continue"):
            self.next(); return ("continue", line)
        if self.at("if"):
            return self.if_stmt()
        if self.at("while"):
            self.next(); cond = self.expr()
            return ("while", line, cond, self.block())
        if self.at("for"):
            self.next(); var = self.ident("a loop variable")
            self.expect("in", "write: for item in list { ... }")
            it = self.expr()
            return ("for", line, var, it, self.block())
        e = self.expr()
        if self.at("="):
            self.next()
            if e[0] not in ("name", "index"):
                raise GanitError("you can only assign to a variable or a list item", line)
            return ("assign", line, e, self.expr())
        return ("expr", line, e)

    def if_stmt(self):
        line = self.next().line
        cond = self.expr()
        then = self.block()
        other = None
        if self.at("else"):
            self.next()
            other = [self.if_stmt()] if self.at("if") else self.block()
        return ("if", line, cond, then, other)

    # ---- expressions (precedence climbing)
    def expr(self): return self.or_()

    def or_(self):
        e = self.and_()
        while self.at("or"):
            line = self.next().line; e = ("bin", line, "or", e, self.and_())
        return e

    def and_(self):
        e = self.not_()
        while self.at("and"):
            line = self.next().line; e = ("bin", line, "and", e, self.not_())
        return e

    def not_(self):
        if self.at("not"):
            line = self.next().line; return ("un", line, "not", self.not_())
        return self.cmp()

    def cmp(self):
        e = self.range_()
        while self.peek().kind == "op" and self.peek().val in ("==", "!=", "<", "<=", ">", ">="):
            tok = self.next(); e = ("bin", tok.line, tok.val, e, self.range_())
        return e

    def range_(self):
        e = self.add()
        if self.at(".."):
            line = self.next().line; e = ("range", line, e, self.add())
        tok = self.peek()
        if tok.kind == "id" and tok.val == "to" and not tok.nl:
            self.next()
            if not self.is_unit(self.peek()):
                raise GanitError(f"'{self.peek().val}' is not a unit I know", tok.line,
                                 "e.g. distance to km, speed to km/h")
            e = ("convert", tok.line, e, *parse_unit_atoms(self.unit_atoms()))
        return e

    # ---- units: 5 kg, 9.8 m/s², 3 km/h, 4 GB
    def is_unit(self, tok):
        return tok.kind == "id" and tok.val in UNITS

    def unit_atoms(self):
        atoms, op = [], "*"
        while True:
            name = self.next().val
            power = 1
            if self.at("²") or self.at("³"):
                power = 2 if self.next().val == "²" else 3
            elif self.at("^") and self.peek(1).kind == "num":
                self.next(); power = int(self.next().val)
            atoms.append((op, name, power))
            nxt = self.peek()
            if nxt.kind == "op" and nxt.val in ("/", "*", "·") and not nxt.nl and self.is_unit(self.peek(1)):
                op = "/" if self.next().val == "/" else "*"
                continue
            return atoms

    def add(self):
        e = self.mul()
        while self.peek().kind == "op" and self.peek().val in ("+", "-") and not self.peek().nl:
            tok = self.next(); e = ("bin", tok.line, tok.val, e, self.mul())
        return e

    def mul(self):
        e = self.unary()
        while self.peek().kind == "op" and self.peek().val in ("*", "/", "%", "·"):
            tok = self.next(); e = ("bin", tok.line, tok.val, e, self.unary())
        return e

    def unary(self):
        if self.at("-"):
            line = self.next().line; return ("un", line, "-", self.unary())
        if self.at("√"):
            line = self.next().line; return ("call", line, ("name", line, "sqrt"), [self.unary()])
        return self.power()

    def power(self):
        e = self.postfix()
        if self.at("^"):
            line = self.next().line; return ("bin", line, "^", e, self.unary())
        return e

    def postfix(self):
        e = self.primary()
        while True:
            tok = self.peek()
            if self.at("(") and not tok.nl:
                self.next(); args = []
                while not self.at(")"):
                    args.append(self.expr())
                    if not self.at(")"):
                        self.expect(",", "separate arguments with commas")
                self.next(); e = ("call", tok.line, e, args)
            elif self.at("[") and not tok.nl:
                self.next(); idx = self.expr(); self.expect("]")
                e = ("index", tok.line, e, idx)
            elif self.at("²") or self.at("³"):
                self.next()
                e = ("bin", tok.line, "^", e, ("num", tok.line, 2 if tok.val == "²" else 3))
            else:
                return e

    def primary(self):
        tok = self.next()
        if tok.kind == "num":
            nxt = self.peek()
            if self.is_unit(nxt) and not nxt.nl:
                scale, dims, label = parse_unit_atoms(self.unit_atoms())
                return ("qty", tok.line, tok.val, scale, dims, label)
            return ("num", tok.line, tok.val)
        if tok.kind == "str": return ("str", tok.line, tok.val)
        if tok.kind == "id": return ("name", tok.line, tok.val)
        if tok.val == "true": return ("num", tok.line, True)
        if tok.val == "false": return ("num", tok.line, False)
        if tok.val == "none": return ("num", tok.line, None)
        if tok.val == "(":
            e = self.expr(); self.expect(")", "every ( needs a matching )"); return e
        if tok.val == "[":
            items = []
            while not self.at("]"):
                items.append(self.expr())
                if not self.at("]"):
                    self.expect(",", "separate list items with commas")
            self.next(); return ("list", tok.line, items)
        if tok.val == "∑":
            # ∑(i in a..b) body
            self.expect("("); var = self.ident(); self.expect("in"); it = self.expr(); self.expect(")")
            return ("sum", tok.line, var, it, self.unary())
        found = "the end of the program" if tok.kind == "eof" else f"'{tok.val}'"
        raise GanitError(f"expected a value but found {found}", tok.line)

# ============================================================ interpreter
class ReturnSignal(Exception):
    def __init__(self, value): self.value = value
class BreakSignal(Exception): pass
class ContinueSignal(Exception): pass

class Env:
    def __init__(self, parent=None):
        self.vars, self.mut, self.parent = {}, {}, parent

    def find(self, name):
        env = self
        while env:
            if name in env.vars: return env
            env = env.parent
        return None

    def all_names(self):
        names, env = set(), self
        while env:
            names |= set(env.vars); env = env.parent
        return names

class Function:
    def __init__(self, name, params, body, closure):
        self.name, self.params, self.body, self.closure = name, params, body, closure
    def __repr__(self): return f"<fn {self.name}>"

def type_name(v):
    if isinstance(v, Quantity): return describe(v.dims)
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "f64"
    if isinstance(v, str): return "text"
    if isinstance(v, list): return "list"
    if v is None: return "none"
    if isinstance(v, Function) or callable(v): return "fn"
    return "unknown"

def show(v):
    if isinstance(v, Quantity):
        return f"{show(v.amount())} {v.unit_text()}"
    if v is True: return "true"
    if v is False: return "false"
    if v is None: return "none"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() and abs(v) < 1e15 else f"{v:.10g}"
    if isinstance(v, list): return "[" + ", ".join(show(x) for x in v) + "]"
    return str(v)

def _builtin(fn, name):
    def wrapped(line, *args):
        try:
            return fn(*args)
        except GanitError:
            raise
        except UnitError as e:
            raise GanitError(f"{name}(): {e.msg}", line, e.hint)
        except (TypeError, ValueError) as e:
            raise GanitError(f"{name}() could not use those values ({e})", line)
    return wrapped

def _dot(a, b):
    if len(a) != len(b):
        raise GanitError(f"vectors must be the same length for · (got {len(a)} and {len(b)})")
    return sum(x * y for x, y in zip(a, b))

BUILTINS = {
    "print": lambda *a: print(" ".join(show(x) for x in a)),
    "len": len, "abs": abs, "min": lambda *a: min(a[0]) if len(a) == 1 else min(a),
    "max": lambda *a: max(a[0]) if len(a) == 1 else max(a),
    "sum": lambda xs: sum(xs), "sqrt": lambda x: x.sqrt() if isinstance(x, Quantity) else math.sqrt(x),
    "value": lambda q: q.amount() if isinstance(q, Quantity) else q,
    "unit": lambda q: q.unit_text() if isinstance(q, Quantity) else "", "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "exp": math.exp, "floor": math.floor,
    "ceil": math.ceil, "round": lambda x, n=0: round(x, n) if n else round(x),
    "text": show, "int": int, "float": float, "type": type_name,
    "push": lambda xs, v: xs.append(v), "dot": _dot,
    "mean": lambda xs: sum(xs) / len(xs),
    "norm": lambda xs: math.sqrt(sum(x * x for x in xs)),
}
CONSTANTS = {"π": math.pi, "pi": math.pi, "τ": math.tau, "e": math.e, "∞": math.inf}

class Interpreter:
    def __init__(self):
        base = Env()  # built-ins live one level up, so programs may reuse their names
        for k, v in CONSTANTS.items():
            base.vars[k], base.mut[k] = v, False
        for k, f in BUILTINS.items():
            base.vars[k], base.mut[k] = _builtin(f, k), False
        self.globals = Env(base)

    def run(self, prog):
        last = None
        for st in prog:
            last = self.exec(st, self.globals)
        return last

    def exec_block(self, body, env):
        for st in body:
            self.exec(st, env)

    def exec(self, st, env):
        kind, line = st[0], st[1]
        if kind == "expr":
            return self.eval(st[2], env)
        if kind == "decl":
            _, _, name, e, mut, typ = st
            if name in env.vars:
                raise GanitError(f"'{name}' is already declared here", line,
                                 f"use {name} = ... to change it (declare it with var)")
            val = self.eval(e, env)
            self.check_type(val, typ, name, line)
            env.vars[name], env.mut[name] = val, mut
            return None
        if kind == "assign":
            target, val = st[2], self.eval(st[3], env)
            if target[0] == "name":
                name = target[2]; owner = env.find(name)
                if not owner:
                    raise GanitError(f"'{name}' has not been declared", line,
                                     f"declare it first: var {name} = ...")
                if not owner.mut[name]:
                    raise GanitError(f"'{name}' was declared with let, so it cannot change", line,
                                     f"declare it with var {name} = ... if it should change")
                owner.vars[name] = val
            else:
                lst, idx = self.eval(target[2], env), self.eval(target[3], env)
                self.check_index(lst, idx, line)
                lst[idx] = val
            return None
        if kind == "fn":
            env.vars[st[2]], env.mut[st[2]] = Function(st[2], st[3], st[4], env), False
            return None
        if kind == "return":
            raise ReturnSignal(None if st[2] is None else self.eval(st[2], env))
        if kind == "break": raise BreakSignal()
        if kind == "continue": raise ContinueSignal()
        if kind == "if":
            if self.truthy(self.eval(st[2], env), line):
                self.exec_block(st[3], Env(env))
            elif st[4]:
                self.exec_block(st[4], Env(env))
            return None
        if kind == "while":
            guard = 0
            while self.truthy(self.eval(st[2], env), line):
                guard += 1
                if guard > 10_000_000:
                    raise GanitError("this loop ran 10 million times and was stopped", line,
                                     "check that the loop condition eventually becomes false")
                try: self.exec_block(st[3], Env(env))
                except BreakSignal: break
                except ContinueSignal: continue
            return None
        if kind == "for":
            items = self.eval(st[3], env)
            if not isinstance(items, (list, str, range)):
                raise GanitError(f"cannot loop over a {type_name(items)}", line,
                                 "loop over a list, text or range like 1..10")
            for item in items:
                inner = Env(env); inner.vars[st[2]], inner.mut[st[2]] = item, False
                try: self.exec_block(st[4], inner)
                except BreakSignal: break
                except ContinueSignal: continue
            return None
        raise GanitError(f"unknown statement {kind}", line)

    def check_type(self, val, typ, name, line):
        if not typ: return
        if typ in KINDS:
            got = val.dims if isinstance(val, Quantity) else ZERO
            if got != KINDS[typ]:
                raise GanitError(f"'{name}' should be a {typ.lower()} but this is {describe(got)}", line,
                                 "check the units on the right-hand side")
            return
        if isinstance(val, Quantity) and typ in ("int", "f64", "f32"):
            raise GanitError(f"'{name}' should be a plain {typ} but this is a {describe(val.dims)}", line,
                             f"declare it as let {name}: {describe(val.dims).capitalize()} = ...")
        ok = {"int": isinstance(val, int) and not isinstance(val, bool),
              "f64": isinstance(val, (int, float)) and not isinstance(val, bool),
              "f32": isinstance(val, (int, float)) and not isinstance(val, bool),
              "text": isinstance(val, str), "bool": isinstance(val, bool),
              "list": isinstance(val, list)}.get(typ, True)
        if not ok:
            raise GanitError(f"'{name}' should be {typ} but got {type_name(val)}", line)

    def check_index(self, lst, idx, line):
        if not isinstance(lst, (list, str)):
            raise GanitError(f"cannot index into a {type_name(lst)}", line)
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise GanitError("list positions must be whole numbers", line)
        if not -len(lst) <= idx < len(lst):
            raise GanitError(f"position {idx} is outside the list (it has {len(lst)} items)", line,
                             f"positions start at 0, so the last one is {len(lst) - 1}")

    def truthy(self, v, line):
        if isinstance(v, bool): return v
        raise GanitError(f"a condition must be true or false, not {type_name(v)}", line,
                         "compare it, e.g. x > 0 or x == 0")

    def eval(self, e, env):
        kind, line = e[0], e[1]
        if kind in ("num", "str"): return e[2]
        if kind == "qty":
            _, _, v, scale, dims, label = e
            return Quantity.make(v * scale, dims, label, scale)
        if kind == "convert":
            v = self.eval(e[2], env)
            if not isinstance(v, Quantity):
                raise GanitError(f"cannot convert a {type_name(v)} to {e[5]}", line,
                                 "only quantities with units can be converted")
            try: return v.to(e[3], e[4], e[5])
            except UnitError as err: raise GanitError(err.msg, line, err.hint)
        if kind == "name":
            owner = env.find(e[2])
            if owner: return owner.vars[e[2]]
            close = difflib.get_close_matches(e[2], env.all_names(), n=1)
            raise GanitError(f"'{e[2]}' has not been declared", line,
                             f"did you mean '{close[0]}'?" if close else f"declare it first: let {e[2]} = ...")
        if kind == "list": return [self.eval(x, env) for x in e[2]]
        if kind == "range":
            a, b = self.eval(e[2], env), self.eval(e[3], env)
            if not all(isinstance(x, int) for x in (a, b)):
                raise GanitError("ranges need whole numbers, like 1..10", line)
            return list(range(a, b + 1))  # inclusive, as in mathematics
        if kind == "sum":
            items, total = self.eval(e[3], env), 0
            for item in items:
                inner = Env(env); inner.vars[e[2]], inner.mut[e[2]] = item, False
                total += self.eval(e[4], inner)
            return total
        if kind == "index":
            lst, idx = self.eval(e[2], env), self.eval(e[3], env)
            self.check_index(lst, idx, line)
            return lst[idx]
        if kind == "un":
            v = self.eval(e[3], env)
            if e[2] == "not": return not self.truthy(v, line)
            if isinstance(v, list): return [-x for x in v]
            if isinstance(v, Quantity): return -v
            self.need_num(v, "-", line); return -v
        if kind == "bin":
            op = e[2]
            if op == "and":
                return self.truthy(self.eval(e[3], env), line) and self.truthy(self.eval(e[4], env), line)
            if op == "or":
                return self.truthy(self.eval(e[3], env), line) or self.truthy(self.eval(e[4], env), line)
            return self.binop(op, self.eval(e[3], env), self.eval(e[4], env), line)
        if kind == "call":
            f = self.eval(e[2], env)
            args = [self.eval(a, env) for a in e[3]]
            if isinstance(f, Function):
                if len(args) != len(f.params):
                    raise GanitError(f"{f.name}() takes {len(f.params)} value(s) but got {len(args)}", line)
                inner = Env(f.closure)
                for p, a in zip(f.params, args):
                    inner.vars[p], inner.mut[p] = a, False
                try:
                    self.exec_block(f.body, inner)
                except ReturnSignal as r:
                    return r.value
                return None
            if callable(f):
                return f(line, *args)
            raise GanitError(f"a {type_name(f)} is not a function", line)
        raise GanitError(f"unknown expression {kind}", line)

    def quantity_op(self, op, a, b, line):
        for v in (a, b):
            if not isinstance(v, Quantity):
                self.need_num(v, op, line)
        try:
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op == "/": return a / b
            if op == "^": return a ** b
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
        except UnitError as err:
            raise GanitError(err.msg, line, err.hint)
        except ZeroDivisionError:
            raise GanitError("division by zero", line, "check the divisor is not 0 before dividing")
        raise GanitError(f"'{op}' does not work on quantities with units", line)

    def need_num(self, v, op, line):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise GanitError(f"'{op}' needs numbers, but got {type_name(v)}", line)

    def binop(self, op, a, b, line):
        if op == "==": return a == b
        if op == "!=": return a != b
        # vector maths: list (op) list, list (op) number
        if op == "·":
            if isinstance(a, list) and isinstance(b, list):
                try: return _dot(a, b)
                except GanitError as err: err.line = line; raise
            op = "*"
        if isinstance(a, list) or isinstance(b, list):
            if op == "+" and isinstance(a, list) and isinstance(b, list) and len(a) != len(b):
                raise GanitError(f"cannot add vectors of length {len(a)} and {len(b)}", line)
            if isinstance(a, list) and isinstance(b, list):
                return [self.binop(op, x, y, line) for x, y in zip(a, b)]
            if isinstance(a, list): return [self.binop(op, x, b, line) for x in a]
            return [self.binop(op, a, y, line) for y in b]
        if op == "+" and (isinstance(a, str) or isinstance(b, str)):
            return show(a) + show(b)
        if isinstance(a, Quantity) or isinstance(b, Quantity):
            return self.quantity_op(op, a, b, line)
        self.need_num(a, op, line); self.need_num(b, op, line)
        try:
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op == "/":
                r = a / b
                return int(r) if isinstance(a, int) and isinstance(b, int) and r.is_integer() else r
            if op == "%": return a % b
            if op == "^": return a ** b
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
        except ZeroDivisionError:
            raise GanitError("division by zero", line, "check the divisor is not 0 before dividing")
        raise GanitError(f"unknown operator {op}", line)

# ============================================================ entry points
def run_source(src, interp=None):
    interp = interp or Interpreter()
    lines = src.splitlines()
    try:
        return interp.run(Parser(lex(src)).program())
    except GanitError as e:
        print(e.pretty(lines), file=sys.stderr)
        return GanitError
    except RecursionError:
        print("Error: a function called itself too many times\n  Hint: check that the recursion has a stopping case",
              file=sys.stderr)
        return GanitError

def repl():
    print("Ganit v0.1  -  type code, or 'exit' to quit")
    interp, buf = Interpreter(), ""
    while True:
        try:
            line = input("... " if buf else "ganit> ")
        except EOFError:
            print(); break
        if not buf and line.strip() == "exit":
            break
        buf += line + "\n"
        if buf.count("{") > buf.count("}"):
            continue
        result = run_source(buf, interp)
        if result is not None and result is not GanitError:
            print(show(result))
        buf = ""

if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            sys.exit(1 if run_source(f.read()) is GanitError else 0)
    repl()
