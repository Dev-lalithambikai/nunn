#!/usr/bin/env python3
"""
Nunn v0.1 - the first interpreter (bootstrap stage).

This is temporary scaffolding written in Python. Its job is to let us design
and test the language quickly. Later it is replaced by a real compiler, and
finally by a compiler written in Nunn itself (self-hosting).

Run a file:   python3 nunn.py program.nn
Interactive:  python3 nunn.py
Watch it run: python3 nunn.py --debug program.nn   (or --trace; debug.py)
"""
import difflib, io, json, math, os, re, struct, sys, time, unicodedata
import packages
import tensors as T
from tensors import Tensor, TensorError
try:
    import media as M
    from media import Image, Audio, MediaError
    import vectors as VS
    from vectors import Store
except ImportError:           # numpy missing: text still works, images and audio do not
    M = None
    class Image: pass
    class Audio: pass
    class MediaError(Exception): pass
    class Store: pass
    VS = None
from units import UNITS, KINDS, ZERO, Quantity, UnitError, parse_unit_atoms, describe, power

# ============================================================ errors
class NunnError(Exception):
    def __init__(self, msg, line=None, hint=None):
        self.msg, self.line, self.hint = msg, line, hint
        self.file, self.src = None, None   # set when the error is inside an imported module
        super().__init__(msg)

    def pretty(self, src_lines=None):
        if self.src is not None:
            src_lines = self.src
        where = f" in {self.file}" if self.file else ""
        out = f"Error{where}{f' on line {self.line}' if self.line else ''}: {self.msg}"
        if src_lines and self.line and 0 < self.line <= len(src_lines):
            out += f"\n    {self.line} | {src_lines[self.line - 1].strip()}"
        if self.hint:
            out += f"\n  Hint: {self.hint}"
        return out

def _habits():
    """interpreter/habits.txt: what people used to other languages write -> what to write here."""
    import os
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habits.txt"), encoding="utf-8") as fh:
        return dict(ln.split("\t") for ln in fh.read().split("\n") if "\t" in ln and not ln.startswith("# "))
HABITS = _habits()

# ============================================================ lexer
KEYWORDS = {"let", "var", "fn", "task", "record", "import", "return", "if", "else", "while", "for", "in",
            "and", "or", "not", "true", "false", "none", "break", "continue"}
SYMBOLS = ["->", "..", "==", "!=", "<=", ">=", "**", "+", "-", "*", "/", "%", "^",
           "=", "<", ">", "(", ")", "[", "]", "{", "}", ",", ":", ".",
           "²", "³", "·", "√", "∑", "≤", "≥", "≠", "×", "÷"]
ALIASES = {"≤": "<=", "≥": ">=", "≠": "!=", "×": "*", "÷": "/", "**": "^"}

DIGITS = "0123456789"

def is_mark(c):
    """Combining marks (Devanagari and Tamil vowel signs, virama...) belong inside names."""
    return unicodedata.category(c).startswith("M")

def char_kind(c):
    """The kind of one character: space, mark, number, letter or other (Unicode categories)."""
    if c.isspace(): return "space"
    cat = unicodedata.category(c)[0]
    return {"M": "mark", "N": "number", "L": "letter"}.get(cat, "other")

def is_name_start(c):
    return c == "_" or c in "πτ∞" or char_kind(c) == "letter"

def is_name_char(c):
    return c == "_" or (char_kind(c) in ("letter", "number", "mark") and c not in "²³")

SCALAR_TYPES = {"int", "f64", "f32", "text", "bool", "list", "map"}
TENSOR_TYPES = ("Tensor", "Matrix", "Vector")
# Type names from other languages, so the error can say what Nunn calls them.
TYPE_ALIASES = {"float": "f64", "double": "f64", "number": "f64", "float64": "f64", "float32": "f32",
                "integer": "int", "i32": "int", "i64": "int", "string": "text", "str": "text",
                "boolean": "bool", "array": "list", "vec": "list", "dict": "map", "hashmap": "map"}

def split_type(typ):
    """'map<text,list<int>>' -> ('map', ['text', 'list<int>']); nesting is respected."""
    if "<" not in typ:
        return typ, []
    base, inner = typ[:typ.index("<")], typ[typ.index("<") + 1:-1]
    args, depth, cur = [], 0, ""
    for ch in inner:
        depth += (ch == "<") - (ch == ">")
        if ch == "," and depth == 0:
            args.append(cur); cur = ""
        else:
            cur += ch
    args.append(cur)
    return base, args

def type_text(typ):
    """A type as a person would write it, for error messages."""
    return typ.replace(",", ", ")

class Tok:
    def __init__(self, kind, val, line, nl):
        self.kind, self.val, self.line, self.nl = kind, val, line, nl

    def found(self):
        """How an error message names this token."""
        return "the end of the program" if self.kind == "eof" else f"'{self.val}'"
    def __repr__(self):
        return f"{self.kind}:{self.val!r}"

def source_lines(src):
    """The lines as lex() counts them (Python's splitlines() also ends one at a form feed)."""
    lines = src.split("\n")
    return lines[:-1] if lines[-1] == "" else lines

def lex(src):
    if "\0" in src:
        raise NunnError("a program cannot hold the character with the number 0",
                        src.count("\n", 0, src.index("\0")) + 1, "in text, write char(0) instead")
    toks, i, line, nl = [], 0, 1, True
    if src.startswith("\ufeff"):
        i = 1   # the mark some Windows editors put before UTF-8 text
    while i < len(src):
        c = src[i]
        if c == "\n":
            line += 1; nl = True; i += 1; continue
        if c in " \t\r" or i == 0 and c == "\ufeff":   # some editors start a file with this mark
            i += 1; continue
        if src.startswith("//", i):
            while i < len(src) and src[i] != "\n":
                i += 1
            continue
        if c in DIGITS:
            j = i
            while j < len(src) and (src[j] in DIGITS or src[j] == "_"):
                j += 1
            whole = True
            if j < len(src) - 1 and src[j] == "." and src[j + 1] in DIGITS:
                j, whole = j + 1, False
                while j < len(src) and src[j] in DIGITS:
                    j += 1
            power = re.compile(r"[eE][+-]?([0-9]+)").match(src, j)   # 6.022e23, 1e-9
            if power:
                j, whole = power.end(), False
                if len(power[1].lstrip("0")) > 3 or int(power[1]) > 400:
                    raise NunnError("the power of ten in a number must be from -400 to 400", line)
            if not whole:
                v = float(src[i:j].replace("_", ""))
                if v == math.inf:
                    raise NunnError("this number is too large", line, "the largest decimal is about 1.8e308")
                toks.append(Tok("num", v, line, nl))
            else:
                toks.append(Tok("num", int(src[i:j].replace("_", "")), line, nl))
            i, nl = j, False; continue
        if c == '"':
            j, buf = i + 1, []
            while j < len(src) and src[j] != '"':
                if src[j] == "\\" and j + 1 < len(src):
                    buf.append({"n": "\n", "t": "\t", "r": "\r"}.get(src[j + 1], src[j + 1])); j += 2
                else:
                    if src[j] == "\n":
                        raise NunnError("text is missing its closing quote", line, 'end the text with "')
                    buf.append(src[j]); j += 1
            if j >= len(src):
                raise NunnError("text is missing its closing quote", line, 'end the text with "')
            toks.append(Tok("str", "".join(buf), line, nl)); i, nl = j + 1, False; continue
        if is_name_start(c):
            j = i + 1
            while j < len(src) and is_name_char(src[j]):
                j += 1
            word = src[i:j]
            toks.append(Tok("kw" if word in KEYWORDS else "id", word, line, nl))
            i, nl = j, False; continue
        for s in SYMBOLS:
            if src.startswith(s, i):
                toks.append(Tok("op", ALIASES.get(s, s), line, nl))
                i += len(s); nl = False; break
        else:
            raise NunnError(f"I don't recognise the character '{c}'", line, HABITS.get(c))
    toks.append(Tok("eof", None, line, True))
    return toks

# ============================================================ parser -> tuples
# Each node is a tuple: (kind, line, ...fields)
ONLY_A_RESULT = {"sqrt", "sin", "cos", "tan", "log", "exp", "abs", "floor", "ceil", "round", "sum", "mean", "min", "max", "norm"}
MAX_NEST = 256   # how deeply code may be nested (Parser.deeper)
MAX_CALLS = 899  # how many calls may be inside each other

class TooManyCalls(RecursionError): pass

def recursion_message(err):
    if isinstance(err, TooManyCalls):
        return "Error: a function called itself too many times\n  Hint: check that the recursion has a stopping case"
    return ("Error: lists, maps or records are too deep inside each other to interpret\n"
            "  Hint: keep them in one list instead, or build the program with nunnc")

def let_error(name, owner, line):
    v = owner.vars[name]
    if isinstance(v, Module):
        return NunnError(f"'{name}' is another file: only its own functions change its variables", line,
                         "write a function there that changes them, and call it")
    if owner.mut[name] is not None and (isinstance(v, (Function, RecordType)) and v.name == name
                                        or owner.parent is None and not isinstance(v, float)):
        return NunnError(f"'{name}' is a {'record' if isinstance(v, RecordType) else 'function'}, so it cannot change", line,
                         "give the variable another name")
    if owner.mut[name] is None:     # Env.mut: False for let, None for a parameter or a loop's variable
        return NunnError(f"'{name}' is given by the function or loop around it, so it cannot change", line,
                         f"change a copy: var copy = {name}")
    return NunnError(f"'{name}' was declared with let, so it cannot change", line,
                     f"declare it with var {name} = ... if it should change")

FITS = {"int": {int}, "f64": {int, float}, "f32": {int, float}, "text": {str}, "bool": {bool}, "list": {list}, "map": {dict}}

def items_fit(items, typ):
    """Do all of these surely have this type? False means: look closer (check_type)."""
    if typ in FITS: return set(map(type, items)) <= FITS[typ]     # at the speed of C, for long lists
    base, args = split_type(typ)
    return base == "list" and len(args) == 1 and all(type(x) is list and items_fit(x, args[0]) for x in items)

class Parser:
    def __init__(self, toks):
        self.t, self.p = toks, 0
        self.loops = self.fns = 0   # how deep we are in loops and functions, for break/return
        self.nest = 0               # how deeply the code being read is nested (MAX_NEST)
        self.names = set()          # names this program gives to things
        self.foreign = None         # the first word that looks like another language's (primary)

    def deeper(self, line):
        """One level deeper: a bracket, a block, an operator in a chain, a call or field in a
        chain. Deeper than MAX_NEST is a mistake, so no program can exhaust a parser's or an
        evaluator's stack (all three parsers count the same places; docs/grammar.md)."""
        self.nest += 1
        if self.nest > MAX_NEST:
            raise NunnError(f"this is nested too deeply (more than {MAX_NEST} levels)", line,
                             "split it into smaller pieces, e.g. with let")

    def peek(self, k=0): return self.t[self.p + k]
    def at(self, val): return self.peek().val == val and self.peek().kind in ("op", "kw")
    def next(self):
        tok = self.t[self.p]; self.p += 1; return tok

    def expect(self, val, hint=None, where=None, opened=None):
        """The next token, which must be val. where names the place in HABITS (val itself if
        not given); opened is the token of the bracket this may be missing the end of."""
        tok = self.peek()
        if not self.at(val):
            if self.is_foreign(tok):
                hint = HABITS[tok.val]
            elif tok.kind in ("op", "kw") and f"{where or val} {tok.val}" in HABITS:
                hint = HABITS[f"{where or val} {tok.val}"]
            elif opened and tok.nl:
                close = f"close the {opened.val} from line {opened.line}"
                hint = f"{hint}, or {close}" if hint and val == "," else close
            raise NunnError(f"expected '{val}' but found {tok.found()}", tok.line, hint)
        return self.next()

    def is_foreign(self, tok):
        """A word from another language that this program does not use as a name of its own."""
        return tok.kind == "id" and tok.val in HABITS and tok.val not in self.names

    def ident(self, what="a name"):
        tok = self.peek()
        if tok.kind != "id":
            raise NunnError(f"expected {what} but found {tok.found()}", tok.line)
        self.names.add(tok.val)
        return self.next().val

    def program(self):
        body = []
        try:
            while self.peek().kind != "eof":
                body.append(self.statement())
        except NunnError:
            if self.foreign:   # `def add(a, b):` is the mistake, not the : it ends with
                raise NunnError(f"Nunn has no '{self.foreign.val}'", self.foreign.line, HABITS[self.foreign.val])
            raise
        return body

    def block(self):
        line = self.expect("{", "blocks of code go inside { }").line
        self.deeper(line)
        body = []
        while not self.at("}"):
            if self.peek().kind == "eof":
                raise NunnError("a block was opened with { but never closed", line, "add a closing }")
            body.append(self.statement())
        self.next()
        self.nest -= 1
        return body

    def parse_type(self):
        """A type: int, f64, Length, Point, list<f64>, map<text, int>, Matrix<f64, n, n>.
        Lower-case names are checked here, so a misspelt type is caught even in code
        that never runs; record and unit-kind names are checked when a value arrives."""
        tok = self.peek()
        name = self.ident("a type")
        if name[0].islower() and name not in SCALAR_TYPES:
            close = [TYPE_ALIASES[name]] if name in TYPE_ALIASES else \
                difflib.get_close_matches(name, sorted(SCALAR_TYPES) + sorted(TYPE_ALIASES), n=1, cutoff=0.5)
            close = [TYPE_ALIASES.get(c, c) for c in close]
            raise NunnError(f"unknown type '{name}'", tok.line,
                             "a record of another file is written by its own name: Account, not bank.Account"
                             if self.at(".") else
                             f"did you mean '{close[0]}'?" if close else
                             "types are int, f64, f32, text, bool, list, map, a kind like Length, or a record name")
        if not self.at("<"):
            return name
        if name in ("list", "map"):
            self.deeper(self.next().line)
            args = [self.parse_type()]
            while self.at(","):
                self.next(); args.append(self.parse_type())
            self.expect(">", f"close the type with >, e.g. {'list<f64>' if name == 'list' else 'map<text, int>'}")
            self.nest -= 1
            want = 1 if name == "list" else 2
            if len(args) != want:
                raise NunnError(f"{name} takes {want} type{'s' if want > 1 else ''} inside < >, not {len(args)}",
                                 tok.line, "e.g. list<f64> or map<text, int>")
            return f"{name}<{','.join(args)}>"
        if name not in TENSOR_TYPES:
            raise NunnError(f"the type {name} does not take anything inside < >", tok.line,
                             "only list, map, Vector, Matrix and Tensor do")
        depth, args = 0, []
        if self.at("<"):
            while True:
                tok = self.next()
                if tok.val == "<": depth += 1
                elif tok.val == ">":
                    depth -= 1
                    if depth == 0: break
                elif tok.kind == "eof":
                    raise NunnError("type is missing its closing >", tok.line)
                elif tok.val != ",":
                    args.append(str(tok.val))
        return name + ("<" + ",".join(args) + ">" if args else "")

    def statement(self):
        """One statement. What follows a statement on its line must be another one: `let c = 2 π`
        would otherwise be c = 2 and a π that nobody asked for."""
        tok, after = self.peek(), self.p > 0 and self.t[self.p - 1].val != "{"
        st = self.one_statement()
        if st[0] == "expr" and after and not tok.nl:
            e = st[2]
            if e[0] != "call" or e[2][0] == "name" and e[2][2] in ONLY_A_RESULT:
                raise NunnError(f"{tok.found()} does not belong to what comes before it on this line", tok.line,
                                 "to multiply, write *, e.g. 2 * π; a new statement goes on its own line")
        return st

    def one_statement(self):
        tok = self.peek()
        line = tok.line
        if self.at("record"):
            return self.record_decl()
        if self.at("import"):
            self.next()
            parts = [self.ident("a module name")]
            while self.at(".") and not self.peek().nl:
                self.next(); parts.append(self.ident("a module name after '.'"))
            name, alias = ".".join(parts), parts[-1]
            if self.peek().kind == "id" and self.peek().val == "as" and not self.peek().nl:
                self.next(); alias = self.ident("a short name for the module")
            return ("import", line, name, alias)
        if self.at("let") or self.at("var"):
            mut = self.next().val == "var"
            name = self.ident("a variable name")
            typ = None
            if self.at(":"):
                self.next(); typ = self.parse_type()
            hint = f"give {name} a value, e.g. let {name} = 0"
            if name in HABITS and self.peek().kind == "id":   # let mut x = 5
                hint = HABITS[name]
            self.expect("=", hint, "let")
            return ("decl", line, name, self.expr(), mut, typ)
        if self.at("fn") or self.at("task"):
            is_task = self.next().val == "task"
            name = self.ident("a task name" if is_task else "a function name")
            self.expect("(")
            params, ptypes, ret = [], [], None
            while not self.at(")"):
                pline = self.peek().line
                params.append(self.ident("a parameter name"))
                if params[-1] in params[:-1]:
                    raise NunnError(f"parameter '{params[-1]}' appears twice in {name}()", pline)
                ptypes.append(None)
                if self.at(":"):
                    self.next(); ptypes[-1] = self.parse_type()
                if not self.at(")"):
                    self.expect(",", "separate parameters with commas", "params")
            self.next()
            if self.at("->"):
                self.next(); ret = self.parse_type()
            contracts = self.contracts() if is_task else None
            loops, self.loops = self.loops, 0   # break inside a function never leaves the caller's loop
            self.fns += 1
            body = self.block()
            self.loops, self.fns = loops, self.fns - 1
            if not is_task:
                return ("fn", line, name, params, body, ptypes, ret)
            return ("task", line, name, params, contracts, body, ptypes, ret)
        if self.at("return"):
            if not self.fns:
                raise NunnError("'return' can only be used inside a function", line,
                                 "return gives back the result of a fn or task")
            self.next()
            if self.at("}"):
                return ("return", line, None)
            return ("return", line, self.expr())
        if self.at("break") or self.at("continue"):
            word = self.next().val
            if not self.loops:
                raise NunnError(f"'{word}' can only be used inside a loop", line,
                                 "use it inside a while or for loop" if not self.fns else
                                 "a function cannot stop the loop that called it; return a value and test it there")
            return (word, line)
        if self.at("if"):
            return self.if_stmt()
        if self.at("while"):
            self.next(); cond = self.expr()
            return ("while", line, cond, self.loop_body())
        if self.at("for"):
            self.next(); var = self.ident("a loop variable")
            self.expect("in", "write: for item in list { ... }")
            it = self.expr()
            return ("for", line, var, it, self.loop_body())
        e = self.expr()
        if self.at("="):
            self.next()
            if e[0] not in ("name", "index", "field"):
                raise NunnError("you can only assign to a variable or a list item", line)
            return ("assign", line, e, self.expr())
        return ("expr", line, e)

    def loop_body(self):
        self.loops += 1
        body = self.block()
        self.loops -= 1
        return body

    def record_decl(self):
        """record Point { x: f64, y: f64, label: text = "origin" }"""
        line = self.next().line
        name = self.ident("a record name")
        self.expect("{", "list the fields inside { }")
        fields = []
        while not self.at("}"):
            if self.peek().kind == "eof":
                raise NunnError(f"record {name} was opened with {{ but never closed", line, "add a closing }")
            fline = self.peek().line
            fname = self.ident("a field name")
            if any(f[0] == fname for f in fields):
                raise NunnError(f"field '{fname}' appears twice in record {name}", fline)
            self.expect(":", f"give the field a type, e.g. {fname}: f64")
            ftype = self.parse_type()
            default = None
            if self.at("="):
                self.next(); default = self.expr()
            fields.append((fname, ftype, default))
            if self.at(","):
                self.next()
        self.next()
        return ("record", line, name, fields)

    def contracts(self):
        """Resource contracts between a task's signature and its body:
             memory <= 2 MB      latency < 200 ms      power eco"""
        out = {}
        while not self.at("{"):
            tok = self.peek()
            if tok.kind != "id" or tok.val not in ("memory", "latency", "power"):
                found = "the end of the program" if tok.kind == "eof" else f"'{tok.val}'"
                raise NunnError(f"expected a contract (memory, latency or power) or '{{' but found {found}",
                                 tok.line, "e.g. memory <= 1 MB, latency < 200 ms, power eco")
            self.next()
            if tok.val in out:
                raise NunnError(f"'{tok.val}' is given twice for this task", tok.line)
            if tok.val == "power":
                mode = self.ident("a power mode")
                if mode not in ("eco", "balanced", "max"):
                    raise NunnError(f"unknown power mode '{mode}'", tok.line, "use eco, balanced or max")
                out["power"] = mode
            else:
                if not (self.at("<=") or self.at("<")):
                    raise NunnError(f"write the limit as {tok.val} <= amount", tok.line,
                                     "e.g. memory <= 1 MB" if tok.val == "memory" else "e.g. latency < 200 ms")
                self.next()
                out[tok.val] = (tok.line, self.add())
        return out

    def if_stmt(self):
        line = self.next().line
        cond = self.expr()
        then = self.block()
        other = None
        if self.at("else"):
            self.next()
            if self.at("if"):
                self.deeper(self.peek().line); other = [self.if_stmt()]; self.nest -= 1
            else:
                other = self.block()
        return ("if", line, cond, then, other)

    # ---- expressions (precedence climbing)
    def expr(self):
        self.deeper(self.peek().line)
        e = self.or_()
        self.nest -= 1
        return e

    def or_(self):
        e, nest = self.and_(), self.nest
        while self.at("or"):
            line = self.next().line; self.deeper(line); e = ("bin", line, "or", e, self.and_())
        self.nest = nest
        return e

    def and_(self):
        e, nest = self.not_(), self.nest
        while self.at("and"):
            line = self.next().line; self.deeper(line); e = ("bin", line, "and", e, self.not_())
        self.nest = nest
        return e

    def not_(self):
        if self.at("not"):
            line = self.next().line; self.deeper(line)
            e = ("un", line, "not", self.not_()); self.nest -= 1
            return e
        return self.cmp()

    def cmp(self):
        e, nest = self.range_(), self.nest
        while self.peek().kind == "op" and self.peek().val in ("==", "!=", "<", "<=", ">", ">="):
            tok = self.next(); self.deeper(tok.line); e = ("bin", tok.line, tok.val, e, self.range_())
        self.nest = nest
        return e

    def range_(self):
        e = self.add()
        if self.at(".."):
            line = self.next().line; e = ("range", line, e, self.add())
        tok = self.peek()
        if tok.kind == "id" and tok.val == "to" and not tok.nl:
            self.next()
            if not self.is_unit(self.peek()):
                raise NunnError(f"{self.peek().found()} is not a unit I know", tok.line,
                                 "e.g. distance to km, speed to km/h")
            e = ("convert", tok.line, e, *parse_unit_atoms(self.unit_atoms()))
        return e

    # ---- units: 5 kg, 9.8 m/s², 3 km/h, 4 GB
    def is_unit(self, tok):
        return tok.kind == "id" and tok.val in UNITS

    def unit_power(self, sign):
        tok = self.next()
        if not isinstance(tok.val, int):
            raise NunnError("the power of a unit must be a whole number", tok.line, "e.g. 5 m^2 or 3 s^-1")
        return sign * tok.val

    def unit_atoms(self):
        atoms, op = [], "*"
        while True:
            name = self.next().val
            power = 1
            if self.at("²") or self.at("³"):
                power = 2 if self.next().val == "²" else 3
            elif self.at("^") and self.peek(1).kind == "num":
                self.next(); power = self.unit_power(1)
            elif self.at("^") and self.peek(1).val == "-" and self.peek(2).kind == "num":
                self.next(); self.next(); power = self.unit_power(-1)
            atoms.append((op, name, power))
            nxt = self.peek()
            if nxt.kind == "op" and nxt.val in ("/", "*", "·") and not nxt.nl and self.is_unit(self.peek(1)) \
                    and not (self.peek(2).val == "(" and self.peek(2).kind == "op" and not self.peek(2).nl):   # 5 m * min(a, b)
                op = "/" if self.next().val == "/" else "*"
                continue
            return atoms

    def add(self):
        e, nest = self.mul(), self.nest
        while self.peek().kind == "op" and self.peek().val in ("+", "-") and not self.peek().nl:
            tok = self.next(); self.deeper(tok.line); e = ("bin", tok.line, tok.val, e, self.mul())
        self.nest = nest
        return e

    def mul(self):
        e, nest = self.unary(), self.nest
        while self.peek().kind == "op" and self.peek().val in ("*", "/", "%", "·"):
            tok = self.next(); self.deeper(tok.line); e = ("bin", tok.line, tok.val, e, self.unary())
        self.nest = nest
        return e

    def unary(self):
        if self.at("-"):
            line = self.next().line; self.deeper(line)
            e = ("un", line, "-", self.unary()); self.nest -= 1
            return e
        if self.at("√"):
            line = self.next().line; self.deeper(line)
            e = ("call", line, ("name", line, "sqrt"), [self.unary()], []); self.nest -= 1
            return e
        return self.power()

    def power(self):
        e = self.postfix()
        if self.at("^"):
            line = self.next().line; self.deeper(line)
            e = ("bin", line, "^", e, self.unary()); self.nest -= 1
        return e

    def postfix(self):
        e, nest = self.primary(), self.nest
        while True:
            tok = self.peek()
            if (self.at("(") or self.at(".") or self.at("[")) and not tok.nl or self.at("²") or self.at("³"):
                self.deeper(tok.line)
            if self.at("(") and not tok.nl:
                self.next(); args, named = [], []
                while not self.at(")"):
                    if self.peek().kind == "id" and self.peek(1).val == ":" and self.peek(1).kind == "op":
                        aline = self.peek().line
                        key = self.next().val; self.next()
                        if any(k == key for k, _ in named):
                            raise NunnError(f"'{key}' is given twice", aline)
                        named.append((key, self.expr()))
                    else:
                        if named:
                            raise NunnError("positional values must come before named ones",
                                             self.peek().line, "e.g. Point(1, y: 2)")
                        args.append(self.expr())
                    if not self.at(")"):
                        self.expect(",", "separate arguments with commas", "call", tok)
                self.next(); e = ("call", tok.line, e, args, named)
            elif self.at(".") and not tok.nl:
                self.next()
                e = ("field", tok.line, e, self.ident("a field name after '.'"))
            elif self.at("[") and not tok.nl:
                self.next(); idx = self.expr(); self.expect("]", None, "[", tok)
                e = ("index", tok.line, e, idx)
            elif self.at("²") or self.at("³"):
                self.next()
                e = ("bin", tok.line, "^", e, ("num", tok.line, 2 if tok.val == "²" else 3))
            else:
                self.nest = nest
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
        if tok.kind == "id":
            nxt = self.peek()   # `def add`, `elif x`, `loop {`: a word, then something on the same line
            if (self.foreign is None and self.is_foreign(tok) and not nxt.nl
                    and (nxt.kind not in ("op", "eof") or nxt.val == "{" or nxt.val == "(" and tok.val == "elif")):
                self.foreign = tok
            return ("name", tok.line, tok.val)
        if tok.val == "true": return ("num", tok.line, True)
        if tok.val == "false": return ("num", tok.line, False)
        if tok.val == "none": return ("num", tok.line, None)
        if tok.val == "(":
            e = self.expr(); self.expect(")", "every ( needs a matching )", "(", tok); return e
        if tok.val == "[":
            items = []
            while not self.at("]"):
                items.append(self.expr())
                if not self.at("]"):
                    self.expect(",", "separate list items with commas", "list", tok)
            self.next(); return ("list", tok.line, items)
        if tok.val == "{":
            # map literal: {"ravi": 30, "meena": 25}, or {} for an empty map
            pairs = []
            while not self.at("}"):
                key = self.expr()
                self.expect(":", 'write map entries as key: value, e.g. {"a": 1}')
                pairs.append((key, self.expr()))
                if not self.at("}"):
                    self.expect(",", "separate map entries with commas", "map", tok)
            self.next(); return ("map", tok.line, pairs)
        if tok.val == "∑":
            # ∑(i in a..b) body
            self.expect("("); var = self.ident(); self.expect("in"); it = self.expr(); self.expect(")")
            self.deeper(tok.line)
            e = ("sum", tok.line, var, it, self.unary()); self.nest -= 1
            return e
        before = self.t[self.p - 2].val if self.p > 1 else ""
        if tok.val == "," and before not in ("(", "[", "{", ","):
            before = "return"
        if tok.val == ":" and self.peek().val == ":":
            before = ":"
        if tok.val == "+" and tok.nl:
            before = "line"
        raise NunnError(f"expected a value but found {tok.found()}", tok.line, HABITS.get(f"{before} {tok.val}"))

# ============================================================ interpreter
class ReturnSignal(Exception):
    def __init__(self, value, line=None): self.value, self.line = value, line
class BreakSignal(Exception): pass
class ContinueSignal(Exception): pass

DECLARES = {"decl": 2, "fn": 2, "task": 2, "record": 2, "import": 3}   # which part of a statement is its name

class Env:
    body = ()       # the statements that run in it, for what is declared further down
    is_fn = False   # the names of one call

    def __init__(self, parent=None):
        self.vars, self.mut, self.parent = {}, {}, parent
        self.types = {}  # declared types, kept so later changes are checked too

    def find(self, name):
        env = self
        while env:
            if name in env.vars: return env
            env = env.parent
        return None

    def comes_later(self, name, line):
        """Is it declared further down, in this block or one around it in the same function?"""
        env = self
        while env:
            for st in env.body:
                if st[0] in DECLARES and st[DECLARES[st[0]]] == name and st[1] > line: return True
            if env.is_fn: return False
            env = env.parent
        return False

    def all_names(self):
        names, env = set(), self
        while env:
            names |= set(env.vars); env = env.parent
        return names

def root_of(node):
    """xs, p.items, grid[i].x -> the node of the variable the place starts at (or another node)."""
    while node[0] in ("index", "field"): node = node[2]
    return node

CHANGERS = ("push", "remove", "add")

def changed_outside(node, out, scopes=None):
    """Puts in `out` the names that some function changes without having declared them itself:
    while a function runs, only these variables of its caller can change. `scopes` holds the
    names declared so far in the function being walked, None outside of functions."""
    if isinstance(node, list):
        for x in node: changed_outside(x, out, scopes)
        return
    if not isinstance(node, tuple): return
    kind = node[0] if len(node) > 2 and isinstance(node[1], int) else ""   # else a pair, not a node
    if kind in ("fn", "task"):
        if scopes: scopes[-1].add(node[2])
        for x in node[4:]: changed_outside(x, out, [set(node[3])])
        return
    if kind == "name":
        if node[2] in CHANGERS: out.add("*")    # push under another name: anything may change
        return
    changer = kind == "call" and node[2][0] == "name" and node[2][2] in CHANGERS and node[3]
    changed = node[2] if kind == "assign" else node[3][0] if changer else None
    if changed and scopes is not None and not any(root_of(changed)[2] in s for s in scopes): out.add(root_of(changed)[2])
    for x in node[3 if changer else 1:]:
        block = kind in ("if", "while", "for") and isinstance(x, list)
        changed_outside(x, out, scopes + [{node[2]} if kind == "for" else set()] if block and scopes is not None else scopes)
    if kind == "decl" and scopes: scopes[-1].add(node[2])

def has_function(node):
    if isinstance(node, tuple) and node and node[0] in ("fn", "task"): return True
    return isinstance(node, (list, tuple)) and any(has_function(x) for x in node)

class Function:
    def __init__(self, name, params, body, closure, ptypes=None, ret=None):
        self.name, self.params, self.body, self.closure = name, params, body, closure
        self.nests = None   # whether functions inside it may keep its variables; worked out when asked
        self.ptypes = ptypes or [None] * len(params)  # declared type of each parameter, or None
        self.ret = ret                                # declared result type, or None
    def __repr__(self): return f"<fn {self.name}>"

class Task(Function):
    """A function with resource contracts. Everything it allocates lives in its own
    memory region, released in one step when it returns."""
    def __init__(self, name, params, body, closure, contracts, ptypes=None, ret=None):
        super().__init__(name, params, body, closure, ptypes, ret)
        self.contracts = contracts
    def __repr__(self): return f"<task {self.name}>"

class RecordType:
    def __init__(self, name, fields, env):
        self.name, self.fields, self.env = name, fields, env  # fields: [(name, type, default node)]
    def __repr__(self): return f"<record {self.name}>"

class Record:
    __slots__ = ("rtype", "fields")
    def __init__(self, rtype, fields):
        self.rtype, self.fields = rtype, fields
    def __eq__(self, o):
        return isinstance(o, Record) and o.rtype is self.rtype and o.fields == self.fields

class Module:
    def __init__(self, name, env, path):
        self.name, self.env, self.path = name, env, path
    def __repr__(self): return f"<module {self.name}>"

# Expressions that always produce a brand-new value, so binding them needs no copy.
FRESH = {"list", "map", "range", "bin", "num", "str", "qty", "sum", "un", "convert"}

def heap_size(v):
    """Bytes a value occupies, in the model the compiler will use."""
    if isinstance(v, (Tensor, Image, Audio, Store)): return v.nbytes + 64
    nested = (list, str, dict, Record, Tensor, Image, Audio, Store)
    if isinstance(v, dict):
        return 48 + 16 * len(v) + sum(heap_size(x) for kv in v.items() for x in kv if isinstance(x, nested))
    if isinstance(v, Record):
        return 24 + 8 * len(v.fields) + sum(heap_size(x) for x in v.fields.values() if isinstance(x, nested))
    if isinstance(v, list):
        return 24 + 8 * len(v) + sum(heap_size(x) for x in v if isinstance(x, (list, str)))
    if isinstance(v, str):
        return 24 + len(v.encode())
    return 0

def value_size(v):
    if isinstance(v, (Tensor, Image, Audio, Store)): return v.nbytes + 64
    if isinstance(v, (list, str, dict, Record)): return heap_size(v)
    if isinstance(v, Quantity): return 16
    if v is None: return 0
    return 8

_DEEP = (list, dict)
_PLAIN = {int, float, bool, str, type(None), Quantity}   # values copy_value returns as they are

def same(a, b):
    """a == b. Python calls a list equal to itself without looking inside, even when it holds
    a "not a number", which equals nothing."""
    return a == b and not (isinstance(a, _DEEP) and _holds_nan(a))

def _holds_nan(v):
    if isinstance(v, dict): v = v.values()
    return any(x != x if isinstance(x, float) else isinstance(x, _DEEP) and _holds_nan(x) for x in v)

def copy_value(v):
    """Value semantics: a binding gets its own copy, so changing it never changes another."""
    if isinstance(v, list):
        # a list of plain values (numbers, text) needs only a shallow copy
        return v[:] if set(map(type, v)) <= _PLAIN else [copy_value(x) for x in v]
    if isinstance(v, dict): return {k: copy_value(x) for k, x in v.items()}
    if isinstance(v, Record): return Record(v.rtype, {k: copy_value(x) for k, x in v.fields.items()})
    if isinstance(v, (Tensor, Store)): return v.copy()
    return v

def type_name(v):
    if isinstance(v, Quantity): return describe(v.dims)
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "f64"
    if isinstance(v, str): return "text"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "map"
    if isinstance(v, Tensor): return "tensor"
    if isinstance(v, Image): return "image"
    if isinstance(v, Audio): return "audio"
    if isinstance(v, Store): return "store"
    if isinstance(v, Record): return v.rtype.name
    if isinstance(v, RecordType): return "record type"
    if isinstance(v, Module): return "module"
    if v is None: return "none"
    if isinstance(v, Function) or callable(v): return "fn"
    return "unknown"

def show(v):
    if isinstance(v, Quantity):
        return f"{show(v.amount())} {v.unit_text()}"
    if isinstance(v, Tensor):
        return T.show(v, show)
    if isinstance(v, (Image, Audio, Store)):
        return v.describe()
    if v is True: return "true"
    if v is False: return "false"
    if v is None: return "none"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() and abs(v) < 1e15 else f"{v:.10g}"
    if isinstance(v, list): return "[" + ", ".join(show_inner(x) for x in v) + "]"
    if isinstance(v, dict): return "{" + ", ".join(f"{show_inner(k)}: {show_inner(x)}" for k, x in v.items()) + "}"
    if isinstance(v, Record):
        return v.rtype.name + "(" + ", ".join(f"{k}: {show_inner(x)}" for k, x in v.fields.items()) + ")"
    if hasattr(v, "built_in"): return f"<built-in {v.built_in}>"
    return str(v)

def show_inner(v):
    """Inside a list, map or record, text is shown with its quotes."""
    return '"' + v.replace('"', '\\"') + '"' if isinstance(v, str) else show(v)

def _is_num(v): return isinstance(v, (int, float)) and not isinstance(v, bool)

def _items(xs, quantities):
    """The first item of a list that is not a number (or a quantity, where those will do)."""
    if set(map(type, xs)) <= {int, float}: return     # the usual case, at the speed of C
    for i, x in enumerate(xs):
        if not (_is_num(x) or quantities and isinstance(x, Quantity)):
            raise TensorError(f"item {i} of the list is a {type_name(x)}, not a number")

def check_values(name, args):
    """What a built-in's values may be, in Nunn's words and the same in compiled code
    (runtime.rs, check_values; decision 230): a boolean is never a number."""
    v = args[0] if args else None
    if name in ("abs", "sqrt", "floor", "ceil", "round", "sin", "cos", "tan", "log", "exp") and args:
        if not (_is_num(v) or isinstance(v, Quantity) and name in ("abs", "sqrt")
                or isinstance(v, Tensor) and name in ("abs", "sqrt", "log", "exp")):
            raise TensorError(f"this needs a number, not a {type_name(v)}",
                              "take the plain number with value(...)" if isinstance(v, Quantity) else None)
    if name in ("floor", "ceil", "round", "int") and isinstance(v, float) and not math.isfinite(v) and args[1:] in ((), (0,)):
        raise TensorError(f"{'not-a-number' if v != v else 'infinity'} cannot become a whole number")
    if name in ("keys", "values") and len(args) == 1 and not isinstance(v, dict):
        raise TensorError(f"this needs a map, not a {type_name(v)}")
    if name == "len" and len(args) == 1 and not isinstance(v, (list, dict, str, Tensor, Store)):
        raise TensorError(f"this needs a list, a map or text, not a {type_name(v)}")
    if name in ("int", "float") and len(args) == 1 and not isinstance(v, (int, float, str)):
        raise TensorError(f"this needs a number or text, not a {type_name(v)}")
    if name in ("sum", "mean", "norm", "argmax") and len(args) == 1 and not isinstance(v, Tensor):
        if not isinstance(v, list):
            raise TensorError(f"this needs a list of numbers, not a {type_name(v)}")
        _items(v, name in ("sum", "mean"))
        if not v and name in ("mean", "argmax"): raise TensorError("the list is empty")
    if name in ("min", "max") and args and not (len(args) == 1 and isinstance(v, Tensor)):
        if len(args) == 1 and not isinstance(v, (list, str)):
            raise TensorError(f"this needs a list, or two values or more, not a {type_name(v)}")
        items = v if len(args) == 1 else args
        if not items: raise TensorError(f"the {type_name(v)} is empty")
        for x in items:
            if not (_is_num(x) or isinstance(x, (Quantity, str))):
                raise TensorError(f"this needs numbers or text, not a {type_name(x)}")
            if isinstance(x, str) != isinstance(items[0], str):
                raise TensorError(f"cannot compare {type_name(items[0])} and {type_name(x)}")

def _builtin(fn, name):
    def wrapped(line, *args, **kw):
        try:
            check_values(name, args)
            return fn(*args, **kw)
        except NunnError:
            raise
        except BadArgs:
            raise NunnError(f"{name}() could not use those values", line)
        except UnitError as e:
            raise NunnError(f"{name}(): {e.msg}", line, e.hint)
        except (TensorError, MediaError) as e:
            raise NunnError(f"{name}(): {e.msg}", line, e.hint)
        except OSError as e:
            raise NunnError(f"{name}() could not use those values ({e.strerror})", line)
        except TypeError as e:
            m = re.search(r"unexpected keyword argument '(\w+)'", str(e))
            if m:
                raise NunnError(f"{name}() has no option '{m.group(1)}'", line)
            raise NunnError(f"{name}() could not use those values", line)
        except (ValueError, AttributeError, LookupError, ArithmeticError) as e:
            domain = " (math domain error)" if name in ("sqrt", "log") else ""
            raise NunnError(f"{name}() could not use those values{domain}", line)
    wrapped.built_in = name
    return wrapped

def _digit(c):
    """0 to 9 for a digit of the nine scripts from Devanagari to Malayalam, whose digits are
    128 apart in Unicode, or of Urdu; -1 for other characters."""
    n = ord(c)
    if 0x966 <= n < 0xD70 and (n - 0x966) % 128 < 10: return (n - 0x966) % 128
    return n - 0x6F0 if 0x6F0 <= n < 0x6FA else -1

def _written(kind, what):
    """int("12") and float("1.5"): the text must be a number as it is written in Nunn or
    JSON (Python also takes 1_000), in the digits 0 to 9 or those of an Indian script."""
    def f(x):
        if isinstance(x, str):
            t = "".join(chr(48 + _digit(c)) if _digit(c) >= 0 else c for c in x.strip())
            if not re.fullmatch(what, t, re.A | re.I):
                raise TensorError(f"{show_inner(x)} is not a {'whole ' if kind is int else ''}number")
            return kind(t)
        return kind(x)
    return f

_int = _written(int, r"[+-]?\d+")
_float = _written(float, r"[+-]?(\d+\.?\d*(e[+-]?\d+)?|\.\d+(e[+-]?\d+)?|inf|infinity|nan)")

def _round(x, n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"the number of decimals must be a whole number, not a {type_name(n)}")
    if n and isinstance(x, float): return _inf(lambda y: round(y, n), math.copysign(math.inf, x))(x)
    return round(x, n) if n else round(x)

def _has(m, k):
    if isinstance(m, dict): return is_key(k) and k in m
    if isinstance(m, list) or isinstance(m, str) and isinstance(k, str): return k == k and k in m
    raise BadArgs()

def is_key(k): return isinstance(k, (str, int, float)) and not isinstance(k, bool)

def put_out(s):
    """Writes to the output, or ends the program: quietly when nobody reads any more (`| head`)."""
    try:
        sys.stdout.write(s)
        if not s: sys.stdout.flush()
    except OSError as e:
        if not isinstance(e, BrokenPipeError):
            print("Error: the output could not be written\n  Hint: is the disk full?", file=sys.stderr, flush=True)
        os._exit(141 if isinstance(e, BrokenPipeError) else 1)   # 128 + SIGPIPE, as a shell shows it

def _plain_number(x): return isinstance(x, (int, float)) and not isinstance(x, bool)

def _sum(xs):
    """The sum, with the part each addition rounds away kept apart and added at the end
    (Neumaier), so that [1e16, 1, -1e16] gives 1. Written out because Python's own sum()
    does this only from 3.12 on."""
    xs = list(xs)
    if not any(isinstance(x, float) for x in xs) or not all(map(_plain_number, xs)):
        t = 0
        for x in xs:
            if not _plain_number(x) and not isinstance(x, Quantity): raise BadArgs()
            t = t + x
        return t
    s, lost = 0.0, 0.0
    for x in map(float, xs):
        t = s + x
        lost += (s - t) + x if abs(s) >= abs(x) else (x - t) + s
        s = t
    return s + lost if math.isfinite(lost) else s

def _norm(xs):
    if not all(map(_plain_number, list(xs))): raise BadArgs()
    xs = [float(x) for x in xs]
    s = _sum([x * x for x in xs])
    top = max(map(abs, xs), default=0.0)
    if (math.isinf(s) or s < 1e-280) and 0 < top < math.inf:   # the squares left f64's range
        return top * math.sqrt(_sum([(x / top) * (x / top) for x in xs]))
    return math.sqrt(s)

def _extreme(name, better):
    """max() and min(): not-a-number anywhere gives not-a-number, as on tensors."""
    def f(*a):
        xs = a[0] if len(a) == 1 else a
        for x in xs:
            if isinstance(x, float) and x != x and all(isinstance(y, (int, float)) for y in xs): return x
        return better(xs)
    return f

def _inf(fn, over):
    """exp(710) is infinite and sin of infinity is not a number, as in compiled code."""
    def f(x):
        try: return fn(x)
        except OverflowError: return over
        except ValueError: return math.nan
    return f

BUILTINS = {
    "print": lambda *a: put_out(" ".join(show(x) for x in a) + "\n"),
    "len": len, "abs": abs, "min": _extreme("min", min), "max": _extreme("max", max),
    "sum": _sum, "sqrt": lambda x: x.sqrt() if isinstance(x, Quantity) else math.sqrt(x),
    "value": lambda q: q.amount() if isinstance(q, Quantity) else q,
    "unit": lambda q: q.unit_text() if isinstance(q, Quantity) else "", "sin": _inf(math.sin, math.nan), "cos": _inf(math.cos, math.nan),
    "tan": _inf(math.tan, math.nan), "log": lambda x: math.log(x), "exp": _inf(math.exp, math.inf), "floor": math.floor,
    "ceil": math.ceil, "round": lambda x, n=0: _round(x, n),
    "text": show, "int": _int, "float": _float, "type": type_name,
    "dot": None,    # Interpreter.dot: it is the operator ·
    "sizeof": lambda v: Quantity(value_size(v), UNITS["B"][1], "B", 1),
    "mean": lambda xs: (lambda t: (float(t) if isinstance(t, int) else t) / len(xs))(_sum(xs)),
    "keys": lambda m: list(m), "values": lambda m: list(m.values()),
    "has": _has,
    "norm": _norm,
}
def pick_unit(nbytes):
    for u in ("GB", "MB", "KB"):
        if nbytes >= UNITS[u][0]: return u
    return "B"

def _tensor_aware(name, plain):
    """sum, mean, max... work on lists, numbers and tensors alike."""
    def f(*a):
        if len(a) == 1 and isinstance(a[0], Tensor):
            if name in ("sqrt", "exp", "log", "abs", "relu", "softmax"):
                return T.apply(name, a[0])
            return T.reduce(name, a[0])
        if plain is None:
            raise TensorError(f"{name}() works on tensors")
        return plain(*a)
    return f

def _seed(n):
    T.need_numpy()
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise TensorError("this needs a whole number of 0 or more", "e.g. seed(42)")
    T.RNG = T.np.random.default_rng(n)

def _tensor_fn(kind):
    return lambda *a: T.make(kind, list(a), _rng())

def _rng():
    T.need_numpy()
    if getattr(T, "RNG", None) is None:
        T.RNG = T.np.random.default_rng(0)
    return T.RNG

def _need_tensor(fn):
    def f(t, *a, **kw):
        if not isinstance(t, Tensor):
            raise TensorError("this needs a tensor; make one with tensor([...])")
        return fn(t, *a, **kw)
    return f

def _argmax(xs):
    """Where the first largest is; not-a-number counts as largest, as in max() and on tensors."""
    best = max(range(len(xs)), key=lambda i: xs[i])
    if all(isinstance(x, (int, float)) for x in xs):
        return next((i for i, x in enumerate(xs) if x != x), best)
    return best

TENSOR_BUILTINS = {
    "tensor": lambda v, dtype=None: T.from_value(v, dtype),
    "zeros": _tensor_fn("zeros"), "ones": _tensor_fn("ones"), "eye": _tensor_fn("eye"),
    "rand": _tensor_fn("rand"), "seed": _seed,
    "reshape": _need_tensor(T.reshape), "quantize": _need_tensor(T.quantize),
    "dequantize": _need_tensor(T.dequantize),
    "transpose": _need_tensor(lambda t: Tensor(T.np.ascontiguousarray(t.real().T))),
    "hadamard": _need_tensor(T.hadamard),
    "conv": _need_tensor(T.conv), "pool": _need_tensor(T.pool), "concat": T.concat,
    "permute": _need_tensor(T.permute), "take": _need_tensor(T.take),
    "relu": _tensor_aware("relu", None), "softmax": _tensor_aware("softmax", None),
    "argmax": _tensor_aware("argmax", _argmax),
}
for _n in ("sum", "mean", "max", "min", "norm", "sqrt", "exp", "log", "abs"):
    BUILTINS[_n] = _tensor_aware(_n, BUILTINS[_n])
BUILTINS.update(TENSOR_BUILTINS)

def _need_media():
    if M is None:
        raise TensorError("images and audio need the numpy package in this prototype",
                          "install it with: pip install numpy")
    return M

def _media(fn_name):
    return lambda *a, **kw: getattr(_need_media(), fn_name)(*a, **kw)

def _typed(fn, kind, what):
    def f(v, *a):
        if not isinstance(v, kind):
            raise TensorError(f"this needs {what}, not a {type_name(v)}")
        return fn(v, *a)
    return f

def _text(fn):
    def f(t, *a):
        if not isinstance(t, str):
            raise TensorError(f"this needs text, not a {type_name(t)}")
        return fn(t, *a)
    return f

def _split(t, *seps):
    if len(seps) != 1:
        raise TensorError("this needs a text and what to split at", 'split(line, ","); words(t) splits at spaces')
    sep = seps[0]
    if not isinstance(sep, str):
        raise TensorError(f"what to split at must be text, not a {type_name(sep)}", 'words(t) splits at spaces')
    if not sep: raise TensorError("what to split at must not be empty", "loop over the text for its characters")
    return t.split(sep)

def _lines(t):
    """lines(): split at each "\n", "\r\n" or "\r" (not at the other characters Python's
    splitlines() takes as line ends); a break at the very end ends the last line."""
    out = t.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return out[:-1] if out[-1] == "" else out

def _char_kind(t):
    if len(t) != 1:
        raise TensorError(f"this needs one character, not text of length {len(t)}",
                          "pick one out with text[i]")
    return char_kind(t)

def _code(t):
    if len(t) != 1:
        raise TensorError(f"this needs one character, not text of length {len(t)}",
                          "pick one out with text[i]")
    return ord(t)

def _char(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"this needs a whole number, not a {type_name(n)}")
    if not (0 <= n <= 0x10FFFF) or 0xD800 <= n <= 0xDFFF:
        raise TensorError(f"{n} is not a Unicode character", "use a number from 0 to 1114111")
    return chr(n)

# the words after the program's name on the command line: python3 nunn.py prog.nn a b
PROGRAM_ARGS = []

def _trim(v, *a):
    if isinstance(v, str) and not a: return v.strip()
    if isinstance(v, Audio): return M.trim(v, *a)
    raise TensorError("trim(text) removes spaces at both ends; trim(audio, start, end) cuts audio")

def _join(items, sep=" "):
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise TensorError("join() needs a list of text, e.g. join([\"a\", \"b\"], \", \")")
    if not isinstance(sep, str):
        raise TensorError(f"what goes between the items must be text, not a {type_name(sep)}")
    return sep.join(items)

def _from_json(t):
    """from_json('{"a": [1, 2.5]}'): JSON to Nunn values (maps, lists, int, f64, bool, none)."""
    if not isinstance(t, str):
        raise TensorError(f"this needs text, not a {type_name(t)}")
    def no_constant(_):
        raise ValueError("NaN and Infinity are not JSON")
    def fix(v, deep=1):   # whole numbers past 64 bits become decimals; lone surrogates are mistakes
        if deep > 900: raise ValueError("nested too deeply")   # as in compiled code (json.rs)
        if isinstance(v, bool) or v is None or isinstance(v, float): return v
        if isinstance(v, int): return v if -2 ** 63 <= v < 2 ** 63 else float(v)
        if isinstance(v, str):
            if any(0xD800 <= ord(c) <= 0xDFFF for c in v): raise ValueError("lone surrogate")
            return v
        if isinstance(v, list): return [fix(x, deep + 1) for x in v]
        return {fix(k): fix(x, deep + 1) for k, x in v.items()}
    try:
        if T.nested(t): raise ValueError("nested too deep")
        return fix(json.loads(t, parse_constant=no_constant))
    except (ValueError, RecursionError):
        raise TensorError("this is not valid JSON", 'JSON looks like {"name": [1, 2.5, true, null]}')

def _bits(x):
    """bits(x): the 64 bits of a decimal (IEEE 754) as a whole number, like Rust's to_bits."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TensorError(f"this needs a number, not a {type_name(x)}")
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]

def _from_bits(n):
    """from_bits(n): the decimal whose 64 bits are n (the other way from bits)."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"this needs a whole number, not a {type_name(n)}")
    if not -2 ** 63 <= n < 2 ** 63: raise TensorError("this needs a whole number of 64 bits")
    return struct.unpack("<d", struct.pack("<q", n))[0]

def _sleep(t):
    """sleep(200 ms): wait. It needs a time, so a bare number is a mistake."""
    if not isinstance(t, Quantity) or t.dims != UNITS["s"][1]:
        raise TensorError("this needs a time, e.g. sleep(200 ms)")
    time.sleep(max(0.0, t.value))

MEDIA_BUILTINS = {
    # files
    "read": _media("read"), "write": _media("write"), "exists": _media("exists"),
    # images
    "image": _media("image_from"),
    "gray": _typed(lambda i: M.gray(i), Image, "an image"),
    "resize": _typed(lambda i, w, h: M.resize(i, w, h), Image, "an image"),
    "crop": _typed(lambda i, x, y, w, h: M.crop(i, x, y, w, h), Image, "an image"),
    "flip": _typed(lambda i: M.flip(i), Image, "an image"),
    "pixels": _typed(lambda i: M.pixels(i), Image, "an image"),
    # audio
    "tone": _media("tone"), "silence": _media("silence"),
    "volume": _typed(lambda a, f: M.volume(a, f), Audio, "audio"),
    "mix": _typed(lambda a, b: M.mix(a, b), Audio, "audio"),
    "loudness": _typed(lambda a: M.loudness(a), Audio, "audio"),
    "samples": _typed(lambda a: M.samples(a), Audio, "audio"),
    "trim": _trim, "chunks": _media("chunks"),
    # text
    "words": _text(lambda t: re.findall(r"\S+", t)),
    "tokens": _text(lambda t: M.tokens(t)),
    "lines": _text(lambda t: _lines(t)),
    "split": _text(_split),
    "join": _join,
    "lower": _text(str.lower), "upper": _text(str.upper),
    "replace": _text(lambda t, a, b: t.replace(a, b)),
    "find": _text(lambda t, sub: t.find(sub)),
    "char_kind": _text(lambda t: _char_kind(t)),
    "code": _text(_code), "char": _char,
    "args": lambda: list(PROGRAM_ARGS),
    "files": _media("files"), "folders": _media("folders"), "delete": _media("delete"), "sleep": _sleep, "from_json": _from_json,
    "bits": _bits, "from_bits": _from_bits,
}
BUILTINS.update(MEDIA_BUILTINS)

def _need_store(fn):
    def f(st, *a, **kw):
        if not isinstance(st, Store):
            raise TensorError(f"this needs a store, not a {type_name(st)}",
                              "make one with store() or vectors(\"folder/\")")
        return fn(st, *a, **kw)
    return f

def _embed(v, dim=256):
    _need_media()
    return Tensor(VS.embed(v, dim))

def _get(st, i):
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(st):
        raise TensorError(f"no item {show(i)} in this store (it has {len(st)})")
    return st.values[i]

STORE_BUILTINS = {
    "store": lambda dim=256: (_need_media(), VS.Store(dim))[1],
    "vectors": lambda folder, words=64, piece=None, dim=256:
        (_need_media(), VS.from_folder(M.ROOT, folder, words, piece, dim))[1],
    "search": _need_store(lambda st, q, top=5, where=None, mode="hybrid", vector=None:
                          st.search(q, top, where, mode, vector)),
    "embed": _embed,
    "get": _need_store(_get),
}
BUILTINS.update(STORE_BUILTINS)

# ------------------------------------------------------------ sockets
# Local (Unix) sockets, for programs on one machine that talk to each other, such as the
# AIOS AI service and its apps. A socket is a whole number: listen() and connect() and
# accept() give one, the others take it. Messages are lines: send() writes one line,
# receive() reads one ("" once the other side has closed). Numbers count up from 1 in
# each run, the same in the interpreter, the IR machine and native code.
SOCKETS = {}          # number -> ["server", socket, [waiting connections], path] or ["conn", socket, bytes, None]
SOCKET_ROOT = ["."]   # the program's folder: relative paths start here

def _sock_path(p):
    import os
    if not isinstance(p, str):
        raise TensorError("a file path must be text, e.g. \"notes.txt\"")
    return os.path.join(SOCKET_ROOT[0], p)

SOCKET_COUNT = [0]

def _sock_new(kind, s, extra, path=None):
    n = SOCKET_COUNT[0] = SOCKET_COUNT[0] + 1
    SOCKETS[n] = [kind, s, extra, path]
    return n

def _sock_get(n, kind):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"this needs a whole number, not a {type_name(n)}")
    s = SOCKETS.get(n)
    if s is None or (kind and s[0] != kind):
        if kind == "server":
            raise TensorError(f"{n} is not a server", "use the number listen() gave")
        if kind == "conn":
            raise TensorError(f"{n} is not an open connection", "use the number connect() or accept() gave")
        raise TensorError(f"{n} is not open", "it may be closed already")
    return s

def _tcp_addr(p):
    """"tcp:HOST:PORT" -> (host, port) for the owner's own network (decision 131): HOST an
    IPv4 address on this machine (127.x) or a private network (10.x, 172.16-31.x,
    192.168.x), PORT 1-65535; None when p is not a tcp: address."""
    if not isinstance(p, str) or not p.startswith("tcp:"):
        return None
    host, _, port = p[4:].rpartition(":")
    parts = host.split(".")

    def num(x, most, digits):
        # plain decimal only: ASCII digits, no leading zero (the C library would read
        # "010" as octal, 8), no signs or spaces
        if not (1 <= len(x) <= digits) or any(c not in "0123456789" for c in x) or (len(x) > 1 and x[0] == "0"):
            return None
        v = int(x)
        return v if v <= most else None
    o = [num(x, 255, 3) for x in parts] if len(parts) == 4 else [None]
    pt = num(port, 65535, 5)
    ok = None not in o and pt is not None and pt >= 1
    if ok:
        ok = o[0] == 127 or o[0] == 10 or (o[0] == 172 and 16 <= o[1] <= 31) or (o[0] == 192 and o[1] == 168)
    if not ok:
        raise TensorError(f"{p} is not an address on this machine or the owner's own network",
                          "use tcp:HOST:PORT with HOST 127.x, 10.x, 172.16-31.x or 192.168.x")
    # the address as numbers, never the text given: nothing is left for a resolver to read
    return "%d.%d.%d.%d" % tuple(o), pt

def _listen(p):
    import os, socket, stat
    tcp = _tcp_addr(p)
    if tcp:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(tcp)
            s.listen(64)
        except OSError:
            s.close()
            raise TensorError(f"could not listen at {p}", "the address must be this machine's and the port free")
        return _sock_new("server", s, [], None)
    path = _sock_path(p)
    try:
        if stat.S_ISSOCK(os.stat(path).st_mode):
            os.remove(path)       # left over from an earlier run
    except OSError:
        pass
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.bind(path)
        s.listen(64)
    except (OSError, ValueError):
        s.close()
        raise TensorError(f"could not listen at {p}", "the folder must exist and the path be shorter than 108 bytes")
    return _sock_new("server", s, [], path)

NET_WAIT = 30   # seconds a net: connection waits for the other side before giving up

def _net_addr(p):
    """"net:HOST:PORT" -> (host, port) for a connection out to any machine (decision 153:
    the Data Gate's way to the internet; apps in petals have no network at all). HOST is
    a DNS name (letters, digits, '-' and '.') or an IPv4 address, PORT 1-65535; None when
    p is not a net: address."""
    if not isinstance(p, str) or not p.startswith("net:"):
        return None
    host, _, port = p[4:].rpartition(":")
    ok = (1 <= len(host) <= 253 and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-." for c in host.lower())
          and not host.startswith((".", "-")) and ".." not in host
          and 1 <= len(port) <= 5 and all(c in "0123456789" for c in port) and port[0] != "0" and int(port) <= 65535)
    if not ok:
        raise TensorError(f"{p} is not a host name and port", "use net:HOST:PORT, e.g. net:example.org:443")
    return host.lower(), int(port)

def _connect(p):
    import socket
    net = _net_addr(p)
    if net:
        try:
            infos = socket.getaddrinfo(net[0], net[1], type=socket.SOCK_STREAM)
        except (OSError, UnicodeError):
            infos = []
        for fam, typ, proto, _, addr in infos:
            s = socket.socket(fam, typ, proto)
            s.settimeout(10)
            try:
                s.connect(addr)
            except OSError:
                s.close()
                continue
            s.settimeout(NET_WAIT)
            return _sock_new("conn", s, b"")
        return 0     # a net: address that does not answer is no mistake of the program's
    tcp = _tcp_addr(p)
    if tcp:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(10)
        try:
            s.connect(tcp)
        except OSError:
            s.close()
            raise TensorError(f"nothing is listening at {p}", "start the server with listen() first")
        s.settimeout(None)
        return _sock_new("conn", s, b"")
    path = _sock_path(p)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(path)
    except (OSError, ValueError):
        s.close()
        raise TensorError(f"nothing is listening at {p}", "start the server with listen() first")
    return _sock_new("conn", s, b"")

def _accept(n):
    import socket
    s = _sock_get(n, "server")
    if s[2]:
        c = s[2].pop(0)
    else:
        s[1].setblocking(True)
        c, _ = s[1].accept()
    c.setblocking(True)
    # "limited": a program here that never reads its answer must not hold the server (190)
    return _sock_new("conn", c, b"", "limited" if c.family == socket.AF_UNIX else None)

def _waiting(n):
    s = _sock_get(n, None)
    if s[0] == "conn":
        # a whole line (or the end) has arrived, so receive() would not wait
        if b"\n" in s[2] or len(s[2]) >= MAX_LINE: return True
        before = s[1].gettimeout()
        s[1].setblocking(False)
        try:
            while True:
                got = s[1].recv(65536)
                if not got: return True
                s[2] += got
                if b"\n" in got or len(s[2]) >= MAX_LINE: return True
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True
        finally:
            s[1].settimeout(before)
    if s[2]: return True
    s[1].setblocking(False)
    try:
        c, _ = s[1].accept()
    except (BlockingIOError, InterruptedError):
        return False
    finally:
        s[1].setblocking(True)
    c.setblocking(True)
    s[2].append(c)
    return True

def _send_all(s, data):
    """All the bytes; false when the other side has gone or, on an accepted local connection,
    has not taken them all in NET_WAIT seconds."""
    before = s[1].gettimeout()
    if s[3] == "limited": s[1].settimeout(NET_WAIT)
    try:
        s[1].sendall(data)
        return True
    except OSError:
        return False
    finally:
        s[1].settimeout(before)

def _send(n, line):
    s = _sock_get(n, "conn")
    if not isinstance(line, str):
        raise TensorError(f"this needs text, not a {type_name(line)}")
    if "\n" in line:
        raise TensorError("a line cannot hold a newline", "send each line on its own")
    # false when the other side has gone: a program serving others must not be stopped
    # by one that hangs up
    return _send_all(s, line.encode("utf-8", "surrogatepass") + b"\n")

MAX_LINE = 1 << 20   # receive() gives a longer line in pieces of this many bytes

def _receive(n):
    s = _sock_get(n, "conn")
    buf = s[2]
    while b"\n" not in buf:
        if len(buf) >= MAX_LINE:
            s[2] = buf[MAX_LINE:]
            return buf[:MAX_LINE].decode("utf-8", "replace")
        try:
            got = s[1].recv(65536)
        except OSError:
            got = b""
        if not got:
            s[2] = b""
            return buf.decode("utf-8", "replace")
        buf += got
    i = buf.index(b"\n")
    s[2] = buf[i + 1:]
    return buf[:i].decode("utf-8", "replace")

def _send_bytes(n, data):
    """send_bytes(c, bytes): writes the bytes (whole numbers 0-255) as they are, no newline
    added; false when the other side has gone."""
    s = _sock_get(n, "conn")
    if not isinstance(data, list) or any(type(x) is not int or not 0 <= x <= 255 for x in data):
        raise TensorError("this needs a list of bytes (whole numbers 0 to 255)")
    return _send_all(s, bytes(data))

def _receive_bytes(n, most):
    """receive_bytes(c, n): up to n bytes (1 to 1 MiB) as they come, waiting for at least
    one; [] once the other side has closed (or a net: connection has been silent 30 s)."""
    s = _sock_get(n, "conn")
    if type(most) is not int or not 1 <= most <= MAX_LINE:
        raise TensorError("this needs a whole number of bytes from 1 to 1048576")
    if s[2]:
        out, s[2] = s[2][:most], s[2][most:]
        return list(out)
    try:
        got = s[1].recv(most)
    except OSError:
        got = b""
    return list(got)

def _close(n):
    s = _sock_get(n, None)
    for c in (s[2] if s[0] == "server" else []):
        c.close()
    s[1].close()
    if s[0] == "server" and s[3] is not None:
        import os
        try:
            os.remove(s[3])     # closing a server removes its socket file
        except OSError:
            pass
    del SOCKETS[n]

THREADS = [0]

def _threads(*a):
    """threads(): how many threads large products use in compiled code (every core
    unless NUNN_THREADS says otherwise); threads(n) sets it. Results never depend on it,
    so the interpreter only keeps the number."""
    import os
    if THREADS[0] == 0:
        env = os.environ.get("NUNN_THREADS", "").strip()
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        THREADS[0] = max(1, int(env)) if env.isdigit() else cores
    if len(a) > 1:
        raise BadArgs()
    if a:
        n = a[0]
        if isinstance(n, bool) or not isinstance(n, int):
            raise TensorError(f"this needs a whole number, not a {type_name(n)}")
        if n < 1:
            raise TensorError("this needs a whole number of 1 or more")
        THREADS[0] = n
    return THREADS[0]

def _sockets_reset():
    for n in list(SOCKETS):
        _close(n)
    SOCKET_COUNT[0] = 0

class BadArgs(Exception):
    """Wrong arguments for a built-in: "name() could not use those values", as in the runtime."""

def _args(n, fn):
    def f(*a):
        if len(a) != n:
            raise BadArgs()
        return fn(*a)
    return f

def _peer(n):
    """peer(c): the user (uid) the program at the other end of a connection runs as, from
    the kernel (SO_PEERCRED), so an app cannot claim to be another."""
    import socket as so, struct
    s = _sock_get(n, "conn")
    if s[1].family != so.AF_UNIX:
        return -1       # another machine: no uid to tell (pool.nn authenticates by its key)
    try:
        pid, uid, gid = struct.unpack("3i", s[1].getsockopt(so.SOL_SOCKET, so.SO_PEERCRED, struct.calcsize("3i")))
    except OSError:
        raise TensorError("the other side has gone", "ask peer() right after accept()")
    return uid

BUILTINS.update({k: _args(2 if k == "send" else 1, f) for k, f in {
    "listen": _listen, "connect": _connect, "accept": _accept, "waiting": _waiting,
    "send": _send, "receive": _receive, "close": _close, "peer": _peer}.items()})
BUILTINS.update({"send_bytes": _args(2, _send_bytes), "receive_bytes": _args(2, _receive_bytes)})

START = time.monotonic()

def _clock():
    """clock(): the time since the program started (a monotonic clock, in s): it never goes
    back, whatever the date is set to."""
    return Quantity(time.monotonic() - START, UNITS["s"][1], "s", 1)

BUILTINS["clock"] = _args(0, _clock)
BUILTINS["threads"] = _threads

# ---- 64-bit words (for cryptography and binary formats): two's complement, as compiled code
def _word(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"this needs a whole number, not a {type_name(n)}")
    if not -2**63 <= n < 2**63:
        raise TensorError("this needs a 64-bit whole number",
                          "compiled programs use 64-bit whole numbers")
    return n

def _signed64(n):
    return ((n + 2**63) % 2**64) - 2**63

def _shift(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"the shift needs a whole number, not a {type_name(n)}")
    if not 0 <= n <= 63:
        raise TensorError("the shift must be 0 to 63", "a 64-bit word has bits 0 to 63")
    return n

BUILTINS.update({
    "bit_and": _args(2, lambda a, b: _word(a) & _word(b)),
    "bit_or": _args(2, lambda a, b: _word(a) | _word(b)),
    "bit_xor": _args(2, lambda a, b: _word(a) ^ _word(b)),
    "bit_not": _args(1, lambda a: ~_word(a)),
    "shift_left": _args(2, lambda a, n: _signed64(_word(a) << _shift(n))),
    "shift_right": _args(2, lambda a, n: _signed64((_word(a) % 2**64) >> _shift(n))),
    "wrap_add": _args(2, lambda a, b: _signed64(_word(a) + _word(b))),
    "wrap_mul": _args(2, lambda a, b: _signed64(_word(a) * _word(b))),
})

def _file_sha512(p):
    """file_sha512(path): the SHA-512 of a file's bytes, as hexadecimal text (for checking
    signed model files at machine speed; aios/lotus/sha2.nn is the same algorithm)."""
    import hashlib, os
    path = M._path(p)
    if not os.path.isfile(path):
        raise TensorError(f"file not found: {p}", "paths start from the program's folder")
    h = hashlib.sha512()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1 << 16), b""):
            h.update(piece)
    return h.hexdigest()

def _random_bytes(n):
    """random_bytes(n): n bytes (0 to 255) from the operating system's random source,
    for keys and nonces (rand() is for simulations and is not secret)."""
    import os
    if isinstance(n, bool) or not isinstance(n, int):
        raise TensorError(f"this needs a whole number, not a {type_name(n)}")
    if not 0 <= n <= 1 << 20:
        raise TensorError("this needs 0 to 1048576 bytes")
    return list(os.urandom(n))

def _execute(*a):
    """execute(argv) or execute(argv, input): runs a program, with no shell and no PATH
    search, and gives [exit status, its output]: standard output then standard error,
    each cut at 1 MiB, bytes that are not UTF-8 as "\ufffd"; a signal is 128 + its
    number (decision 115). The program waits for nothing else: limits belong to the
    petal it runs in (aios-petal --cpu)."""
    import subprocess
    if not 1 <= len(a) <= 2:
        raise BadArgs()
    argv = a[0]
    if (not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv)
            or not argv[0].startswith("/") or any("\0" in x for x in argv)):
        raise TensorError('this needs a list of text starting with an absolute program path, e.g. execute(["/bin/ls", "/home"])')
    data = a[1] if len(a) == 2 else ""
    if not isinstance(data, str):
        raise TensorError(f"the input is text, not a {type_name(data)}")
    try:
        r = subprocess.run(list(argv), input=data.encode("utf-8"), capture_output=True)
    except OSError:
        raise TensorError(f"could not start {argv[0]}")
    cap = 1 << 20
    status = r.returncode if r.returncode >= 0 else 128 - r.returncode
    return [status, (r.stdout[:cap] + r.stderr[:cap]).decode("utf-8", "replace")]

BUILTINS.update({"file_sha512": _args(1, _file_sha512), "random_bytes": _args(1, _random_bytes)})
BUILTINS["execute"] = _execute

CONSTANTS = {"π": math.pi, "pi": math.pi, "τ": math.tau, "e": math.e, "∞": math.inf}

MAX_BITS = 4_000_000   # a whole number's bits: beyond these, one * takes seconds and all memory

def too_large(line):
    return NunnError("this whole number is too big: it has more than a million digits", line)

def too_long(r, line):
    return NunnError(f"this list would have {r.stop - r.start} items, more than the memory holds", line,
                     "a loop over the range itself needs no list: for i in 1..n { ... }")

class Interpreter:
    def __init__(self):
        base = Env()  # built-ins live one level up, so programs may reuse their names
        for k, v in CONSTANTS.items():
            base.vars[k], base.mut[k] = v, False
        for k, f in BUILTINS.items():
            base.vars[k], base.mut[k] = _builtin(f, k), False
        # built-ins that only look at a value: no copy is made for them outside a task (in one,
        # copies count against its memory), or len(xs) would take as long as copying xs
        self.lookers = {base.vars[k] for k in ("len", "has", "type")}
        self.globals = Env(base)
        self.sums = set()  # (variable, line) of every ∑ worked out, for the hint when one is used after it
        self.regions = []  # active task regions, innermost last
        base.vars["memory_used"], base.mut["memory_used"] = self.memory_used, False
        base.vars["power_mode"], base.mut["power_mode"] = self.power_mode, False
        base.vars["dot"], base.mut["dot"] = self.dot, False
        base.vars["push"], base.mut["push"] = "push", False  # handled in eval: they change their argument
        base.vars["remove"], base.mut["remove"] = "remove", False
        base.vars["add"], base.mut["add"] = "add", False
        self.base = base
        self.modules = {}        # path -> Module, so each file runs once
        self.sources = {}        # a module's names (id of its Env) -> its file's name and lines
        self.loading = []        # import chain, to catch circular imports
        self.root = "."          # folder of the main program; module paths start here
        self.changing = {}       # which loops may change what they go through (may_change)
        self.outer = None        # changed_outside() of the program; None: values given to functions are always copied
        self.last_fresh = None   # the newest value made by a built-in, which needs no copy

    def memory_used(self, line):
        r = self.regions[-1] if self.regions else None
        return Quantity(r["used"] if r else 0, UNITS["B"][1], "B", 1)

    def power_mode(self, line):
        for r in reversed(self.regions):
            if r["power"]: return r["power"]
        return "balanced"

    def dot(self, line, *args):
        """dot(a, b) is a · b, for all it works on."""
        if len(args) != 2: raise NunnError("dot() could not use those values", line)
        return self.binop("·", *args, line)
    memory_used.built_in, power_mode.built_in, dot.built_in = "memory_used", "power_mode", "dot"

    def alloc(self, nbytes, line):
        for r in self.regions:
            r["used"] += nbytes
            if r["budget"] is not None and r["used"] > r["budget"]:
                need = show(Quantity(r["used"], UNITS["B"][1]).to(*UNITS[pick_unit(r["used"])], pick_unit(r["used"])))
                have = show(Quantity(r["budget"], UNITS["B"][1]).to(*UNITS[pick_unit(r["budget"])], pick_unit(r["budget"])))
                raise NunnError(f"task '{r['name']}' went over its memory budget ({need} needed, {have} allowed)",
                                 line, "raise the budget, or process the data in smaller pieces")

    def own(self, node, val, line):
        """Bind a value: copy it unless it is already brand-new (value semantics)."""
        if node[0] in FRESH or not isinstance(val, (list, dict, Record, Tensor, Store)):
            return val
        if val is self.last_fresh:  # just made by a built-in or a record constructor: nobody else has it
            self.last_fresh = None
            return val
        val = copy_value(val)
        if self.regions: self.alloc(heap_size(val), line)
        return val

    def lend(self, node, val, env, line, f):
        """A value for a parameter of f. The parameter never changes; when the caller's variable
        cannot change either while f runs, and no function inside f keeps it, it needs no copy."""
        if isinstance(val, (list, dict, Record)):
            root = root_of(node)
            if root[0] == "name" and root[2] not in self.outer and "*" not in self.outer:
                if f.nests is None: f.nests = has_function(f.body)
                owner = env.find(root[2])
                if not f.nests and not isinstance(owner.vars[root[2]], Module): return val
        return self.own(node, val, line)

    def give_back(self, node, env, line):
        """What return gives: a copy of what others may hold (a parameter, a variable from outside);
        a variable that ends with this call needs none, neither here nor where it is bound."""
        val = self.eval(node, env)
        if self.outer is None or self.regions or not isinstance(val, (list, dict, Record)): return val
        root = root_of(node)
        if root[0] != "name": return val
        while root[2] not in env.vars and not env.is_fn: env = env.parent
        own = env.mut.get(root[2]) is not None      # let and var; None: a parameter, a loop's variable, or not here
        while own and not env.is_fn: env = env.parent
        if own and env.is_fn.nests is None: env.is_fn.nests = has_function(env.is_fn.body)
        if not own or env.is_fn.nests: val = copy_value(val)
        self.last_fresh = val
        return val

    def check_mutable(self, node, env, line, what):
        root = node
        while root[0] in ("index", "field"):
            root = root[2]
        if root[0] != "name":
            raise NunnError(f"{what} needs a variable to change", line)
        owner = env.find(root[2])
        if owner and not owner.mut[root[2]]:
            raise let_error(root[2], owner, line)

    def run(self, prog):
        last, self.globals.body = None, prog
        self.outer = set()
        changed_outside(prog, self.outer)
        for st in prog:
            last = self.exec(st, self.globals)
        return last

    def exec_block(self, body, env):
        env.body = body
        for st in body:
            self.exec(st, env)

    def exec(self, st, env):
        kind, line = st[0], st[1]
        if kind == "expr":
            return self.eval(st[2], env)
        if kind == "decl":
            _, _, name, e, mut, typ = st
            if name in env.vars:
                raise NunnError(f"'{name}' is already declared here", line,
                                 f"use {name} = ... to change it (declare it with var)")
            val = self.own(e, self.eval(e, env), line)
            val = self.check_type(val, typ, name, line, place=True)
            env.vars[name], env.mut[name] = val, mut
            if typ: env.types[name] = typ
            return None
        if kind == "assign":
            target, val = st[2], self.own(st[3], self.eval(st[3], env), line)
            if target[0] == "name":
                name = target[2]; owner = env.find(name)
                if not owner:
                    raise NunnError(f"'{name}' has not been declared", line,
                                     f"declare it first: var {name} = ...")
                if not owner.mut[name]:
                    raise let_error(name, owner, line)
                owner.vars[name] = self.check_type(val, owner.types.get(name), name, line, place=True)
            elif target[0] == "field":
                self.check_mutable(target, env, line, "changing a field")
                obj = self.eval(target[2], env)
                if isinstance(obj, Module):
                    raise NunnError(f"cannot change '{target[3]}' inside module {obj.name}", line)
                self.field_of(obj, target[3], line)  # checks the field exists
                obj.fields[target[3]] = self.check_field_type(obj.rtype, target[3], val, line)
            else:
                self.check_mutable(target, env, line, "changing an item")
                lst, declared = self.place(target[2], env)
                idx = self.eval(target[3], env)
                if isinstance(lst, Tensor):
                    try: T.set_index(lst, idx, val)
                    except TensorError as err: raise NunnError(err.msg, line, err.hint)
                    return None
                base, args = split_type(declared or "")
                where = f"'{self.place_text(target[2])}'"
                if isinstance(lst, dict):
                    self.check_key(idx, line)
                    if base == "map" and args:
                        self.check_type(idx, args[0], "", line, f"the key {show_inner(idx)} in {where}")
                        val = self.check_type(val, args[1], "", line, f"the value for {show_inner(idx)} in {where}")
                    if idx not in lst: self.alloc(16, line)
                    lst[idx] = val
                    return None
                if isinstance(lst, str):
                    raise NunnError("text cannot change in place", line,
                                    "make a new one, e.g. with replace(), or keep a list of its characters")
                self.check_index(lst, idx, line)
                if base == "list" and args:
                    val = self.check_type(val, args[0], "", line, f"item {idx} of {where}")
                lst[idx] = val
            return None
        if kind in ("fn", "task") and st[2] in env.vars:
            raise NunnError(f"'{st[2]}' is already declared here", line, "give one of the two another name")
        if kind == "fn":
            env.vars[st[2]], env.mut[st[2]] = Function(st[2], st[3], st[4], env, st[5], st[6]), False
            return None
        if kind == "task":
            env.vars[st[2]], env.mut[st[2]] = Task(st[2], st[3], st[5], env, st[4], st[6], st[7]), False
            return None
        if kind == "record":
            if st[2] in env.vars:
                raise NunnError(f"'{st[2]}' is already declared here", line)
            env.vars[st[2]], env.mut[st[2]] = RecordType(st[2], st[3], env), False
            return None
        if kind == "import":
            if st[3] in env.vars:
                raise NunnError(f"'{st[3]}' is already declared here", line,
                                 f"import it under another name: import {st[2]} as other")
            env.vars[st[3]], env.mut[st[3]] = self.load_module(st[2], line), False
            return None
        if kind == "return":
            raise ReturnSignal(None if st[2] is None else self.give_back(st[2], env, line), line)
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
                    raise NunnError("this loop ran 10 million times and was stopped", line,
                                     "check that the loop condition eventually becomes false")
                try: self.exec_block(st[3], Env(env))
                except BreakSignal: break
                except ContinueSignal: continue
            return None
        if kind == "for":
            for item in self.loop_items(st[3], env, line, st[4]):
                inner = Env(env); inner.vars[st[2]], inner.mut[st[2]] = item, None
                try: self.exec_block(st[4], inner)
                except BreakSignal: break
                except ContinueSignal: continue
            return None
        raise NunnError(f"unknown statement {kind}", line)

    def may_change(self, body, name):
        """Can these statements change the inside of the variable `name`: an item or field set,
        push(), remove(), add(), or a call of a function that is not built in?"""
        key = id(body), name
        if key not in self.changing:
            def walk(x):
                if not isinstance(x, (tuple, list)): return False
                if len(x) > 2 and x[0] == "assign" and x[2][0] != "name" or len(x) > 3 and x[0] == "call":
                    place = x[2]
                    if x[0] == "call":
                        if place[0] != "name" or place[2] not in self.base.vars: return True
                        place = x[3][0] if place[2] in ("push", "remove", "add") and x[3] else ("none",)
                    while place[0] in ("index", "field"): place = place[2]
                    if place[0] == "name" and place[2] == name: return True
                return any(walk(y) for y in x)
            self.changing[key] = walk(body), body   # (the body too, so its id stays its own)
        return self.changing[key][0]

    def range_of(self, e, env):
        """The numbers of a..b, both ends included as in mathematics, without a list of them."""
        a, b = self.eval(e[2], env), self.eval(e[3], env)
        if not isinstance(a, int) or not isinstance(b, int):
            raise NunnError("ranges need whole numbers, like 1..10", e[1])
        self.alloc(24 + 8 * max(0, b + 1 - a), e[1])
        return range(a, b + 1)

    def loop_items(self, e, env, line, body):
        """What a loop goes through; a range is counted through, never made into a list. A loop
        that changes the list it goes through still sees the list as it was at the start, as in
        compiled code: a copy is made when its body could change it."""
        if e[0] == "range": return self.range_of(e, env)
        items = self.eval(e, env)
        root = e
        while root[0] in ("index", "field"): root = root[2]
        if root[0] == "name" and isinstance(items, (list, dict)):
            owner = env.find(root[2])
            if owner and owner.mut.get(root[2]) and self.may_change(body, root[2]): items = copy_value(items)
        if isinstance(items, dict): return list(items)  # a map loops over its keys
        if isinstance(items, Tensor):
            return [T.index(items, i) for i in range(len(items))]  # a tensor loops over its rows
        if not isinstance(items, (list, str)):
            raise NunnError(f"cannot loop over a {type_name(items)}", line,
                             "loop over a list, text or range like 1..10")
        return items

    def place(self, node, env):
        """A place that can change (a variable, an item, a field): its value, and its declared
        type or None: xs -> list<f64>, xs[0] -> f64, m["k"] -> int. Worked out together, so
        that next() in xs[next()].items[0] = 1 runs once."""
        if node[0] == "index":
            obj, typ = self.place(node[2], env)
            value = self.item_of(obj, self.eval(node[3], env), node[1])
            base, args = split_type(typ or "")
            return value, args[-1] if args and base in ("list", "map") else None
        if node[0] == "field":
            obj, _ = self.place(node[2], env)
            types = {f: t for f, t, _ in obj.rtype.fields} if isinstance(obj, Record) else {}
            return self.field_of(obj, node[3], node[1]), types.get(node[3])
        owner = env.find(node[2]) if node[0] == "name" else None
        return self.eval(node, env), owner.types.get(node[2]) if owner else None

    def item_of(self, lst, idx, line):
        if isinstance(lst, Tensor):
            try: return T.index(lst, idx)
            except TensorError as err: raise NunnError(err.msg, line, err.hint)
        if isinstance(lst, dict):
            if not is_key(idx) or idx not in lst:
                by_text = {str(k): k for k in lst}
                close = difflib.get_close_matches(str(idx), list(by_text), n=1)
                raise NunnError(f"{show_inner(idx)} is not in the map", line,
                                 f"did you mean {show_inner(by_text[close[0]])}?" if close
                                 else "check first with has(map, key)")
            return lst[idx]
        self.check_index(lst, idx, line)
        return lst[idx]

    def place_text(self, node):
        """A place as written, for messages: xs, p.items, grid[…]."""
        if node[0] == "name": return node[2]
        if node[0] == "field": return f"{self.place_text(node[2])}.{node[3]}"
        if node[0] == "index": return f"{self.place_text(node[2])}[…]"
        return "it"

    def check_type(self, val, typ, name, line, who=None, place=False):
        """Checks a value against its declared type and returns it (tensors are
        stored as the declared number type). `who` names the value in messages when
        it is not a plain variable: a parameter, a result, a list item. A whole number
        kept in a variable, parameter or result declared f64/f32 (`place`) becomes a
        decimal, as it does in compiled code."""
        if not typ: return val
        decl = who is None  # a let/var or field: hints may suggest how to declare it
        who = who or f"'{name}'"
        base, args = split_type(typ)
        if base in TENSOR_TYPES or isinstance(val, Tensor):
            if not isinstance(val, Tensor):
                raise NunnError(f"{who} should be a {base} but this is a {type_name(val)}", line,
                                 "make one with tensor([...]), zeros(...) or ones(...)")
            if base not in TENSOR_TYPES:
                raise NunnError(f"{who} should be {type_text(typ)} but this is a tensor", line)
            try:
                return T.check_shape(val, base, args)
            except TensorError as err:
                raise NunnError(f"{who}: {err.msg}", line, err.hint)
        if base in KINDS:
            got = val.dims if isinstance(val, Quantity) else ZERO
            if got != KINDS[base] or not isinstance(val, (Quantity, int, float)) or isinstance(val, bool):
                what = describe(got) if isinstance(val, (Quantity, int, float)) and not isinstance(val, bool) \
                    else f"a {type_name(val)}"
                raise NunnError(f"{who} should be a {base.lower()} but this is {what}", line,
                                 "check the units on the right-hand side" if decl else "check the units of the value")
            return val
        if base[:1].isupper():  # a record type
            got = val.rtype.name if isinstance(val, Record) else type_name(val)
            if got != base:
                raise NunnError(f"{who} should be a {base} but this is a {got}", line)
            return val
        if isinstance(val, Quantity) and base in ("int", "f64", "f32"):
            raise NunnError(f"{who} should be a plain {base} but this is a {describe(val.dims)}", line,
                             f"declare it as let {name}: {describe(val.dims).capitalize()} = ..." if decl
                             else f"pass a plain number, or change the type to {describe(val.dims).capitalize()}")
        ok = {"int": isinstance(val, int) and not isinstance(val, bool),
              "f64": isinstance(val, (int, float)) and not isinstance(val, bool),
              "f32": isinstance(val, (int, float)) and not isinstance(val, bool),
              "text": isinstance(val, str), "bool": isinstance(val, bool),
              "list": isinstance(val, list), "map": isinstance(val, dict)}.get(base, True)
        if not ok:
            raise NunnError(f"{who} should be {type_text(typ)} but got {type_name(val)}", line)
        if base == "list" and args and not items_fit(val, args[0]):  # list<T>: every item
            for i, item in enumerate(val):
                self.check_type(item, args[0], f"{name}[{i}]", line, f"item {i} of {who}")
        if base == "map" and args:   # map<K, V>: every key and value
            for k, item in val.items():
                self.check_type(k, args[0], name, line, f"the key {show_inner(k)} in {who}")
                self.check_type(item, args[1], name, line, f"the value for {show_inner(k)} in {who}")
        if place and base in ("f64", "f32") and isinstance(val, int):
            return float(val)
        return val

    def check_index(self, lst, idx, line):
        if not isinstance(lst, (list, str)):
            raise NunnError(f"cannot index into a {type_name(lst)}", line)
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise NunnError("list positions must be whole numbers", line,
                            "to copy a part, push() the items you want in a loop" if isinstance(idx, list) else None)
        if not -len(lst) <= idx < len(lst):
            raise NunnError(f"position {idx} is outside the list (it has {len(lst)} items)", line,
                             f"positions start at 0, so the last one is {len(lst) - 1}" if len(lst) else
                             "it is empty: look at len(...) first")

    def truthy(self, v, line):
        if isinstance(v, bool): return v
        raise NunnError(f"a condition must be true or false, not {type_name(v)}", line,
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
                raise NunnError(f"cannot convert a {type_name(v)} to {e[5]}", line,
                                 "only quantities with units can be converted")
            try: return v.to(e[3], e[4], e[5])
            except UnitError as err: raise NunnError(err.msg, line, err.hint)
        if kind == "name":
            owner = env.find(e[2])
            if owner: return owner.vars[e[2]]
            if (e[2], line) in self.sums:
                raise NunnError(f"'{e[2]}' has not been declared", line, "∑ adds only what comes right after "
                                f"its brackets: write ∑({e[2]} in ...) ({e[2]} * 2)")
            if env.comes_later(e[2], line):
                raise NunnError(f"'{e[2]}' has not been declared", line, "it is declared further down: this line must come after it")
            if e[2] in HABITS:
                raise NunnError(f"'{e[2]}' has not been declared", line, HABITS[e[2]])
            close = difflib.get_close_matches(e[2], env.all_names(), n=1)
            raise NunnError(f"'{e[2]}' has not been declared", line,
                             f"did you mean '{close[0]}'?" if close else f"declare it first: let {e[2]} = ...")
        if kind == "map":
            m = {}
            for knode, vnode in e[2]:
                k = self.eval(knode, env)
                self.check_key(k, line)
                m[k] = self.own(vnode, self.eval(vnode, env), line)
            self.alloc(48 + 16 * len(m), line)
            return m
        if kind == "field":
            obj = self.eval(e[2], env)
            return self.field_of(obj, e[3], line)
        if kind == "list":
            items = [self.own(x, self.eval(x, env), line) for x in e[2]]
            self.alloc(24 + 8 * len(items), line)
            return items
        if kind == "range":
            r = self.range_of(e, env)
            try: return list(r)
            except MemoryError: raise too_long(r, line)
        if kind == "sum":
            total = 0
            for item in self.loop_items(e[3], env, line, e[4]):
                inner = Env(env); inner.vars[e[2]], inner.mut[e[2]] = item, None
                total = self.binop("+", total, self.eval(e[4], inner), line)
            self.sums.add((e[2], line))
            return total
        if kind == "index":
            return self.item_of(self.eval(e[2], env), self.eval(e[3], env), line)
        if kind == "un":
            v = self.eval(e[3], env)
            if e[2] == "not": return not self.truthy(v, line)
            return self.negate(v, line)
        if kind == "bin":
            op = e[2]
            if op == "and":
                return self.truthy(self.eval(e[3], env), line) and self.truthy(self.eval(e[4], env), line)
            if op == "or":
                return self.truthy(self.eval(e[3], env), line) or self.truthy(self.eval(e[4], env), line)
            result = self.binop(op, self.eval(e[3], env), self.eval(e[4], env), line)
            if self.regions and isinstance(result, (list, str)):
                self.alloc(heap_size(result) if isinstance(result, str) else 24 + 8 * len(result), line)
            return result
        if kind == "call":
            f = self.eval(e[2], env)
            named = e[4] if len(e) > 4 else []
            if f == "remove":
                if len(e[3]) != 2 or named:
                    raise NunnError("remove() takes a map and a key", line, 'e.g. remove(ages, "ravi")')
                self.check_mutable(e[3][0], env, line, "remove()")
                m, k = self.eval(e[3][0], env), self.eval(e[3][1], env)
                if not isinstance(m, dict):
                    raise NunnError(f"remove() needs a map, not a {type_name(m)}", line)
                if not is_key(k) or k not in m:
                    raise NunnError(f"{show_inner(k)} is not in the map", line)
                del m[k]
                return None
            if f == "add":
                # add(store, value, details?, vector: t) changes its store, like push()
                if not 2 <= len(e[3]) <= 3 or any(k != "vector" for k, _ in named):
                    raise NunnError("add() takes a store, a value and optional details", line,
                                     'e.g. add(docs, "some text", {"source": "notes.txt"})')
                self.check_mutable(e[3][0], env, line, "add()")
                st = self.eval(e[3][0], env)
                if not isinstance(st, Store):
                    raise NunnError(f"add() needs a store, not a {type_name(st)}", line,
                                     "make one with: var docs = store()")
                vals = [self.own(a, self.eval(a, env), line) for a in e[3][1:]]
                vec = self.eval(named[0][1], env) if named else None
                before = st.nbytes
                try:
                    i = st.add(*vals, vector=vec)
                except MediaError as err:
                    raise NunnError(f"add(): {err.msg}", line, err.hint)
                self.alloc(st.nbytes - before, line)
                return i
            if f == "push":
                if len(e[3]) != 2:
                    raise NunnError("push() takes a list and a value", line, "e.g. push(items, 5)")
                self.check_mutable(e[3][0], env, line, "push()")
                lst, declared = self.place(e[3][0], env)
                if not isinstance(lst, list):
                    raise NunnError(f"push() needs a list, not a {type_name(lst)}", line)
                v = self.own(e[3][1], self.eval(e[3][1], env), line)
                base, args = split_type(declared or "")
                if base == "list" and args:
                    v = self.check_type(v, args[0], "", line,
                                        f"the item pushed onto '{self.place_text(e[3][0])}'")
                self.alloc(8, line)
                lst.append(v)
                return None
            looks = (callable(f) and not self.regions and f in self.lookers
                     and (len(e[3]) < 2 or not self.may_change(e[3], None)))
            if isinstance(f, Function) and not isinstance(f, Task) and not self.regions and self.outer is not None:
                args = [self.lend(a, self.eval(a, env), env, line, f) for a in e[3]]
                kw = {k: self.lend(n, self.eval(n, env), env, line, f) for k, n in named}
            else:
                args = [self.eval(a, env) if looks else self.own(a, self.eval(a, env), line) for a in e[3]]
                kw = {k: self.own(n, self.eval(n, env), line) for k, n in named}
            if isinstance(f, RecordType):
                return self.construct(f, args, kw, line)
            if isinstance(f, Function):
                args = self.bind_named(f, args, kw, line)
            elif kw and not callable(f):
                raise NunnError("this does not take named values", line)
            if isinstance(f, Task):
                return self.call_task(f, args, line)
            if isinstance(f, Function):
                return self.call_function(f, args, line)
            if callable(f):
                if f in (self.memory_used, self.power_mode) and (args or kw):
                    raise NunnError(f"{f.built_in}() could not use those values", line)
                result = f(line, *args, **kw)
                if not any(result is a for a in args):
                    self.last_fresh = result
                    if isinstance(result, (Tensor, Image, Audio)):
                        self.alloc(result.nbytes, line)
                return result
            raise NunnError(f"a {type_name(f)} is not a function", line)
        raise NunnError(f"unknown expression {kind}", line)

    # ---- records
    def construct(self, rt, args, kw, line):
        if len(args) > len(rt.fields):
            raise NunnError(f"{rt.name} has {len(rt.fields)} field(s) but got {len(args)} values", line)
        names = [f[0] for f in rt.fields]
        for k in kw:
            if k not in names:
                close = difflib.get_close_matches(k, names, n=1)
                raise NunnError(f"{rt.name} has no field '{k}'", line,
                                 f"did you mean '{close[0]}'?" if close else "fields: " + ", ".join(names))
        values = {}
        for i, (fname, ftype, default) in enumerate(rt.fields):
            if i < len(args):
                if fname in kw:
                    raise NunnError(f"'{fname}' is given twice", line)
                v = args[i]
            elif fname in kw:
                v = kw[fname]
            elif default is not None:
                try: v = self.eval(default, rt.env)
                except NunnError as err:
                    self.say_where(err, rt.env)
                    raise
            else:
                raise NunnError(f"{rt.name} needs a value for '{fname}'", line,
                                 f"e.g. {rt.name}({', '.join(f'{n}: ...' for n in names)})")
            values[fname] = self.check_field_type(rt, fname, v, line)
        rec = Record(rt, values)
        self.alloc(24 + 8 * len(values), line)
        self.last_fresh = rec
        return rec

    def check_field_type(self, rt, fname, v, line):
        for name, ftype, _ in rt.fields:
            if name == fname:
                return self.check_type(v, ftype, f"{rt.name}.{fname}", line)
        return v

    def field_of(self, obj, name, line):
        if isinstance(obj, Store):
            if name == "dim": return obj.dim
            if name == "count": return len(obj)
            raise NunnError(f"a store has no field '{name}'", line, "fields: dim, count")
        if isinstance(obj, Image):
            fields = {"width": obj.width, "height": obj.height, "channels": obj.channels,
                      "mode": M.MODES.get(obj.channels)}
            if name in fields: return fields[name]
            raise NunnError(f"an image has no field '{name}'", line, "fields: width, height, channels, mode")
        if isinstance(obj, Audio):
            if name == "duration": return Quantity(obj.seconds, UNITS["s"][1], "s", 1)
            if name == "rate": return Quantity(obj.rate, UNITS["Hz"][1], "Hz", 1)
            if name == "channels": return obj.channels
            if name == "frames": return obj.frames
            raise NunnError(f"audio has no field '{name}'", line, "fields: duration, rate, channels, frames")
        if isinstance(obj, Tensor):
            try: return T.field(obj, name)
            except TensorError as err: raise NunnError(err.msg, line, err.hint)
        if isinstance(obj, Record):
            if name in obj.fields:
                return obj.fields[name]
            close = difflib.get_close_matches(name, list(obj.fields), n=1)
            raise NunnError(f"{obj.rtype.name} has no field '{name}'", line,
                             f"did you mean '{close[0]}'?" if close else "fields: " + ", ".join(obj.fields))
        if isinstance(obj, Module):
            if name in obj.env.vars and not name.startswith("_"):
                return obj.env.vars[name]
            public = [n for n in obj.env.vars if not n.startswith("_")]
            if name in obj.env.vars:
                raise NunnError(f"'{name}' is private to module {obj.name}", line,
                                 "names starting with _ are not visible outside their file")
            close = difflib.get_close_matches(name, public, n=1)
            raise NunnError(f"module {obj.name} has no '{name}'", line,
                             f"did you mean '{close[0]}'?" if close else None)
        raise NunnError(f"a {type_name(obj)} has no fields", line,
                         HABITS.get("." + name, "only records and modules have fields"))

    def check_key(self, k, line):
        if isinstance(k, bool) or not isinstance(k, (str, int, float)):
            raise NunnError(f"a map key must be text or a number, not {type_name(k)}", line)

    def bind_named(self, f, args, kw, line):
        if not kw:
            return args
        args = list(args)
        for p in f.params[len(args):]:
            if p in kw:
                args.append(kw.pop(p))
            else:
                break
        if kw:
            k = next(iter(kw))
            raise NunnError(f"{f.name}() has no parameter '{k}' (or it was given twice)", line,
                             "parameters: " + ", ".join(f.params))
        return args

    # ---- modules
    def load_module(self, name, line):
        import os
        rel = os.path.join(*name.split(".")) + ".nn"
        # next to the file that imports it, next to the main program, one folder up, or in
        # Nunn's own library
        here = os.path.dirname(self.loading[-1]) if self.loading else self.root
        path = os.path.abspath(os.path.join(self.root, rel))
        for folder in (here, self.root, os.path.join(self.root, os.pardir), *packages.library()):
            found = os.path.join(folder, rel)
            if not os.path.exists(found) and os.path.exists(os.path.join(found[:-3], packages.MANIFEST)):
                found = os.path.join(found[:-3], "main.nn")   # `import shapes`, a package
            if os.path.exists(found):
                path = os.path.abspath(found)
                break
        if path in self.loading:
            chain = " -> ".join(os.path.basename(p) for p in self.loading + [path])
            raise NunnError(f"circular import: {chain}", line, "move the shared parts into a third module")
        if path in self.modules:
            return self.modules[path]
        if not os.path.exists(path):
            raise NunnError(f"cannot find module '{name}'", line,
                             HABITS.get("import:" + name, f"looked for {rel} next to the program and in the folder above it"))
        with open(path, "rb") as fh:
            data = fh.read()
        bad = packages.problem(path, self.root, data)
        if bad:
            raise NunnError(bad[0], line, bad[1])
        try:
            src = data.decode()
        except UnicodeDecodeError:
            raise NunnError(f"module '{name.split('.')[-1]}' is not UTF-8 text", line, "save the file as UTF-8")
        env = Env(self.base)
        self.sources[id(env)] = os.path.basename(path), source_lines(src)
        self.loading.append(path)
        try:
            env.body = Parser(lex(src)).program()
            if self.outer is not None: changed_outside(env.body, self.outer)
            for st in env.body: self.exec(st, env)
        except NunnError as err:
            self.say_where(err, env)
            raise
        finally:
            self.loading.pop()
        mod = Module(name.split(".")[-1], env, path)
        self.modules[path] = mod
        return mod

    def call_function(self, f, args, line):
        if len(args) != len(f.params):
            raise NunnError(f"{f.name}() takes {len(f.params)} value(s) but got {len(args)}", line)
        # at most MAX_CALLS calls inside each other, as in compiled code (vm.rs MAX_DEPTH,
        # which counts the program itself as one)
        self.calls = getattr(self, "calls", 0) + 1
        try:
            if self.calls > MAX_CALLS:
                raise TooManyCalls
            return self._call_function(f, args, line)
        finally:
            self.calls -= 1

    def _call_function(self, f, args, line):
        inner = Env(f.closure); inner.is_fn = f
        for p, typ, a in zip(f.params, f.ptypes, args):
            a = self.check_type(a, typ, p, line, f"'{p}' in {f.name}()", place=True)
            inner.vars[p], inner.mut[p] = a, None
            if typ: inner.types[p] = typ
        result, rline = None, None
        try:
            self.exec_block(f.body, inner)
        except ReturnSignal as r:
            result, rline = r.value, r.line   # a wrong result is reported at its return
        except NunnError as err:
            self.say_where(err, f.closure)
            raise
        if f.ret:
            if result is None:
                raise NunnError(f"{f.name}() should give back {type_text(f.ret)} but ended without a result", line,
                                 f"end every path through {f.name}() with return ...")
            try: result = self.check_type(result, f.ret, f.name, rline, f"the result of {f.name}()", place=True)
            except NunnError as err:
                self.say_where(err, f.closure)
                raise
        return result

    def say_where(self, err, env):
        """A mistake while code of the file with these names ran: its line is one of that file."""
        if err.file is not None: return
        while env.parent is not self.base: env = env.parent
        err.file, err.src = self.sources.get(id(env), ("", None))    # "" is the program itself

    def call_task(self, t, args, line):
        budget = latency = None
        if "memory" in t.contracts:
            cl, node = t.contracts["memory"]
            budget = self.eval(node, t.closure)
            if not (isinstance(budget, Quantity) and budget.dims == UNITS["B"][1]):
                raise NunnError("a memory limit must be a data size", cl, "e.g. memory <= 512 KB")
            budget = budget.value
        if "latency" in t.contracts:
            cl, node = t.contracts["latency"]
            latency = self.eval(node, t.closure)
            if not (isinstance(latency, Quantity) and latency.dims == UNITS["s"][1]):
                raise NunnError("a latency limit must be a time", cl, "e.g. latency < 200 ms")
            latency = latency.value
        region = {"name": t.name, "budget": budget, "used": 0, "power": t.contracts.get("power")}
        self.regions.append(region)
        start = time.perf_counter()
        try:
            result = self.call_function(t, args, line)
        finally:
            self.regions.pop()  # the whole region is released in one step
        took = time.perf_counter() - start
        if latency is not None and took > latency:
            raise NunnError(f"task '{t.name}' took {took * 1000:.0f} ms, over its {latency * 1000:.0f} ms limit",
                             line, "make the work smaller or raise the latency limit")
        return result

    def quantity_op(self, op, a, b, line):
        for v in (a, b):
            if not isinstance(v, Quantity):
                self.need_num(v, op, line)
        try:
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op == "/": return a / b
            if op == "^" and isinstance(a, Quantity): return a ** b
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
        except UnitError as err:
            raise NunnError(err.msg, line, err.hint)
        except ZeroDivisionError:
            raise NunnError("division by zero", line, "check the divisor is not 0 before dividing")
        raise NunnError(f"'{op}' does not work on quantities with units", line)

    def tensor_op(self, op, a, b, line):
        for v in (a, b):
            if isinstance(v, Quantity):
                raise NunnError("tensors with units are not supported yet", line,
                                 "use value() to take the plain number first")
            if not isinstance(v, (Tensor, int, float)) or isinstance(v, bool):
                raise NunnError(f"cannot use '{op}' on a tensor and a {type_name(v)}", line,
                                 "turn a list into a tensor with tensor([...])" if isinstance(v, list) else None)
        if op in ("<", "<=", ">", ">="):
            raise NunnError("tensors cannot be compared with '" + op + "'", line,
                             "compare a single value, e.g. max(t) > 1, or use ==")
        try:
            if op == "·":
                if isinstance(a, Tensor) and isinstance(b, Tensor):
                    result = T.matmul(a, b)
                else:
                    result = T.elementwise("*", a, b)
            else:
                result = T.elementwise(op, a, b)
        except TensorError as err:
            raise NunnError(err.msg, line, err.hint)
        if isinstance(result, Tensor):
            self.alloc(result.nbytes, line)
        return result

    def negate(self, v, line):
        if isinstance(v, list): return [self.negate(x, line) for x in v]
        if isinstance(v, Quantity): return -v
        if isinstance(v, Tensor):
            if v.real().dtype.kind == "f": return Tensor(-v.real())
            try: return T.elementwise("*", v, -1)
            except TensorError as err: raise NunnError(err.msg, line, err.hint)
        self.need_num(v, "-", line); return -v

    def need_num(self, v, op, line):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise NunnError(f"'{op}' needs numbers, but got {type_name(v)}", line)

    def binop(self, op, a, b, line):
        if op == "==": return same(a, b)
        if op == "!=": return not same(a, b)
        if isinstance(a, Tensor) or isinstance(b, Tensor):
            return self.tensor_op(op, a, b, line)
        if isinstance(a, (Image, Audio)) or isinstance(b, (Image, Audio)):
            if op == "+" and isinstance(a, Audio) and isinstance(b, Audio):
                try: return M.join_audio(a, b)
                except MediaError as err: raise NunnError(err.msg, line, err.hint)
            raise NunnError(f"'{op}' does not work on {type_name(a)} and {type_name(b)}", line,
                             "audio clips join with +; use mix(a, b) to play them together")
        # vector maths: list (op) list, list (op) number
        if op == "·":
            if isinstance(a, list) and isinstance(b, list):
                if len(a) != len(b):
                    raise NunnError(f"vectors must be the same length for · (got {len(a)} and {len(b)})", line)
                total = 0   # element by element, so mixed-up items get a proper message
                for x, y in zip(a, b):
                    total = self.binop("+", total, self.binop("*", x, y, line), line)
                return total
            op = "*"
        if isinstance(a, list) or isinstance(b, list):
            if op == "+" and isinstance(a, list) and isinstance(b, list) and len(a) != len(b):
                raise NunnError(f"cannot add vectors of length {len(a)} and {len(b)}", line,
                                "lists add item by item, like vectors; to put one after the other, push() its items in a loop")
            if isinstance(a, list) and isinstance(b, list):
                return [self.binop(op, x, y, line) for x, y in zip(a, b)]
            if isinstance(a, list): return [self.binop(op, x, b, line) for x in a]
            return [self.binop(op, a, y, line) for y in b]
        if op == "+" and (isinstance(a, str) or isinstance(b, str)):
            return show(a) + show(b)
        if isinstance(a, Quantity) or isinstance(b, Quantity):
            return self.quantity_op(op, a, b, line)
        if op in ("<", "<=", ">", ">=") and isinstance(a, bool) and not isinstance(b, bool):
            raise NunnError("comparisons cannot be chained like a < b < c", line,
                             "write it as a < b and b < c")
        self.need_num(a, op, line); self.need_num(b, op, line)
        try:
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*":
                r = a * b
                if isinstance(r, int) and r.bit_length() > MAX_BITS: raise too_large(line)
                return r
            if op == "/":
                if isinstance(a, int) and isinstance(b, int):
                    return a // b if a % b == 0 else float(a) / float(b)
                return a / b
            if op == "%": return a % b
            if op == "^":
                if isinstance(a, int) and isinstance(b, int) and b * (a.bit_length() - 1) > MAX_BITS:
                    raise too_large(line)
                return power(a, b)
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
        except ZeroDivisionError:
            raise NunnError("division by zero", line, "check the divisor is not 0 before dividing")
        except UnitError as err:
            raise NunnError(err.msg, line, err.hint)
        except OverflowError:
            raise NunnError("this whole number is too big for a decimal", line)
        raise NunnError(f"unknown operator {op}", line)

# ============================================================ entry points
def run_source(src, interp=None, path=None):
    import os
    fresh = interp is None
    if fresh:
        _sockets_reset()      # a new program: its sockets count from 1 again
        THREADS[0] = 0
    interp = interp or Interpreter()
    if path:
        interp.root = os.path.dirname(os.path.abspath(path))
        SOCKET_ROOT[0] = interp.root
        if M is not None:
            M.ROOT = interp.root
    lines = source_lines(src)
    try:
        return interp.run(Parser(lex(src)).program())
    except NunnError as e:
        print(e.pretty(lines), file=sys.stderr)
        return NunnError
    except RecursionError as e:
        print(recursion_message(e), file=sys.stderr)
        return NunnError
    except MemoryError:
        print("Error: the computer has no memory left for this program", file=sys.stderr)
        return NunnError
    finally:
        if fresh:
            _sockets_reset()  # a program's sockets close when it ends, as a process's do

def read_program(path):
    """A program's text as it is in the file, or a message and exit status 2, as nunnc's."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except OSError as e:
        why = {FileNotFoundError: "there is no such file", IsADirectoryError: "it is a folder"}.get(type(e), e.strerror)
    except UnicodeDecodeError:
        why = "it is not UTF-8 text\n  hint: a program is saved as UTF-8 text (in Notepad: Save as, Encoding: UTF-8)"
    print(f"Error: cannot read {path}: {why}", file=sys.stderr)
    sys.exit(2)

def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        src = read_program(sys.argv[2])
        try:
            Parser(lex(src)).program()
            print("ok")
        except NunnError as e:
            print(e.pretty(source_lines(src)), file=sys.stderr)
            sys.exit(1)
        sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[1] in ("--debug", "--trace"):
        import debug
        path = sys.argv[2]
        PROGRAM_ARGS.extend(sys.argv[3:])
        src = read_program(path)
        watcher = debug.debugger(sys.modules[__name__], path, sys.argv[1] == "--trace")
        sys.exit(1 if run_source(src, watcher, path) is NunnError else 0)
    if len(sys.argv) > 1:
        PROGRAM_ARGS.extend(sys.argv[2:])
        sys.exit(1 if run_source(read_program(sys.argv[1]), path=sys.argv[1]) is NunnError else 0)

if __name__ == "__main__":
    # Code may be nested MAX_NEST levels deep, which takes more than Python's usual stack;
    # run on a thread with room for it, and pass its exit status on.
    import threading
    sys.setrecursionlimit(100000)   # MAX_CALLS calls must fit, however deep the blocks around each
    if hasattr(sys, "set_int_max_str_digits"): sys.set_int_max_str_digits(0)   # whole numbers have no limit
    threading.stack_size(512 * 1024 * 1024)
    if len(sys.argv) == 1:      # no program: the prompt, which gives each entry such a thread
        import prompt
        prompt.main(sys.modules[__name__])
        sys.exit(0)
    status = [1]       # (what a crash of the interpreter itself gives)
    def _main():
        if T.np is not None:
            T.np.seterr(all="ignore")   # numpy's error state is per thread (tensors.py)
        try:
            main()
            status[0] = 0
        except SystemExit as e:
            status[0] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except BaseException:
            status[0] = 1    # a mistake in Nunn itself: Python's report, but never "it went well"
            raise
    t = threading.Thread(target=_main)
    t.daemon = True
    t.start()
    try: t.join()
    except KeyboardInterrupt:   # Ctrl-C: end at once and quietly, as a compiled program does
        sys.stdout.flush()
        os._exit(130)           # 128 + SIGINT, as a shell shows it
    put_out("")
    sys.exit(status[0])
