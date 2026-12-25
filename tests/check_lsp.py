#!/usr/bin/env python3
"""The language server (devtools/lsp.nn) as an editor uses it, over its socket: mistakes with
their hints while typing (also in names of other scripts and past UTF-16's first 65536
characters), definitions in the file and in modules, signatures, names offered, symbols,
formatting; and damaged programs, cut anywhere, never stop it.

    python3 tests/check_lsp.py [--native | --interpreted]    compiled, or run by the interpreter; else by nunnc"""
import json, pathlib, random, socket, subprocess, sys, tempfile, urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")
sys.path.insert(0, str(ROOT / "interpreter"))

class Editor:
    def __init__(self, command, tmp):
        self.path = str(pathlib.Path(tmp) / "s")
        self.server = socket.socket(socket.AF_UNIX); self.server.bind(self.path); self.server.listen(1)
        self.process = subprocess.Popen(command + [self.path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.server.settimeout(60)
        self.c, _ = self.server.accept()
        self.c.settimeout(60)
        self.f = self.c.makefile("rb")
        self.n = 0
        self.diagnostics = {}
        self.versions = {}
    def send(self, method, params, ask=True):
        m = {"jsonrpc": "2.0", "method": method, "params": params}
        if ask: self.n += 1; m["id"] = self.n
        b = json.dumps(m, ensure_ascii=self.n % 2 == 0).encode()
        self.c.sendall(b"Content-Length: %d\r\nContent-Type: x\r\n\r\n" % len(b) + b)
    def hear(self):
        size = 0
        while True:
            line = self.f.readline()
            if not line: raise EOFError("the server stopped: " + self.process.stdout.read())
            if line == b"\r\n": break
            if line.lower().startswith(b"content-length:"): size = int(line.split(b":")[1])
        m = json.loads(self.f.read(size))
        assert m["jsonrpc"] == "2.0"
        if m.get("method") == "textDocument/publishDiagnostics": self.diagnostics[m["params"]["uri"]] = m["params"]["diagnostics"]
        return m
    def ask(self, method, params):
        self.send(method, params)
        while True:
            m = self.hear()
            if m.get("id") == self.n: return m["result"]
    def put(self, uri, text, open_=False):
        """Changes a file; gives the mistakes shown for it."""
        doc = {"uri": uri, "version": 1}
        self.diagnostics.pop(uri, None)
        if open_: self.send("textDocument/didOpen", {"textDocument": {**doc, "languageId": "nunn", "text": text}}, False)
        else: self.send("textDocument/didChange", {"textDocument": doc, "contentChanges": [{"text": text}]}, False)
        while uri not in self.diagnostics: self.hear()
        return self.diagnostics[uri]

MAIN = """import shapes.area as area
record Point { x: f64, y: f64 = 0.0 }

// Twice as much.
// (of anything)
fn twice(n: f64, times: map<text, int>) -> f64 {
    let half = n / 2
    return half * 4
}
let மதிப்பு = twice(3, {"a": 1})
let smile = "😀😀" + மதிப்பு
print(area.circle(2), smile)
for i in 1..3 { print(i) }
let p = Point(1, y: 2)
print(p.y, round(p.x, 1))
"""
AREA = """// areas of shapes
fn circle(r: f64) -> f64 { return π * r² }
let _own = 1
let unit = 1
"""

def main():
    bad = 0
    def check(what, got, want):
        nonlocal bad
        if got != want: bad += 1
        print("ok  " if got == want else "FAIL", what, "" if got == want else f"\n   got    {got!r}\n   wanted {want!r}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        command = [NUNNC, "run", str(ROOT / "devtools" / "lsp.nn")]
        if "--native" in sys.argv:
            subprocess.run([NUNNC, "build", str(ROOT / "devtools" / "lsp.nn"), "-o", str(tmp / "lsp")], check=True)
            command = [str(tmp / "lsp")]
        elif "--interpreted" in sys.argv:
            command = [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(ROOT / "devtools" / "lsp.nn")]
        folder = tmp / "my நிரல் #1"
        (folder / "shapes").mkdir(parents=True)
        (folder / "shapes" / "area.nn").write_text(AREA, encoding="utf-8")
        uri = "file://" + urllib.parse.quote(str(folder / "main.nn"))
        module = "file://" + urllib.parse.quote(str(folder / "shapes" / "area.nn"))
        e = Editor(command, tmp)
        got = e.ask("initialize", {"processId": None, "rootUri": None, "capabilities": {}})
        check("initialize", got["capabilities"]["textDocumentSync"], 1)
        e.send("initialized", {}, False)
        lines = MAIN.split("\n")
        def at(line, word, plus=0):
            s = lines[line - 1]
            return {"textDocument": {"uri": uri}, "position": {"line": line - 1, "character": len(s[:s.index(word) + plus].encode("utf-16-le")) // 2}}
        def goes(line, word, plus=0):
            d = e.ask("textDocument/definition", at(line, word, plus))
            if d is None: return None
            text = (MAIN if d["uri"] == uri else AREA).split("\n")
            r = d["range"]
            row = text[r["start"]["line"]].encode("utf-16-le")
            return (pathlib.PurePosixPath(urllib.parse.unquote(d["uri"])).name, r["start"]["line"] + 1, row[r["start"]["character"] * 2:r["end"]["character"] * 2].decode("utf-16-le"))
        def hover(line, word, plus=0):
            h = e.ask("textDocument/hover", at(line, word, plus))
            return h and h["contents"]["value"]
        check("no mistake", e.put(uri, MAIN, True), [])
        check("to a function", goes(10, "twice", 2), ("main.nn", 6, "twice"))
        check("to a parameter", goes(7, "n / 2"), ("main.nn", 6, "n"))
        check("to a let inside", goes(8, "half", 4), ("main.nn", 7, "half"))
        check("to a Tamil name", goes(11, "மதிப்பு"), ("main.nn", 10, "மதிப்பு"))
        check("after an emoji", goes(11, "மதிப்பு", 3), ("main.nn", 10, "மதிப்பு"))
        check("into a module", goes(12, "circle"), ("area.nn", 2, "circle"))
        check("to a module", goes(12, "area."), ("area.nn", 2, "fn"))
        check("to a field", goes(15, "y,"), ("main.nn", 2, "y"))
        check("to a record", goes(14, "Point"), ("main.nn", 2, "Point"))
        check("to a loop's name", goes(13, "i) }"), ("main.nn", 13, "i"))
        check("a built-in has no definition", goes(15, "round"), None)
        check("a keyword has none", goes(13, "for"), None)
        check("hover: a function", hover(10, "twice"), "```nunn\nfn twice(n: f64, times: map<text, int>) -> f64\n```\nTwice as much.  \n(of anything)")
        check("hover: from a module", hover(12, "circle"), "```nunn\nfn circle(r: f64) -> f64\n```\nareas of shapes")
        check("hover: a record", hover(14, "Point"), "```nunn\nrecord Point { x: f64, y: f64 = 0.0 }\n```\n")
        check("hover: a value", hover(8, "half"), "```nunn\nlet half = n / 2\n```\n")
        check("hover: a built-in", hover(15, "round").split("\n")[1], "round(x, digits) -> f64")
        check("hover: nothing", hover(3 + 1, "// Twice", 4), None)
        def sign(line, word, plus=0):
            s = e.ask("textDocument/signatureHelp", at(line, word, plus))
            return s and (s["signatures"][0]["label"], [p["label"] for p in s["signatures"][0]["parameters"]], s["activeParameter"])
        check("signature", sign(10, "3, {", 3), ("fn twice(n: f64, times: map<text, int>) -> f64", ["n: f64", "times: map<text, int>"], 1))
        check("signature: a record", sign(14, "1, y"), ("record Point { x: f64, y: f64 = 0.0 }", ["x: f64", "y: f64 = 0.0"], 0))
        check("signature: a built-in", sign(15, "p.x"), ("round(x, digits) -> f64", ["x", "digits"], 0))
        check("no signature outside a call", sign(8, "half"), None)
        names = lambda line, word, plus=0: [c["label"] for c in e.ask("textDocument/completion", at(line, word, plus))]
        check("names of a module", names(12, "circle"), ["circle", "unit"])
        check("names inside a function", {"n", "times", "half", "twice", "Point", "round", "area"} - set(names(8, "half", 2)), set())
        check("a function's own names stay there", {"n", "half"} & set(names(11, "smile")), set())
        check("symbols", [(s["name"], s["kind"]) for s in e.ask("textDocument/documentSymbol", {"textDocument": {"uri": uri}})],
              [("Point", 23), ("twice", 12), ("மதிப்பு", 14), ("smile", 14), ("p", 14)])
        # mistakes
        d = e.put(uri, MAIN.replace("+ மதிப்பு", "+ மதிப்பூ"))
        check("a mistake", (len(d), d[0]["message"], d[0]["range"]), (1, "'மதிப்பூ' has not been declared\nHint: did you mean 'மதிப்பு'?",
              {"start": {"line": 10, "character": 21}, "end": {"line": 10, "character": 28}}))
        check("another language's word", e.put(uri, "def f(x):\n    return x\n")[0]["message"], "Nunn has no 'def'\nHint: write functions as fn name(a, b) { ... }")
        check("at the end of the file", e.put(uri, "fn f() {\n")[0]["range"]["start"]["line"], 0)
        check("an empty file", e.put(uri, ""), [])
        check("fixed", e.put(uri, MAIN), [])
        d = e.put(module, AREA.replace("π * r²", "pie * r²"), True)
        check("in the module itself", d[0]["message"].split("\n")[0], "'pie' has not been declared")
        (folder / "shapes" / "area.nn").write_text(AREA.replace("π * r²", "pie * r²"), encoding="utf-8")
        d = e.put(uri, MAIN)
        check("a module's mistake stands on its import", (d[0]["range"]["start"]["line"], d[0]["message"].split("\n")[0]), (0, "in area.nn, line 2: 'pie' has not been declared"))
        edits = e.ask("textDocument/formatting", {"textDocument": {"uri": module}, "options": {}})
        check("nothing to format", edits, [])
        e.put(module, "let  x=1\nprint( x )")
        edits = e.ask("textDocument/formatting", {"textDocument": {"uri": module}, "options": {}})
        check("formatting", edits, [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 10}}, "newText": "let x = 1\nprint(x)\n"}])
        check("an unknown request", e.ask("textDocument/unknown", {}), None)
        # a program cut or damaged anywhere
        rnd = random.Random(3)
        for n in range(120):
            k = rnd.randrange(len(MAIN))
            text = rnd.choice([MAIN[:k], MAIN[k:], MAIN[:k] + rnd.choice("(){}[]\".,:=∑\\/<😀") + MAIN[k:]])
            e.put(uri, text)
            rows = text.split("\n")
            line = rnd.randrange(len(rows) + 1)
            where = {"textDocument": {"uri": uri}, "position": {"line": line, "character": rnd.randrange(20)}}
            for m in ("hover", "definition", "signatureHelp", "completion", "documentSymbol", "formatting"): e.ask("textDocument/" + m, where)
        print("ok   120 damaged programs, 720 questions about them")
        e.send("exit", {}, False)
        check("exit", (e.process.wait(20), e.process.stdout.read()), (0, ""))
    import nunn
    lines = (ROOT / "devtools" / "builtins.nn").read_text(encoding="utf-8")
    known = set(nunn.BUILTINS) | {"push", "remove", "add", "memory_used", "power_mode"}
    missing = sorted(k for k in known if f'"{k}(' not in lines)
    if missing: print("note: devtools/builtins.nn says nothing about", ", ".join(missing))
    print(f"{bad} wrong" if bad else "all right")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
