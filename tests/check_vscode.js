// The VS Code extension (editor/vscode), without VS Code: its colours agree with Nunn's own
// lexer on every .nn file in the repository, its other files are what VS Code asks for, and
// extension.js, given a stand-in for VS Code, starts the real language server and gives its
// answers. (VS Code's own regular expressions are Oniguruma's; the grammar keeps to what
// they and JavaScript's share.)
//
//     node tests/check_vscode.js
"use strict";
const fs = require("fs"), os = require("os"), path = require("path"), Module = require("module");
const { execFileSync } = require("child_process");
const ROOT = path.resolve(__dirname, "..");
const HERE = path.join(ROOT, "editor", "vscode");
const NUNNC = path.join(ROOT, "compiler", "target", "release", "nunnc");
let bad = 0;
function check(what, got, want) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) bad++;
  console.log(a === b ? "ok   " + what : `FAIL ${what}\n   got    ${a}\n   wanted ${b}`);
}
const load = f => JSON.parse(fs.readFileSync(path.join(HERE, f), "utf8"));

// ------------------------------------------------------------ colours
const grammar = load("syntaxes/nunn.tmLanguage.json");
const compiled = new Map();
function find(source, line, at) {
  if (!compiled.has(source)) compiled.set(source, new RegExp(source, "dgu"));
  const r = compiled.get(source);
  r.lastIndex = at;
  return r.exec(line);
}
function flat(patterns) {
  return patterns.flatMap(p => p.include ? flat([grammar.repository[p.include.slice(1)]]) : p.match || p.begin ? [p] : flat(p.patterns));
}
const RULES = flat(grammar.patterns);
// The scope of every character of a line, by TextMate's rules: the first match, and of
// matches at one place the first rule.
function colours(line) {
  const out = new Array(line.length).fill("");
  const paint = (a, b, name) => { for (let i = a; i < b; i++) out[i] = name; };
  let at = 0;
  while (at <= line.length) {
    let best = null, rule = null;
    for (const r of RULES) {
      const m = find(r.match || r.begin, line, at);
      if (m && (!best || m.index < best.index)) { best = m; rule = r; }
    }
    if (!best) break;
    let end = best.index + best[0].length;
    if (rule.begin) {
      const inner = flat(rule.patterns);
      for (;;) {
        const stop = find(rule.end, line, end);
        const skip = inner.map(p => find(p.match, line, end)).find(m => m && m.index < stop.index);
        if (skip) { end = skip.index + skip[0].length; continue; }
        end = stop.index + stop[0].length;
        break;
      }
    }
    if (rule.name) paint(best.index, end, rule.name);
    for (const [n, c] of Object.entries(rule.captures || {})) if (best.indices[n]) paint(...best.indices[n], c.name);
    at = end > at ? end : at + 1;
  }
  return out;
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "nunn-check-"));
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
const files = execFileSync("git", ["-C", ROOT, "ls-files", "*.nn"], { encoding: "utf8" }).split("\n").filter(f => f && fs.existsSync(path.join(ROOT, f)));
const show = path.join(ROOT, "devtools", ".pieces.nn");
fs.writeFileSync(show, `import devtools.source as sr
for f in args() {
    print("NEXT FILE")
    for c in sr.pieces(read(f)) { print(c.kind, c.line, c.col, c.raw) }
}
`);
let said;
try { said = execFileSync(NUNNC, ["run", show, ...files.map(f => path.join(ROOT, f))], { encoding: "utf8", maxBuffer: 1 << 28 }); }
finally { fs.unlinkSync(show); }
const WANT = { Kw: /^(keyword\.control|keyword\.operator\.word|storage\.type|constant\.language)/, Num: /^(constant\.numeric|keyword\.other\.unit)/, Str: /^(string|constant\.character)/, Comment: /^comment/,
  Id: /^(variable|entity|support|keyword\.other\.unit|storage\.modifier\.contract|constant\.language\.nunn|keyword\.(control\.import|operator\.word))/, Op: /^(keyword\.operator|)$|^keyword\.operator\.nunn|^keyword\.other\.unit|^entity\.name\.namespace/ };
let pieces = 0, wrong = [];
said.split("NEXT FILE\n").slice(1).forEach((block, n) => {
  // as VS Code shows a file: without the mark (BOM) and the \r a Windows editor writes
  const text = fs.readFileSync(path.join(ROOT, files[n]), "utf8").replace(/^\ufeff/, "").split(/\r?\n/);
  const seen = new Map();
  for (const row of block.split("\n").filter(Boolean)) {
    const [, kind, line, col, raw] = /^(\w+) (\d+) (\d+) (.*)$/su.exec(row);
    const s = text[line - 1];
    if (!seen.has(line)) seen.set(line, colours(s));
    const start = [...s].slice(0, col).join("").length;
    const scopes = seen.get(line).slice(start, start + raw.length);
    pieces++;
    const allowed = kind === "Bad" ? /./ : WANT[kind];
    if (kind !== "Bad" && !scopes.every(x => allowed.test(x))) wrong.push(`${files[n]}:${line} ${kind} ${raw}: ${[...new Set(scopes)]}`);
  }
});
check(`colours of ${pieces} words in ${files.length} files`, wrong.slice(0, 20), []);
const words = (line, ...wanted) => check("colours: " + line, wanted.map(w => colours(line)[line.indexOf(w)]), wanted.map(w => words.names[w]));
words.names = { "கணிதம்": "variable.other.definition.nunn", "गुणा": "entity.name.function.nunn", "km": "keyword.other.unit.nunn", "list": "support.type.nunn", "print": "entity.name.function.call.nunn", "m/s": "keyword.other.unit.nunn", "to": "keyword.operator.word.nunn", "eco": "constant.language.nunn", "Point": "entity.name.type.nunn" };
words("let கணிதம்: list<int> = f(x, 5 km)", "கணிதம்", "list", "km");
words("fn गुणा(a) { print(v to m/s) }", "गुणा", "print", "to", "m/s");
words("record Point { x: int }", "Point");
words("    power eco", "eco");

// ------------------------------------------------------------ the other files
const pack = load("package.json");
for (const f of [pack.main, pack.contributes.languages[0].configuration, pack.contributes.grammars[0].path, pack.contributes.snippets[0].path]) check("package.json names " + f, fs.existsSync(path.join(HERE, f)), true);
check("no packages needed", [pack.dependencies, pack.devDependencies], [null, null].map(() => undefined));
const conf = load("language-configuration.json");
check("a whole name is one word", "x + கணிதம்2 + r²".match(new RegExp(conf.wordPattern.pattern, "gu")), ["x", "கணிதம்2", "r"]);
const more = new RegExp(conf.indentationRules.increaseIndentPattern);
check("indentation", ["if a {", "f(", "let m = {}", "x // {", "print(\"{\")", "} else {  // y", "a / b * ["].map(l => more.test(l)), [true, true, false, false, false, true, true]);
// every snippet is Nunn: filled in, it parses
const filled = Object.values(load("snippets/nunn.json")).filter(s => !s.prefix.startsWith("\\")).map(s => s.body.join("\n").replace(/\$\{\d+:([^}]*)\}/g, (_, x) => /[ .]/.test(x) && !/^[\w.]+$|^\d/.test(x) ? "x" : x).replace(/\$\d/g, ""));
filled.forEach((s, n) => {
  const f = path.join(tmp, `s${n}.nn`);
  fs.writeFileSync(f, s + "\n");
  let ok = true;
  try { execFileSync(NUNNC, ["sexpr", f], { stdio: "pipe" }); } catch (e) { ok = String(e.stderr) + s; }
  if (ok !== true || n === filled.length - 1) check(`snippet ${n + 1} parses`, ok, true);
});

// ------------------------------------------------------------ extension.js with the real server
class Range { constructor(a, b, c, d) { Object.assign(this, { a, b, c, d }); } }
const providers = {}, commands = {}, events = {}, shown = new Map(), said2 = [], tasks = [];
const on = name => f => { events[name] = f; return { dispose() {} }; };
const provide = name => (_, p) => { providers[name] = p; return { dispose() {} }; };
let settings = {};
const vscode = {
  Range, Diagnostic: class { constructor(range, message, severity) { Object.assign(this, { range, message, severity }); } }, DiagnosticSeverity: { Error: 0 },
  Hover: class { constructor(c, r) { this.text = c.value; } }, MarkdownString: class { constructor(v) { this.value = v; } },
  Location: class { constructor(uri, range) { Object.assign(this, { uri, range }); } }, Uri: { parse: s => ({ s, toString: () => s }) },
  SignatureHelp: class {}, SignatureInformation: class { constructor(l) { this.label = l; } }, ParameterInformation: class { constructor(l) { this.label = l; } },
  CompletionItem: class { constructor(l, k) { this.label = l; this.kind = k; } }, DocumentSymbol: class { constructor(n) { this.name = n; } }, TextEdit: class { constructor(r, t) { this.text = t; } },
  Task: class { constructor(d, s, name, x, run) { this.run = run; } }, TaskScope: {}, ProcessExecution: class { constructor(c, a, o) { this.words = [c, ...a]; this.cwd = o.cwd; } }, tasks: { executeTask: async t => tasks.push(t) },
  window: { createOutputChannel: () => ({ append: s => said2.push(s), appendLine: s => said2.push(s), dispose() {} }), showInformationMessage: s => said2.push("INFO " + s), showWarningMessage: s => said2.push("WARN " + s) },
  languages: { createDiagnosticCollection: () => ({ set: (u, d) => shown.set(String(u), d), dispose() {} }), registerHoverProvider: provide("hover"), registerDefinitionProvider: provide("definition"),
    registerSignatureHelpProvider: provide("signature"), registerCompletionItemProvider: provide("completion"), registerDocumentSymbolProvider: provide("symbols"), registerDocumentFormattingEditProvider: provide("format") },
  commands: { registerCommand: (n, f) => { commands[n] = f; return { dispose() {} }; } },
  workspace: { textDocuments: [], getConfiguration: () => ({ get: k => settings[k] }), onDidOpenTextDocument: on("open"), onDidChangeTextDocument: on("change"), onDidSaveTextDocument: on("save"), onDidCloseTextDocument: on("close") },
};
const real = Module._load;
Module._load = function (name, ...rest) { return name === "vscode" ? vscode : real.call(this, name, ...rest); };
const extension = require(path.join(HERE, "extension.js"));
const until = async (what, f) => { for (let i = 0; i < 600; i++) { if (f()) return; await new Promise(r => setTimeout(r, 50)); } throw new Error("waited in vain for " + what + "\n" + said2.join("\n")); };

(async () => {
  const file = path.join(tmp, "main.nn"), uri = "file://" + file;
  const doc = { languageId: "nunn", version: 1, uri: { scheme: "file", fsPath: file, toString: () => uri }, text: "fn half(n) { return n / 2 }\nprint(halff(4))\n", getText() { return this.text; }, async save() { fs.writeFileSync(file, this.text); } };
  vscode.workspace.textDocuments.push(doc);
  vscode.window.activeTextEditor = { document: doc };
  extension.activate({ subscriptions: { push() {} } });
  await until("a mistake", () => shown.get(uri));
  check("a mistake with its hint", shown.get(uri).map(d => [d.message, d.range]), [["'halff' has not been declared\nHint: did you mean 'half'?", new Range(1, 6, 1, 11)]]);
  doc.text = doc.text.replace("halff", "half"); doc.version++;
  events.change({ document: doc });
  const hover = await providers.hover.provideHover(doc, { line: 1, character: 8 });    // sent at once, not after the pause
  check("hover", hover.text, "```nunn\nfn half(n)\n```\n");
  await until("no mistake", () => shown.get(uri).length === 0);
  check("definition", (await providers.definition.provideDefinition(doc, { line: 1, character: 8 })).range, new Range(0, 3, 0, 7));
  const help = await providers.signature.provideSignatureHelp(doc, { line: 1, character: 11 });
  check("signature", [help.signatures[0].label, help.signatures[0].parameters, help.activeParameter], ["fn half(n)", [{ label: "n" }], 0]);
  check("names", (await providers.completion.provideCompletionItems(doc, { line: 1, character: 8 })).some(c => c.label === "half" && c.kind === 2), true);
  check("symbols", (await providers.symbols.provideDocumentSymbols(doc)).map(s => s.name), ["half"]);
  doc.text = "print( 1 )"; doc.version++;
  events.change({ document: doc });
  check("formatting", (await providers.format.provideDocumentFormattingEdits(doc)).map(e => e.text), ["print(1)\n"]);
  await commands["nunn.run"]();
  check("run", [tasks[0].run.words.slice(-1), tasks[0].run.cwd, execFileSync(tasks[0].run.words[0], tasks[0].run.words.slice(1), { encoding: "utf8" })], [[file], tmp, "1\n"]);
  fs.writeFileSync(path.join(tmp, "a_test.nn"), "fn test_a() { 1 == 1 }\n");
  await commands["nunn.test"]();
  check("tests", /1 passed, 0 failed/.test(execFileSync(tasks[1].run.words[0], tasks[1].run.words.slice(1), { encoding: "utf8" })), true);
  // the server is started again when it dies
  const starts = () => said2.filter(s => s.startsWith("starting")).length;
  const pid = execFileSync("pgrep", ["-f", "lsp.nn .*nunn-"], { encoding: "utf8" }).trim().split("\n");
  process.kill(Number(pid[0]), "SIGKILL");
  await until("a second start", () => starts() === 2);
  check("after a crash", (await providers.hover.provideHover(doc, { line: 0, character: 2 })).text.split("\n")[1], "print(value, ...)");
  settings = { "home": "/nowhere", "command": ["/nowhere/nunn"] };
  commands["nunn.restart"]();
  await until("the warning", () => said2.some(s => s.startsWith("WARN")));
  check("a server that cannot start is left alone", starts(), 7);
  extension.deactivate();
  console.log(bad ? `${bad} wrong` : "all right");
  process.exit(bad ? 1 : 0);
})().catch(e => { console.log("FAIL", e); process.exit(1); });
