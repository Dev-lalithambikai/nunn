// Nunn in VS Code: starts the language server written in Nunn (devtools/lsp.nn) and passes
// its answers on. Nothing here needs a package or the network: the two talk over a local
// socket (on Windows, over a port of this computer alone).
"use strict";
const vscode = require("vscode");
const fs = require("fs"), net = require("net"), os = require("os"), path = require("path");
const { spawn } = require("child_process");

const PAUSE = 250;          // ms without typing before a changed text is sent
let server = null;          // the running Server
let output = null;          // the "Nunn" output channel
let mistakes = null;        // the mistakes shown in the editor
let starts = [];            // when the server was started lately

// The Nunn folder: this extension's own place in it (a link to it counts), or the setting.
// Never a folder that merely happens to be open: a program of its choosing would be run.
function home() {
  const set = vscode.workspace.getConfiguration("nunn").get("home");
  const own = path.resolve(fs.realpathSync(__dirname), "..", "..");
  return [set, own].find(f => f && fs.existsSync(path.join(f, "devtools", "lsp.nn"))) || null;
}

// The words that run a Nunn program; compiled: the name of a program built from devtools/.
function command(folder, tool, compiled) {
  const exe = process.platform === "win32" ? ".exe" : "";
  const program = path.join(folder, "devtools", tool);
  const set = vscode.workspace.getConfiguration("nunn").get("command");
  if (set && set.length) return [...set, program];
  const built = path.join(folder, "devtools", compiled + exe);
  if (compiled && fs.existsSync(built)) return [built];
  return [...runner(folder), program];
}

function runner(folder) {
  const set = vscode.workspace.getConfiguration("nunn").get("command");
  if (set && set.length) return set;
  const name = process.platform === "win32" ? "nunnc.exe" : "nunnc";
  const nunnc = [path.join(folder, "compiler", "target", "release", name), path.join(folder, name)].find(f => fs.existsSync(f));
  if (nunnc) return [nunnc, "run"];
  return [process.platform === "win32" ? "python" : "python3", path.join(folder, "interpreter", "nunn.py")];
}

class Server {
  constructor(folder) {
    this.waiting = new Map();   // request number -> what to do with its answer
    this.count = 0;
    this.data = Buffer.alloc(0);
    this.queue = [];            // what was said before the server had connected
    this.timers = new Map();    // changed documents not sent yet
    this.stopped = false;
    const windows = process.platform === "win32";
    this.place = windows ? null : fs.mkdtempSync(path.join(os.tmpdir(), "nunn-"));   // only this user can open it
    this.listener = net.createServer(socket => {
      this.listener.close();    // the first to come is the server; nobody else gets in
      this.socket = socket;
      socket.on("data", d => this.hear(d));
      socket.on("error", () => {});
      socket.on("close", () => this.end());
      for (const b of this.queue) socket.write(b);
      this.queue = [];
    });
    this.listener.on("error", e => { output.appendLine(String(e)); this.end(); });
    const go = () => {
      const address = windows ? "tcp:127.0.0.1:" + this.listener.address().port : path.join(this.place, "s");
      const words = [...command(folder, "lsp.nn", "nunn-lsp"), address];
      output.appendLine("starting " + words.join(" "));
      this.process = spawn(words[0], words.slice(1), { stdio: ["ignore", "pipe", "pipe"] });
      this.process.stdout.on("data", d => output.append(String(d)));
      this.process.stderr.on("data", d => output.append(String(d)));
      this.process.on("error", e => { output.appendLine(String(e)); this.end(); });
      this.process.on("exit", () => this.end());
    };
    if (windows) this.listener.listen(0, "127.0.0.1", go);
    else this.listener.listen(path.join(this.place, "s"), go);
    this.ask("initialize", { processId: process.pid, rootUri: null, capabilities: {} });
    this.tell("initialized", {});
    for (const d of vscode.workspace.textDocuments) this.open(d);
  }

  write(message) {
    const body = Buffer.from(JSON.stringify({ jsonrpc: "2.0", ...message }));
    const whole = Buffer.concat([Buffer.from(`Content-Length: ${body.length}\r\n\r\n`), body]);
    if (this.socket) this.socket.write(whole); else this.queue.push(whole);
  }
  tell(method, params) { this.write({ method, params }); }
  ask(method, params) {
    return new Promise(done => {
      if (this.stopped) return done(null);
      this.waiting.set(++this.count, done);
      this.write({ id: this.count, method, params });
    });
  }

  hear(chunk) {
    this.data = Buffer.concat([this.data, chunk]);
    for (;;) {
      const end = this.data.indexOf("\r\n\r\n");
      if (end < 0) return;
      const size = Number(/content-length:\s*(\d+)/i.exec(this.data.toString("latin1", 0, end))[1]);
      if (this.data.length < end + 4 + size) return;
      const message = JSON.parse(this.data.toString("utf8", end + 4, end + 4 + size));
      this.data = this.data.subarray(end + 4 + size);
      if (message.method === "textDocument/publishDiagnostics") show(message.params);
      else if (this.waiting.has(message.id)) {
        this.waiting.get(message.id)(message.result);
        this.waiting.delete(message.id);
      }
    }
  }

  open(document) {
    if (!ours(document)) return;
    this.tell("textDocument/didOpen", { textDocument: { uri: String(document.uri), languageId: "nunn", version: document.version, text: document.getText() } });
  }
  change(document) {
    clearTimeout(this.timers.get(document));
    this.timers.set(document, setTimeout(() => this.send(document), PAUSE));
  }
  send(document) {
    if (!this.timers.has(document)) return;
    clearTimeout(this.timers.get(document));
    this.timers.delete(document);
    this.tell("textDocument/didChange", { textDocument: { uri: String(document.uri), version: document.version }, contentChanges: [{ text: document.getText() }] });
  }
  about(document, method, params) {
    this.send(document);        // the answer must be about what is on the screen
    return this.ask("textDocument/" + method, { textDocument: { uri: String(document.uri) }, ...params });
  }

  end() {
    if (this.stopped) return;
    this.stop();
    // A program can stop the checker with a mistake of its own (docs/findings-l.md): start
    // again, but not for ever.
    starts = starts.filter(t => Date.now() - t < 60000);
    if (starts.length < 5) start();
    else vscode.window.showWarningMessage("Nunn's language server stopped five times in a minute. Its messages are in the output \"Nunn\"; \"Nunn: Restart the language server\" tries again.");
  }
  stop() {
    this.stopped = true;
    for (const t of this.timers.values()) clearTimeout(t);
    for (const done of this.waiting.values()) done(null);
    if (this.socket) this.socket.destroy(); else this.listener.close();
    if (this.process) this.process.kill();
    if (this.place) fs.rmSync(this.place, { recursive: true, force: true });
  }
}

function ours(document) { return document.languageId === "nunn" && document.uri.scheme === "file"; }

function start() {
  const folder = home();
  server = null;
  if (!folder) {
    vscode.window.showInformationMessage("Nunn: colours and snippets work. For mistakes and definitions while typing, set \"nunn.home\" to the folder of the Nunn repository.");
    return;
  }
  starts.push(Date.now());
  server = new Server(folder);
}

const range = r => new vscode.Range(r.start.line, r.start.character, r.end.line, r.end.character);

function show({ uri, diagnostics }) {
  mistakes.set(vscode.Uri.parse(uri), diagnostics.map(d => {
    const one = new vscode.Diagnostic(range(d.range), d.message, vscode.DiagnosticSeverity.Error);
    one.source = d.source;
    return one;
  }));
}

async function run(words, folder, name) {
  const task = new vscode.Task({ type: "nunn" }, vscode.TaskScope.Workspace, name, "nunn",
    new vscode.ProcessExecution(words[0], words.slice(1), { cwd: folder }));
  task.presentationOptions = { clear: true, focus: false };
  await vscode.tasks.executeTask(task);
}

async function withFile(f) {
  const editor = vscode.window.activeTextEditor;
  const folder = home();
  if (!editor || !ours(editor.document)) return;
  if (!folder) return start();
  await editor.document.save();
  const file = editor.document.uri.fsPath;
  return f(folder, file);
}

function activate(context) {
  output = vscode.window.createOutputChannel("Nunn");
  mistakes = vscode.languages.createDiagnosticCollection("nunn");
  const only = { language: "nunn", scheme: "file" };
  const L = vscode.languages, W = vscode.workspace;
  const at = position => ({ position: { line: position.line, character: position.character } });
  const ask = async (document, method, params) => server ? server.about(document, method, params) : null;
  context.subscriptions.push(
    output, mistakes, { dispose: () => server && server.stop() },
    W.onDidOpenTextDocument(d => server && server.open(d)),
    W.onDidChangeTextDocument(e => server && ours(e.document) && server.change(e.document)),
    W.onDidSaveTextDocument(d => { if (server && ours(d)) { server.send(d); server.tell("textDocument/didSave", { textDocument: { uri: String(d.uri) } }); } }),
    W.onDidCloseTextDocument(d => { if (server && ours(d)) { server.send(d); server.tell("textDocument/didClose", { textDocument: { uri: String(d.uri) } }); } }),
    L.registerHoverProvider(only, { async provideHover(d, p) {
      const h = await ask(d, "hover", at(p));
      return h && new vscode.Hover(new vscode.MarkdownString(h.contents.value), range(h.range));
    } }),
    L.registerDefinitionProvider(only, { async provideDefinition(d, p) {
      const l = await ask(d, "definition", at(p));
      return l && new vscode.Location(vscode.Uri.parse(l.uri), range(l.range));
    } }),
    L.registerSignatureHelpProvider(only, { async provideSignatureHelp(d, p) {
      const s = await ask(d, "signatureHelp", at(p));
      if (!s) return null;
      const help = new vscode.SignatureHelp();
      help.signatures = s.signatures.map(x => {
        const one = new vscode.SignatureInformation(x.label, x.documentation);
        one.parameters = x.parameters.map(y => new vscode.ParameterInformation(y.label));
        return one;
      });
      help.activeSignature = 0;
      help.activeParameter = s.activeParameter;
      return help;
    } }, "(", ","),
    L.registerCompletionItemProvider(only, { async provideCompletionItems(d, p) {
      return (await ask(d, "completion", at(p)) || []).map(c => {
        const one = new vscode.CompletionItem(c.label, c.kind - 1);    // the protocol counts kinds from 1
        one.detail = c.detail;
        return one;
      });
    } }, "."),
    L.registerDocumentSymbolProvider(only, { async provideDocumentSymbols(d) {
      return (await ask(d, "documentSymbol", {}) || []).map(s => new vscode.DocumentSymbol(s.name, "", s.kind - 1, range(s.range), range(s.selectionRange)));
    } }),
    L.registerDocumentFormattingEditProvider(only, { async provideDocumentFormattingEdits(d) {
      return (await ask(d, "formatting", {}) || []).map(e => new vscode.TextEdit(range(e.range), e.newText));
    } }),
    vscode.commands.registerCommand("nunn.run", () => withFile((folder, file) => run([...runner(folder), file], path.dirname(file), "run " + path.basename(file)))),
    vscode.commands.registerCommand("nunn.test", () => withFile((folder, file) => run([...command(folder, "test.nn", ""), path.dirname(file)], path.dirname(file), "tests"))),
    vscode.commands.registerCommand("nunn.restart", () => { if (server) server.stop(); starts = []; start(); }),
  );
  start();
}

function deactivate() { if (server) server.stop(); }

module.exports = { activate, deactivate };
