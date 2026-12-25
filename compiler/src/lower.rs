//! Syntax tree -> Nunn IR.
//!
//! Each variable gets one IR type for its whole life: `i64`, `f64` or `bool` when
//! every value it ever holds has that type, otherwise `val`. A variable's type is
//! first guessed from its first value; when a later assignment disagrees, lowering
//! starts again with that variable as `val` (a few rounds at most).
//!
//! Lowering assumes the type checker has already run, so it does not report the
//! mistakes the checker finds; mistakes that depend on the run become checks in the
//! IR that fail with the interpreter's messages. Parts of the language the compiler
//! cannot build yet (units, maps, records, modules, tasks, tensors, media, stores,
//! functions inside blocks) are reported as such.

use crate::ast::*;
use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::{Value, BUILTINS};
use crate::types::split_type;
use std::collections::{HashMap, HashSet};

enum LErr {
    Fail(NunnError),
    /// a variable turned out to hold more than one type: try again with it as `val`
    Restart(String),
}

type LResult<T> = Result<T, LErr>;

fn unsupported<T>(what: &str, line: usize) -> LResult<T> {
    Err(LErr::Fail(
        NunnError::new(format!("the compiler cannot build {} yet", what), line)
            .hint("run this program with the interpreter: python3 interpreter/nunn.py"),
    ))
}

#[derive(Clone)]
enum Place {
    Local(Reg),
    Global(usize),
    /// a variable a nested function uses: the register holds a shared cell
    Cell(Reg),
    /// a record type declared inside a block (record #n)
    Record(usize),
}

#[derive(Clone)]
struct Slot {
    place: Place,
    ty: IrTy,
    declared: Option<String>,
    key: String,
}

#[derive(Clone)]
struct FnSig {
    name: String,
    params: Vec<(String, Option<String>, IrTy)>,
    ret: Option<String>,
    ret_ty: IrTy,
}

struct Builder {
    name: String,
    regs: Vec<IrTy>,
    blocks: Vec<Block>,
    cur: BlockId,
    scopes: Vec<HashMap<String, Slot>>,
    /// (continue target, break target) of the loops we are in
    loops: Vec<(BlockId, BlockId)>,
    ret: Option<String>,
    ret_ty: IrTy,
    is_main: bool,
    /// a task's body: every return closes its memory region first
    in_task: bool,
    /// names that nested functions use: variables with these names live in cells
    celled: HashSet<String>,
}

/// The names one file defines at its top level.
#[derive(Default, Clone)]
struct Ns {
    id: usize,
    fn_index: HashMap<String, usize>,
    global_index: HashMap<String, usize>,
    /// names the top level declares with let/var: the globals
    top_names: HashSet<String>,
    rec_index: HashMap<String, usize>,
    /// import alias -> the namespace of that module
    imports: HashMap<String, usize>,
    file: Option<(String, String)>,
}

struct Lowerer {
    forced: HashSet<String>,
    /// The parameters of the nested functions, by the key of the variable each is in.
    nested: HashMap<String, Vec<String>>,
    /// by function number; function 0 is the main program's top level
    funcs: Vec<Option<Func>>,
    sigs: Vec<Option<FnSig>>,
    globals: Vec<Global>,
    /// the declared types of globals that have one: functions check their changes too
    global_types: HashMap<usize, String>,
    /// the record and field that place() went through last (container_type)
    at_field: Option<(Reg, String)>,
    records: Vec<RecordType>,
    /// the namespace being lowered, and every module's when it is done
    ns: Ns,
    modules: Vec<Ns>,
    module_paths: HashMap<std::path::PathBuf, (usize, usize)>,
    root: std::path::PathBuf,
    /// the folders of the modules being lowered (innermost last): imports look there first
    dirs: Vec<std::path::PathBuf>,
    b: Builder,
    /// the program has tasks somewhere, so allocations are counted (Charge)
    tasks: bool,
    /// function number -> the task's contracts
    task_contracts: HashMap<usize, Vec<Contract>>,
    /// names each function being lowered declares (outermost first): a nested function
    /// that uses one before it is declared is left to the interpreter
    fn_decls: Vec<HashSet<String>>,
}

enum Member {
    Global(usize),
    Fn(usize),
    Record(usize),
}

/// The IR type a declared type is kept in.
fn decl_ir(t: &str, line: usize) -> LResult<IrTy> {
    let (base, _) = split_type(t);
    match base {
        "int" => Ok(IrTy::I64),
        "f64" | "f32" => Ok(IrTy::F64),
        "bool" => Ok(IrTy::Bool),
        "text" | "list" | "map" => Ok(IrTy::Val),
        b if crate::types::kind_dims(b).is_some() => Ok(IrTy::Val),
        b if ["Tensor", "Matrix", "Vector"].contains(&b) => Ok(IrTy::Val),
        b if b.chars().next().is_some_and(|c| c.is_uppercase()) => Ok(IrTy::Val), // a record
        _ => unsupported(&format!("values of type {}", t), line),
    }
}

/// Names that functions nested in `body` use (at any depth): a variable with one of
/// these names lives in a cell, which the nested function shares. At the top level
/// (`all` false) only functions inside blocks count: top-level functions see globals.
fn celled_names(body: &[Stmt], all: bool) -> HashSet<String> {
    let mut out = HashSet::new();
    fn walk(body: &[Stmt], all: bool, out: &mut HashSet<String>) {
        for st in body {
            match st {
                Stmt::Fn { body: inner, .. } if all => out.extend(names_used(inner)),
                Stmt::Task { .. } if all => out.extend(names_used(std::slice::from_ref(st))),
                Stmt::If { then, other, .. } => {
                    walk(then, true, out);
                    if let Some(o) = other {
                        walk(o, true, out);
                    }
                }
                Stmt::While { body: b, .. } | Stmt::For { body: b, .. } => walk(b, true, out),
                _ => {}
            }
        }
    }
    walk(body, all, &mut out);
    out
}

/// The names a function body declares anywhere (let/var, fn, loop variables), not
/// looking inside nested functions, plus its parameters.
fn declared_names(body: &[Stmt], params: &[Param]) -> HashSet<String> {
    fn walk(body: &[Stmt], out: &mut HashSet<String>) {
        for st in body {
            match st {
                Stmt::Decl { name, .. } | Stmt::Fn { name, .. } | Stmt::Task { name, .. } | Stmt::Record { name, .. } => {
                    out.insert(name.clone());
                }
                Stmt::If { then, other, .. } => {
                    walk(then, out);
                    if let Some(o) = other {
                        walk(o, out);
                    }
                }
                Stmt::While { body, .. } => walk(body, out),
                Stmt::For { var, body, .. } => {
                    out.insert(var.clone());
                    walk(body, out)
                }
                _ => {}
            }
        }
    }
    let mut out: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
    walk(body, &mut out);
    out
}

/// Every name an expression or statement list mentions, nested functions included.
fn names_used(body: &[Stmt]) -> HashSet<String> {
    fn expr(e: &Expr, out: &mut HashSet<String>) {
        match e {
            Expr::Name(_, n) => {
                out.insert(n.clone());
            }
            Expr::Quantity(_, x, _) | Expr::Convert(_, x, _) | Expr::Unary(_, _, x) | Expr::Field(_, x, _) => expr(x, out),
            Expr::List(_, xs) => xs.iter().for_each(|x| expr(x, out)),
            Expr::Map(_, kv) => kv.iter().for_each(|(k, v)| {
                expr(k, out);
                expr(v, out)
            }),
            Expr::Range(_, a, b) | Expr::Binary(_, _, a, b) | Expr::Index(_, a, b) => {
                expr(a, out);
                expr(b, out)
            }
            Expr::Call(_, f, args, named) => {
                expr(f, out);
                args.iter().for_each(|x| expr(x, out));
                named.iter().for_each(|(_, x)| expr(x, out));
            }
            Expr::Sum(_, v, it, b) => {
                out.insert(v.clone());
                expr(it, out);
                expr(b, out)
            }
            _ => {}
        }
    }
    fn stmts(body: &[Stmt], out: &mut HashSet<String>) {
        for st in body {
            match st {
                Stmt::Decl { name, value, .. } => {
                    out.insert(name.clone());
                    expr(value, out)
                }
                Stmt::Assign { target, value, .. } => {
                    expr(target, out);
                    expr(value, out)
                }
                Stmt::Fn { name, body, .. } => {
                    out.insert(name.clone());
                    stmts(body, out)
                }
                Stmt::Task { name, body, contracts, .. } => {
                    out.insert(name.clone());
                    for c in contracts {
                        if let Contract::Memory(_, e) | Contract::Latency(_, e) = c {
                            expr(e, out);
                        }
                    }
                    stmts(body, out)
                }
                Stmt::Return { value: Some(v), .. } => expr(v, out),
                Stmt::If { cond, then, other, .. } => {
                    expr(cond, out);
                    stmts(then, out);
                    if let Some(o) = other {
                        stmts(o, out);
                    }
                }
                Stmt::While { cond, body, .. } => {
                    expr(cond, out);
                    stmts(body, out)
                }
                Stmt::For { var, iter, body, .. } => {
                    out.insert(var.clone());
                    expr(iter, out);
                    stmts(body, out)
                }
                Stmt::Expr { expr: e, .. } => expr(e, out),
                _ => {}
            }
        }
    }
    let mut out = HashSet::new();
    stmts(body, &mut out);
    out
}

/// Built-ins that can give back one of their own arguments (value(xs), max(a, b)),
/// whose result must still be copied when it is bound.
fn returns_argument(e: &Expr) -> bool {
    matches!(e, Expr::Call(_, f, _, _) if matches!(&**f, Expr::Name(_, n) if ["value", "max", "min"].contains(&n.as_str())))
}

fn is_tensor_type(t: &str) -> bool {
    ["Tensor", "Matrix", "Vector"].contains(&split_type(t).0)
}

/// A built-in option's default.
#[derive(Clone, Copy)]
enum Opt {
    Required,
    None,
    Int(i64),
    Text(&'static str),
}

/// The built-ins that take named options: their parameters in order, with defaults.
const OPTIONS: &[(&str, &[(&str, Opt)])] = &[
    ("store", &[("dim", Opt::Int(256))]),
    ("vectors", &[("folder", Opt::Required), ("words", Opt::Int(64)), ("piece", Opt::None), ("dim", Opt::Int(256))]),
    ("search", &[("st", Opt::Required), ("q", Opt::Required), ("top", Opt::Int(5)), ("where", Opt::None),
                 ("mode", Opt::Text("hybrid")), ("vector", Opt::None)]),
    ("embed", &[("v", Opt::Required), ("dim", Opt::Int(256))]),
    ("tone", &[("freq", Opt::Required), ("duration", Opt::Required), ("rate", Opt::Int(16000))]),
    ("silence", &[("duration", Opt::Required), ("rate", Opt::Int(16000))]),
    ("tensor", &[("v", Opt::Required), ("dtype", Opt::None)]),
    ("round", &[("x", Opt::Required), ("n", Opt::Int(0))]),
    ("quantize", &[("t", Opt::Required), ("bits", Opt::Required), ("per_row", Opt::None)]),
    ("read", &[("p", Opt::Required), ("quantize", Opt::None), ("key", Opt::None), ("sha512", Opt::None)]),
    ("write", &[("p", Opt::Required), ("value", Opt::Required), ("key", Opt::None)]),
];

/// Built-ins that make a new tensor, image or audio, which a running task's budget pays for.
const TENSOR_MAKERS: &[&str] = &["tensor", "zeros", "ones", "eye", "rand", "reshape", "quantize", "dequantize", "transpose", "hadamard", "conv", "pool", "concat", "permute", "take",
                                 "relu", "softmax", "sqrt", "exp", "log", "abs", "read", "image", "gray", "resize",
                                 "crop", "flip", "pixels", "tone", "silence", "volume", "mix", "samples", "trim"];

/// Expressions whose value is brand new, so binding it needs no copy (FRESH).
fn fresh(e: &Expr) -> bool {
    matches!(e, Expr::List(..) | Expr::Map(..) | Expr::Range(..) | Expr::Binary(..) | Expr::Int(..)
        | Expr::Float(..) | Expr::Str(..) | Expr::Quantity(..) | Expr::Sum(..) | Expr::Unary(..) | Expr::Convert(..))
}

/// Restart key meaning "this program has tasks": lower again counting allocations.
const TASKS_KEY: &str = "@tasks";

/// Where `import a.b` finds a/b.nn: next to the file that imports it (`here`), next to
/// the main program (`root`), or in the folder above the main program; the first that
/// exists (else the main program's, for the "cannot find module" message). Last comes
/// Nunn's own library (decision 270): the package in the folder lib at or above the folder
/// nunnc is in. Where there is
/// no such file but a package's folder (package.rs) of that name, it is the package's main.nn.
pub fn find_module(root: &std::path::Path, here: &std::path::Path, rel: &std::path::Path) -> std::path::PathBuf {
    let exe = std::env::current_exe().and_then(std::fs::canonicalize).unwrap_or_default();
    let library = exe.ancestors().map(|d| d.join("lib")).find(|d| d.join(crate::package::MANIFEST).exists());
    for folder in [here.to_path_buf(), root.to_path_buf(), root.join("..")].into_iter().chain(library) {
        let mut full = folder.join(rel);
        if !full.exists() && full.with_extension("").join(crate::package::MANIFEST).exists() {
            full = full.with_extension("").join("main.nn");
        }
        if full.exists() {
            return full;
        }
    }
    root.join(rel)
}

/// Lowers a program; `root` is its folder, where imports start.
pub fn lower(prog: &[Stmt], root: &std::path::Path) -> Result<Module, NunnError> {
    let mut forced = HashSet::new();
    for _ in 0..200 {
        let mut l = Lowerer::new(forced.clone(), root);
        match l.program(prog) {
            Ok(m) => return Ok(m),
            Err(LErr::Fail(e)) => return Err(e),
            Err(LErr::Restart(key)) => {
                if std::env::var("NUNN_DEBUG").is_ok() {
                    eprintln!("restart: {}", key);
                }
                forced.insert(key);
            }
        }
    }
    Err(NunnError::new("the compiler could not settle the types of this program", 1))
}

impl Lowerer {
    fn new(forced: HashSet<String>, root: &std::path::Path) -> Self {
        Lowerer {
            forced: forced.clone(),
            nested: HashMap::new(),
            funcs: vec![None],
            sigs: vec![None],
            globals: vec![],
            global_types: HashMap::new(),
            at_field: None,
            records: vec![],
            ns: Ns::default(),
            modules: vec![],
            module_paths: HashMap::new(),
            root: root.to_path_buf(),
            dirs: vec![],
            b: Builder::new("main", None, IrTy::Val, true),
            tasks: forced.contains(TASKS_KEY),
            task_contracts: HashMap::new(),
            fn_decls: vec![],
        }
    }

    fn program(&mut self, prog: &[Stmt]) -> LResult<Module> {
        self.ns = Ns { id: usize::MAX, ..Default::default() };
        self.lower_file(prog, 0)?;
        let funcs = std::mem::take(&mut self.funcs).into_iter().map(|f| f.expect("every function lowered")).collect();
        Ok(Module { funcs, globals: self.globals.clone(), records: self.records.clone() })
    }

    /// Lowers one file: its functions, record defaults and top-level code, which
    /// becomes function `init`.
    fn lower_file(&mut self, prog: &[Stmt], init: usize) -> LResult<()> {
        // every top-level function and record first, so code can name ones defined later
        let mut bodies = vec![];
        let mut defaults = vec![];
        for st in prog {
            match st {
                Stmt::Fn { line, name, params, ret, body } | Stmt::Task { line, name, params, ret, body, .. } => {
                    if let Stmt::Task { contracts, .. } = st {
                        if !self.tasks {
                            return Err(LErr::Restart(TASKS_KEY.to_string()));
                        }
                        self.task_contracts.insert(self.funcs.len(), contracts.clone());
                    }
                    if self.ns.fn_index.contains_key(name) {
                        return unsupported("a function defined twice", *line);
                    }
                    let mut ps = vec![];
                    for p in params {
                        let t = match &p.ty {
                            Some(t) => decl_ir(t, *line)?,
                            None => IrTy::Val,
                        };
                        ps.push((p.name.clone(), p.ty.clone(), t));
                    }
                    let ret_ty = match ret {
                        Some(t) => decl_ir(t, *line)?,
                        None => IrTy::Val,
                    };
                    let id = self.funcs.len();
                    self.funcs.push(None);
                    self.sigs.push(Some(FnSig { name: name.clone(), params: ps, ret: ret.clone(), ret_ty }));
                    self.ns.fn_index.insert(name.clone(), id);
                    bodies.push((id, body.clone()));
                }
                Stmt::Record { name, fields, .. } => {
                    let mut fs = vec![];
                    for f in fields {
                        let d = f.default.as_ref().map(|d| {
                            let id = self.funcs.len();
                            self.funcs.push(None);
                            self.sigs.push(None);
                            defaults.push((id, format!("{}.{}", name, f.name), d.clone()));
                            id
                        });
                        fs.push((f.name.clone(), f.ty.clone(), d));
                    }
                    self.ns.rec_index.insert(name.clone(), self.records.len());
                    self.records.push(RecordType { name: name.clone(), fields: fs });
                }
                Stmt::Decl { name, .. } => {
                    self.ns.top_names.insert(name.clone());
                }
                _ => {}
            }
        }
        let file = self.ns.file.clone();
        // the top level
        self.b = Builder::new("main", None, IrTy::Val, true);
        self.b.celled = celled_names(prog, false);
        // the program's own names are found as globals, whichever function uses them; only
        // those declared inside its blocks can be a nested function's "declared further on"
        let blocks: Vec<Stmt> = prog.iter()
            .filter(|s| matches!(s, Stmt::If { .. } | Stmt::While { .. } | Stmt::For { .. })).cloned().collect();
        self.fn_decls = vec![declared_names(&blocks, &[])];
        if file.is_some() {
            // which file the module's number stands for, before anything can go wrong in it
            let id = self.ns.id as i64 + 1;
            let (r, t) = self.konst(IrTy::I64, |d| Inst::ConstI(d, id));
            let v = self.boxed(r, t, 0);
            self.konst(IrTy::Val, |d| Inst::CallBuiltin(d, "module_file", vec![v], 0));
        }
        self.block(prog)?;
        self.b.term(Term::Ret(None));
        self.finish_func(init, vec![], &file);
        for (id, body) in bodies {
            let sig = self.sigs[id].clone().unwrap();
            self.b = Builder::new(&sig.name, sig.ret.clone(), sig.ret_ty, false);
            let regs: Vec<Reg> = sig.params.iter().map(|(_, _, t)| self.b.reg(*t)).collect();
            if let Some(contracts) = self.task_contracts.get(&id).cloned() {
                // contracts are worked out where the task was defined, before its parameters exist
                self.task_enter(&sig.name, &contracts)?;
            }
            self.b.celled = celled_names(&body, true);
            self.fn_decls = vec![declared_names(&body, &[])];
            for ((p, decl, t), reg) in sig.params.iter().zip(&regs) {
                let key = format!("{}:{}:param:{}", self.ns.id, sig.name, p);
                self.bind(p, *reg, *t, decl.clone(), key);
            }
            self.block(&body)?;
            // reaching the end
            match &sig.ret {
                Some(t) => {
                    self.b.emit(Inst::NoResult(sig.name.clone(), t.replace(',', ", ")));
                    self.b.term(Term::Ret(None));
                }
                None => {
                    let r = self.b.reg(IrTy::Val);
                    self.b.emit(Inst::ConstV(r, Value::None));
                    self.leave_task();
                    self.b.term(Term::Ret(Some(r)));
                }
            }
            self.finish_func(id, regs, &file);
            self.funcs[id].as_mut().unwrap().param_decls =
                sig.params.iter().map(|(p, d, _)| (p.clone(), d.clone())).collect();
        }
        // record defaults: worked out each time a record is built, like a function body
        for (id, name, d) in defaults {
            self.b = Builder::new(&name, None, IrTy::Val, false);
            let (r, t) = self.expr(&d)?;
            let v = self.boxed(r, t, 0);
            self.b.term(Term::Ret(Some(v)));
            self.finish_func(id, vec![], &file);
        }
        Ok(())
    }

    /// fn inside a block or another function: a closure. The variables it uses from
    /// around it live in cells, which it receives as hidden first parameters.
    fn nested_fn_or_task(&mut self, line: usize, name: &str, params: &[Param], ret: &Option<String>, body: &[Stmt],
                         contracts: Option<&Vec<Contract>>) -> LResult<()> {
        let mut ps = vec![];
        for p in params {
            let t = match &p.ty {
                Some(t) => decl_ir(t, line)?,
                None => IrTy::Val,
            };
            ps.push((p.name.clone(), p.ty.clone(), t));
        }
        let ret_ty = match ret {
            Some(t) => decl_ir(t, line)?,
            None => IrTy::Val,
        };
        // its own name first, so its body can call it
        let own_slot = self.new_slot(name, IrTy::Val, None, line);
        self.nested.insert(own_slot.key.clone(), params.iter().map(|p| p.name.clone()).collect());
        let mut used = names_used(body);
        if let Some(cs) = contracts {
            // a task's contracts are worked out where it was defined: they may use local names
            for c in cs {
                if let Contract::Memory(_, e) | Contract::Latency(_, e) = c {
                    used.extend(names_used(&[Stmt::Expr { line, expr: e.clone() }]));
                }
            }
        }
        let mut caps: Vec<(String, Reg, Slot)> = vec![];
        for scope in self.b.scopes.iter().rev() {
            for (n, slot) in scope {
                if let Place::Cell(c) = slot.place {
                    if used.contains(n) && !caps.iter().any(|(x, _, _)| x == n) {
                        caps.push((n.clone(), c, slot.clone()));
                    }
                }
            }
        }
        caps.sort_by(|a, b| a.0.cmp(&b.0));
        // a name declared further on in an enclosing function is not visible yet here, but
        // the interpreter's live environment would show it to later calls
        let own = declared_names(body, params); // its own names (loop variables, locals)
        for n in &used {
            if !caps.iter().any(|(c, _, _)| c == n) && !own.contains(n)
                && self.fn_decls.iter().any(|d| d.contains(n)) && n != name
            {
                return unsupported("a nested function that uses a variable declared after it", line);
            }
        }
        let id = self.funcs.len();
        self.funcs.push(None);
        self.sigs.push(Some(FnSig { name: name.to_string(), params: ps.clone(), ret: ret.clone(), ret_ty }));
        let file = self.ns.file.clone();
        let outer = std::mem::replace(&mut self.b, Builder::new(name, ret.clone(), ret_ty, false));
        self.b.celled = celled_names(body, true);
        self.fn_decls.push(declared_names(body, params));
        let mut regs = vec![];
        for (n, _, slot) in &caps {
            let r = self.b.reg(IrTy::Val);
            regs.push(r);
            self.b.scopes[0].insert(n.clone(), Slot { place: Place::Cell(r), ..slot.clone() });
        }
        let preg: Vec<Reg> = ps.iter().map(|(_, _, t)| self.b.reg(*t)).collect();
        regs.extend(&preg);
        let mut r = Ok(());
        if let Some(cs) = contracts {
            // contracts first, before the parameters exist (as at the top level)
            r = self.task_enter(name, cs);
        }
        for ((p, decl, t), reg) in ps.iter().zip(&preg) {
            let key = format!("{}:{}:{}:param:{}", self.ns.id, name, line, p);
            self.bind(p, *reg, *t, decl.clone(), key);
        }
        let r = r.and_then(|_| self.block(body));
        if r.is_ok() {
            match ret {
                Some(t) => {
                    self.b.emit(Inst::NoResult(name.to_string(), t.replace(',', ", ")));
                    self.b.term(Term::Ret(None));
                }
                None => {
                    let v = self.b.reg(IrTy::Val);
                    self.b.emit(Inst::ConstV(v, Value::None));
                    self.leave_task();
                    self.b.term(Term::Ret(Some(v)));
                }
            }
            self.finish_func(id, regs, &file);
            let f = self.funcs[id].as_mut().unwrap();
            f.captures = caps.len();
            f.param_decls = caps.iter().map(|_| (String::new(), None))
                .chain(ps.iter().map(|(p, d, _)| (p.clone(), d.clone()))).collect();
        }
        self.b = outer;
        self.fn_decls.pop();
        r?;
        let cells: Vec<Reg> = caps.iter().map(|(_, c, _)| *c).collect();
        let (v, _) = self.konst(IrTy::Val, |d| Inst::Closure(d, id, cells));
        self.write(&own_slot, v);
        Ok(())
    }

    /// record inside a block or function: a record type known from here to the end of
    /// the block. Field defaults may only use names from the top level.
    fn local_record(&mut self, line: usize, name: &str, fields: &[Field]) -> LResult<()> {
        let locals: HashSet<String> = self.b.scopes.iter().flat_map(|s| s.keys().cloned()).collect();
        for f in fields {
            if let Some(d) = &f.default {
                let used = names_used(&[Stmt::Expr { line, expr: d.clone() }]);
                if used.iter().any(|n| locals.contains(n) || self.fn_decls.iter().any(|ds| ds.contains(n))) {
                    return unsupported("a record whose defaults use local variables", line);
                }
            }
        }
        let file = self.ns.file.clone();
        let mut fs = vec![];
        for f in fields {
            let d = match &f.default {
                Some(d) => {
                    let id = self.funcs.len();
                    self.funcs.push(None);
                    self.sigs.push(None);
                    let outer = std::mem::replace(&mut self.b, Builder::new(&format!("{}.{}", name, f.name), None,
                                                                            IrTy::Val, false));
                    let r = self.expr(d);
                    if let Ok((r, t)) = r {
                        let v = self.boxed(r, t, 0);
                        self.b.term(Term::Ret(Some(v)));
                        self.finish_func(id, vec![], &file);
                    }
                    self.b = outer;
                    r?;
                    Some(id)
                }
                None => None,
            };
            fs.push((f.name.clone(), f.ty.clone(), d));
        }
        let rid = self.records.len();
        self.records.push(RecordType { name: name.to_string(), fields: fs });
        let key = format!("{}:{}:{}:record:{}", self.ns.id, self.b.name, line, name);
        self.b.scopes.last_mut().unwrap().insert(name.to_string(),
            Slot { place: Place::Record(rid), ty: IrTy::Val, declared: None, key });
        Ok(())
    }

    fn finish_func(&mut self, id: usize, params: Vec<Reg>, file: &Option<(String, String)>) {
        let b = std::mem::replace(&mut self.b, Builder::new("", None, IrTy::Val, false));
        let mut f = b.finish(params);
        f.file = file.clone();
        self.funcs[id] = Some(f);
    }

    /// import lib.geometry as geo: lowers the module once and runs its top level here.
    fn import(&mut self, line: usize, path: &str, alias: &str) -> LResult<()> {
        let rel: std::path::PathBuf = path.split('.').collect::<std::path::PathBuf>().with_extension("nn");
        let here = self.dirs.last().cloned().unwrap_or_else(|| self.root.clone());
        let full = find_module(&self.root, &here, &rel);
        let key = std::fs::canonicalize(&full).unwrap_or(full.clone());
        let (ns_index, init) = match self.module_paths.get(&key) {
            Some(x) => *x,
            None => {
                let src = crate::package::read_module(&full, &self.root, line, false).map_err(LErr::Fail)?.ok_or_else(|| {
                    LErr::Fail(NunnError::new(format!("cannot find module '{}'", path), line))
                })?;
                // the module's number: modules it imports get the next ones
                let id = self.modules.len();
                let file = key.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let named = (file, src);
                let in_file = |e: NunnError| e.in_file(|m| (m == id + 1).then(|| named.clone()));
                let prog = crate::parser::parse_module(&named.1, id + 1).map_err(|e| LErr::Fail(in_file(e)))?;
                let init = self.funcs.len();
                self.funcs.push(None);
                self.sigs.push(None);
                self.modules.push(Ns::default());
                let outer = std::mem::replace(&mut self.ns, Ns { id, file: Some(named.clone()), ..Default::default() });
                let outer_b = std::mem::replace(&mut self.b, Builder::new("", None, IrTy::Val, false));
                let outer_decls = std::mem::take(&mut self.fn_decls);
                self.dirs.push(key.parent().map(|d| d.to_path_buf()).unwrap_or_else(|| self.root.clone()));
                let r = self.lower_file(&prog, init);
                self.dirs.pop();
                self.b = outer_b;
                self.fn_decls = outer_decls;
                let done = std::mem::replace(&mut self.ns, outer);
                r.map_err(|e| match e {
                    LErr::Fail(e) => LErr::Fail(in_file(e)),
                    restart => restart,
                })?;
                self.modules[id] = done;
                self.module_paths.insert(key, (id, init));
                (id, init)
            }
        };
        self.b.emit(Inst::Import(init));
        self.ns.imports.insert(alias.to_string(), ns_index);
        Ok(())
    }

    /// geo.name: what a module's top level defines under that name.
    fn member(&self, obj: &Expr, name: &str) -> Option<(Ns, Member)> {
        let Expr::Name(_, alias) = obj else { return None };
        if self.b.scopes.iter().any(|s| s.contains_key(alias)) || self.ns.global_index.contains_key(alias) {
            return None;
        }
        let m = self.modules.get(*self.ns.imports.get(alias)?)?;
        let member = if let Some(&g) = m.global_index.get(name) {
            Member::Global(g)
        } else if let Some(&f) = m.fn_index.get(name) {
            Member::Fn(f)
        } else if let Some(&r) = m.rec_index.get(name) {
            Member::Record(r)
        } else {
            return None;
        };
        Some((m.clone(), member))
    }

    // -------------------------------------------------------------- names
    fn find(&self, name: &str) -> Option<Slot> {
        for s in self.b.scopes.iter().rev() {
            if let Some(slot) = s.get(name) {
                return Some(slot.clone());
            }
        }
        if let Some(&g) = self.ns.global_index.get(name) {
            let gl = &self.globals[g];
            let declared = self.global_types.get(&g).cloned();
            return Some(Slot { place: Place::Global(g), ty: gl.ty, declared, key: format!("global:{}:{}", self.ns.id, name) });
        }
        None
    }

    /// A variable is about to be declared: its register or global, and its type.
    fn new_slot(&mut self, name: &str, ty: IrTy, declared: Option<String>, line: usize) -> Slot {
        let at_top = self.b.is_main && self.b.scopes.len() == 1;
        let key = if at_top {
            format!("global:{}:{}", self.ns.id, name)
        } else {
            format!("{}:{}:{}:{}", self.ns.id, self.b.name, line, name)
        };
        let ty = if declared.is_none() && self.forced.contains(&key) { IrTy::Val } else { ty };
        let (place, ty) = if at_top {
            let g = self.globals.len();
            self.globals.push(Global { name: name.to_string(), ty });
            self.ns.global_index.insert(name.to_string(), g);
            if let Some(d) = &declared {
                self.global_types.insert(g, d.clone());
            }
            (Place::Global(g), ty)
        } else if self.b.celled.contains(name) {
            // each time the declaration runs it makes a new cell, as the interpreter makes
            // a new binding
            let c = self.b.reg(IrTy::Val);
            let none = self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)).0;
            self.b.emit(Inst::NewCell(c, none));
            (Place::Cell(c), IrTy::Val)
        } else {
            (Place::Local(self.b.reg(ty)), ty)
        };
        let slot = Slot { place, ty, declared, key };
        self.b.scopes.last_mut().unwrap().insert(name.to_string(), slot.clone());
        slot
    }

    /// Binds a name in the innermost scope to a value already in a register (a
    /// parameter, a loop variable): in a cell when a nested function uses the name.
    fn bind(&mut self, name: &str, r: Reg, ty: IrTy, declared: Option<String>, key: String) {
        let slot = if self.b.celled.contains(name) {
            let v = self.boxed(r, ty, 0);
            let c = self.b.reg(IrTy::Val);
            self.b.emit(Inst::NewCell(c, v));
            Slot { place: Place::Cell(c), ty: IrTy::Val, declared, key }
        } else {
            Slot { place: Place::Local(r), ty, declared, key }
        };
        self.b.scopes.last_mut().unwrap().insert(name.to_string(), slot);
    }

    fn read(&mut self, slot: &Slot, line: usize) -> Reg {
        match slot.place {
            Place::Local(r) => r,
            Place::Cell(c) => {
                let r = self.b.reg(IrTy::Val);
                self.b.emit(Inst::CellGet(r, c));
                r
            }
            Place::Record(_) => self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)).0, // refused before
            Place::Global(g) => {
                let r = self.b.reg(slot.ty);
                self.b.emit(Inst::GlobalGet(r, g, line));
                r
            }
        }
    }

    fn write(&mut self, slot: &Slot, value: Reg) {
        match slot.place {
            Place::Local(r) => self.b.emit(Inst::Copy(r, value)),
            Place::Global(g) => self.b.emit(Inst::GlobalSet(g, value)),
            Place::Cell(c) => self.b.emit(Inst::CellSet(c, value)),
            Place::Record(_) => {}
        }
    }

    // -------------------------------------------------------------- conversions
    /// Brings a value to the IR type `to`, checking it against a declared type.
    fn coerce(&mut self, r: Reg, from: IrTy, to: IrTy, check: Option<TypeCheck>, line: usize) -> Reg {
        if from == to {
            if to == IrTy::Val {
                if let Some(c) = check {
                    if is_tensor_type(&c.typ) {
                        // a tensor is stored as its declared number type
                        let d = self.b.reg(IrTy::Val);
                        self.b.emit(Inst::CheckConv(d, r, c, line));
                        return d;
                    }
                    self.b.emit(Inst::CheckType(r, c, line));
                }
            }
            return r;
        }
        match (from, to) {
            (IrTy::I64, IrTy::F64) => {
                let d = self.b.reg(IrTy::F64);
                self.b.emit(Inst::IntToF64(d, r));
                d
            }
            (_, IrTy::Val) => {
                let d = self.b.reg(IrTy::Val);
                self.b.emit(Inst::Box(d, r));
                if let Some(c) = check {
                    self.b.emit(Inst::CheckType(d, c, line));
                }
                d
            }
            (IrTy::Val, _) => {
                let d = self.b.reg(to);
                self.b.emit(Inst::Unbox(d, r, check, line));
                d
            }
            _ => {
                // a plain value of the wrong kind: let the runtime report it
                let v = self.coerce(r, from, IrTy::Val, None, line);
                self.coerce(v, IrTy::Val, to, check, line)
            }
        }
    }

    fn boxed(&mut self, r: Reg, t: IrTy, line: usize) -> Reg {
        self.coerce(r, t, IrTy::Val, None, line)
    }

    fn owned(&mut self, r: Reg, t: IrTy, e: &Expr, line: usize) -> Reg {
        if t != IrTy::Val || fresh(e) {
            return r;
        }
        if self.made_by_call(e) && !returns_argument(e) {
            // a new value nobody else has: the interpreter does not copy it either (and
            // a copied store would reseed its graph's random numbers)
            return r;
        }
        let d = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Own(d, r));
        if !self.made_by_call(e) {
            self.charge(ChargeKind::Owned(d), None, line);
        }
        d
    }

    /// A built-in's result or a new record: the interpreter knows nobody else has
    /// it (last_fresh), so binding it is not counted as a copy.
    fn made_by_call(&self, e: &Expr) -> bool {
        match e {
            Expr::Call(_, f, _, _) => match &**f {
                Expr::Name(_, n) => self.find(n).is_none() && !self.ns.fn_index.contains_key(n),
                Expr::Field(_, obj, name) => matches!(self.member(obj, name), Some((_, Member::Record(_)))),
                _ => false,
            },
            _ => false,
        }
    }

    /// Does working out e call a function of the program (anything but a plain built-in)?
    fn runs_program_code(&self, e: &Expr) -> bool {
        match e {
            Expr::Call(_, f, args, named) => {
                let plain = matches!(&**f, Expr::Name(_, n) if n != "push" && n != "remove" && n != "add") && self.made_by_call(e);
                !plain || args.iter().chain(named.iter().map(|(_, x)| x)).any(|x| self.runs_program_code(x))
            }
            Expr::Convert(_, x, _) | Expr::Unary(_, _, x) | Expr::Field(_, x, _) => self.runs_program_code(x),
            Expr::List(_, xs) => xs.iter().any(|x| self.runs_program_code(x)),
            Expr::Map(_, kv) => kv.iter().any(|(k, v)| self.runs_program_code(k) || self.runs_program_code(v)),
            Expr::Range(_, a, b) | Expr::Binary(_, _, a, b) | Expr::Index(_, a, b) | Expr::Sum(_, _, a, b) => {
                self.runs_program_code(a) || self.runs_program_code(b)
            }
            _ => false,
        }
    }

    /// Counts an allocation against running tasks' budgets (only in programs with tasks).
    fn charge(&mut self, k: ChargeKind, cond: Option<Reg>, line: usize) {
        if self.tasks {
            self.b.emit(Inst::Charge(k, cond, line));
        }
    }

    /// The start of a task's body: work out its contracts and open its region.
    fn task_enter(&mut self, name: &str, contracts: &[Contract]) -> LResult<()> {
        let (mut budget, mut latency, mut power) = (None, None, None);
        // the memory limit is worked out (and checked) before the latency limit
        for c in contracts {
            if let Contract::Memory(l, e) = c {
                let (r, t) = self.expr(e)?;
                budget = Some((self.boxed(r, t, *l), *l));
            }
        }
        for c in contracts {
            match c {
                Contract::Latency(l, e) => {
                    let (r, t) = self.expr(e)?;
                    latency = Some((self.boxed(r, t, *l), *l));
                }
                Contract::Power(_, p) => {
                    power = Some(match p.as_str() {
                        "eco" => "eco",
                        "max" => "max",
                        _ => "balanced",
                    })
                }
                Contract::Memory(..) => {}
            }
        }
        self.b.emit(Inst::TaskEnter(name.to_string(), budget, latency, power));
        self.b.in_task = true;
        Ok(())
    }

    fn leave_task(&mut self) {
        if self.b.in_task {
            self.b.emit(Inst::TaskLeave);
        }
    }

    fn truthy(&mut self, r: Reg, t: IrTy, line: usize) -> Reg {
        if t == IrTy::Bool {
            return r;
        }
        let v = self.boxed(r, t, line);
        let d = self.b.reg(IrTy::Bool);
        self.b.emit(Inst::Truthy(d, v, line));
        d
    }

    // -------------------------------------------------------------- statements
    fn block(&mut self, body: &[Stmt]) -> LResult<()> {
        for st in body {
            self.stmt(st)?;
        }
        Ok(())
    }

    fn scoped(&mut self, body: &[Stmt]) -> LResult<()> {
        self.b.scopes.push(HashMap::new());
        let r = self.block(body);
        self.b.scopes.pop();
        r
    }

    fn stmt(&mut self, st: &Stmt) -> LResult<()> {
        match st {
            Stmt::Expr { expr, .. } => {
                self.expr(expr)?;
            }
            Stmt::Decl { line, name, ty, value, .. } => {
                let (r, t) = self.expr(value)?;
                let r = self.owned(r, t, value, *line);
                let (target, check) = match ty {
                    Some(d) => (decl_ir(d, *line)?, Some(TypeCheck { typ: d.clone(), name: name.clone(), who: None })),
                    None => (t, None),
                };
                let slot = self.new_slot(name, target, ty.clone(), *line);
                let v = self.coerce(r, t, slot.ty, check, *line);
                self.write(&slot, v);
            }
            Stmt::Assign { line, target, value } => self.assign(*line, target, value)?,
            Stmt::Fn { line, name, params, ret, body } => {
                if !(self.b.is_main && self.b.scopes.len() == 1) {
                    self.nested_fn_or_task(*line, name, params, ret, body, None)?;
                }
            }
            Stmt::Task { line, name, params, ret, body, contracts } => {
                if !(self.b.is_main && self.b.scopes.len() == 1) {
                    if !self.tasks {
                        return Err(LErr::Restart(TASKS_KEY.to_string()));
                    }
                    self.nested_fn_or_task(*line, name, params, ret, body, Some(contracts))?;
                }
            }
            Stmt::Record { line, name, fields } => {
                if !(self.b.is_main && self.b.scopes.len() == 1) {
                    self.local_record(*line, name, fields)?;
                }
            }
            Stmt::Import { line, path, alias } => self.import(*line, path, alias)?,
            Stmt::Return { line, value } => {
                let check = self.b.ret.clone().map(|t| TypeCheck {
                    typ: t,
                    name: self.b.name.clone(),
                    who: Some(format!("the result of {}()", self.b.name)),
                });
                match value {
                    Some(v) if !matches!(v, Expr::None(_)) => {
                        let (r, t) = self.expr(v)?;
                        let to = self.b.ret_ty;
                        let r = self.coerce(r, t, to, check, *line);
                        self.leave_task();
                        self.b.term(Term::Ret(Some(r)));
                    }
                    _ => {
                        if let Some(t) = self.b.ret.clone() {
                            let name = self.b.name.clone();
                            self.b.emit(Inst::NoResult(name, t.replace(',', ", ")));
                            self.b.term(Term::Ret(None));
                        } else {
                            let r = self.b.reg(IrTy::Val);
                            self.b.emit(Inst::ConstV(r, Value::None));
                            self.leave_task();
                            self.b.term(Term::Ret(Some(r)));
                        }
                    }
                }
                self.b.start_dead();
            }
            Stmt::Break(_) => {
                let (_, brk) = *self.b.loops.last().unwrap();
                self.b.term(Term::Jmp(brk));
                self.b.start_dead();
            }
            Stmt::Continue(_) => {
                let (cont, _) = *self.b.loops.last().unwrap();
                self.b.term(Term::Jmp(cont));
                self.b.start_dead();
            }
            Stmt::If { line, cond, then, other } => {
                let (c, t) = self.expr(cond)?;
                let c = self.truthy(c, t, *line);
                let (bt, be, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.term(Term::Br(c, bt, be));
                self.b.switch(bt);
                self.scoped(then)?;
                self.b.term(Term::Jmp(done));
                self.b.switch(be);
                if let Some(o) = other {
                    self.scoped(o)?;
                }
                self.b.term(Term::Jmp(done));
                self.b.switch(done);
            }
            Stmt::While { line, cond, body } => {
                let guard = self.b.reg(IrTy::I64);
                self.b.emit(Inst::ConstI(guard, 0));
                let (head, inner, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.term(Term::Jmp(head));
                self.b.switch(head);
                let (c, t) = self.expr(cond)?;
                let c = self.truthy(c, t, *line);
                self.b.term(Term::Br(c, inner, done));
                self.b.switch(inner);
                self.b.emit(Inst::LoopGuard(guard, *line));
                self.b.loops.push((head, done));
                self.scoped(body)?;
                self.b.loops.pop();
                self.b.term(Term::Jmp(head));
                self.b.switch(done);
            }
            Stmt::For { line, var, iter, body } => self.for_loop(*line, var, iter, body)?,
        }
        Ok(())
    }

    fn for_loop(&mut self, line: usize, var: &str, iter: &Expr, body: &[Stmt]) -> LResult<()> {
        // a range of whole numbers counts in a machine register
        if let Expr::Range(rl, a, b) = iter {
            let (ra, ta) = self.expr(a)?;
            let (rb, tb) = self.expr(b)?;
            if ta == IrTy::I64 && tb == IrTy::I64 {
                let i = self.b.reg(IrTy::I64);
                self.b.emit(Inst::Copy(i, ra));
                let end = self.b.reg(IrTy::I64);
                self.b.emit(Inst::Copy(end, rb));
                self.charge(ChargeKind::Span(i, end), None, *rl);
                let (head, inner, step, done) =
                    (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.term(Term::Jmp(head));
                self.b.switch(head);
                let c = self.b.reg(IrTy::Bool);
                self.b.emit(Inst::CmpI(c, "<=", i, end));
                self.b.term(Term::Br(c, inner, done));
                self.b.switch(inner);
                self.b.scopes.push(HashMap::new());
                let x = self.b.reg(IrTy::I64);
                self.b.emit(Inst::Copy(x, i));
                let key = format!("{}:{}:{}:{}", self.ns.id, self.b.name, line, var);
                self.bind(var, x, IrTy::I64, None, key);
                self.b.loops.push((step, done));
                let r = self.block(body);
                self.b.loops.pop();
                self.b.scopes.pop();
                r?;
                self.b.term(Term::Jmp(step));
                self.b.switch(step);
                let one = self.b.reg(IrTy::I64);
                self.b.emit(Inst::ConstI(one, 1));
                self.b.emit(Inst::BinI(i, "+", i, one, line));
                self.b.term(Term::Jmp(head));
                self.b.switch(done);
                return Ok(());
            }
            let (va, vb) = (self.boxed(ra, ta, *rl), self.boxed(rb, tb, *rl));
            let list = self.b.reg(IrTy::Val);
            self.b.emit(Inst::Range(list, va, vb, *rl));
            self.charge(ChargeKind::List(list), None, *rl);
            return self.items_loop(line, var, list, body);
        }
        let (r, t) = self.expr(iter)?;
        let v = self.boxed(r, t, line);
        self.items_loop(line, var, v, body)
    }

    /// for x in list/text: go through a snapshot of the items by position.
    fn items_loop(&mut self, line: usize, var: &str, value: Reg, body: &[Stmt]) -> LResult<()> {
        let items = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Items(items, value, line));
        let n = self.b.reg(IrTy::I64);
        self.b.emit(Inst::Len(n, items));
        let i = self.b.reg(IrTy::I64);
        self.b.emit(Inst::ConstI(i, 0));
        let (head, inner, step, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.b.term(Term::Jmp(head));
        self.b.switch(head);
        let c = self.b.reg(IrTy::Bool);
        self.b.emit(Inst::CmpI(c, "<", i, n));
        self.b.term(Term::Br(c, inner, done));
        self.b.switch(inner);
        let iv = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Box(iv, i));
        let x = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Index(x, items, iv, line));
        self.b.scopes.push(HashMap::new());
        let key = format!("{}:{}:{}:{}", self.ns.id, self.b.name, line, var);
        self.bind(var, x, IrTy::Val, None, key);
        self.b.loops.push((step, done));
        let r = self.block(body);
        self.b.loops.pop();
        self.b.scopes.pop();
        r?;
        self.b.term(Term::Jmp(step));
        self.b.switch(step);
        let one = self.b.reg(IrTy::I64);
        self.b.emit(Inst::ConstI(one, 1));
        self.b.emit(Inst::BinI(i, "+", i, one, line));
        self.b.term(Term::Jmp(head));
        self.b.switch(done);
        Ok(())
    }

    /// The declared type of a place: xs -> list<int>, xs[0] -> int.
    fn declared_type(&self, e: &Expr) -> Option<String> {
        match e {
            Expr::Name(_, n) => self.find(n).and_then(|s| s.declared),
            Expr::Index(_, x, _) => {
                crate::types::item_type(&self.declared_type(x)?)
            }
            _ => None,
        }
    }

    /// The declared type of a list or map that is changed in place, and how the place is
    /// named in messages. A record field's type is looked up while running: `at` is the
    /// record and the field that place() went through last, "grid[]" for an item of it.
    fn container_type(&mut self, e: &Expr, at: Option<(Reg, String)>) -> Option<Container> {
        let place = format!("'{}'", Self::place_text(e));
        let typ = self.declared_type(e);
        (typ.is_some() || at.is_some()).then(|| Container { field_of: if typ.is_some() { None } else { at }, typ, place })
    }

    fn place_text(e: &Expr) -> String {
        match e {
            Expr::Name(_, n) => n.clone(),
            Expr::Index(_, x, _) => format!("{}[…]", Self::place_text(x)),
            Expr::Field(_, x, f) => format!("{}.{}", Self::place_text(x), f),
            _ => "it".into(),
        }
    }

    fn assign(&mut self, line: usize, target: &Expr, value: &Expr) -> LResult<()> {
        let (r, t) = self.expr(value)?;
        let r = self.owned(r, t, value, line);
        match target {
            Expr::Name(_, name) => {
                let Some(slot) = self.find(name) else { return unsupported("this assignment", line) };
                let v = match &slot.declared {
                    Some(d) => {
                        let check = TypeCheck { typ: d.clone(), name: name.clone(), who: None };
                        self.coerce(r, t, slot.ty, Some(check), line)
                    }
                    None if t == slot.ty => r,
                    None if slot.ty == IrTy::Val => self.boxed(r, t, line),
                    None => return Err(LErr::Restart(slot.key)),
                };
                self.write(&slot, v);
            }
            Expr::Index(_, obj, idx) => {
                let (o, ot) = self.place(obj)?;
                let at = self.at_field.take();
                let o = self.boxed(o, ot, line);
                let (i, it) = self.expr(idx)?;
                let i = self.boxed(i, it, line);
                let v = self.boxed(r, t, line);
                let item = self.container_type(obj, at);
                let grows = if self.tasks {
                    let g = self.b.reg(IrTy::Bool);
                    self.b.emit(Inst::NewKey(g, o, i));
                    Some(g)
                } else {
                    None
                };
                self.b.emit(Inst::SetIndex(o, i, v, item, line));
                if grows.is_some() {
                    self.charge(ChargeKind::Fixed(16), grows, line);
                }
            }
            Expr::Field(_, obj, field) => {
                if self.member(obj, field).is_some() {
                    return unsupported("changing a module's names", line);
                }
                let (o, ot) = self.place(obj)?;
                let o = self.boxed(o, ot, line);
                let v = self.boxed(r, t, line);
                self.b.emit(Inst::SetField(o, field.clone(), v, line));
            }
            _ => return unsupported("this assignment", line),
        }
        Ok(())
    }

    // -------------------------------------------------------------- expressions
    fn konst(&mut self, t: IrTy, f: impl FnOnce(Reg) -> Inst) -> (Reg, IrTy) {
        let r = self.b.reg(t);
        self.b.emit(f(r));
        (r, t)
    }

    fn expr(&mut self, e: &Expr) -> LResult<(Reg, IrTy)> {
        Ok(match e {
            Expr::Int(line, s) => match s.replace('_', "").parse::<i64>() {
                Ok(v) => self.konst(IrTy::I64, |r| Inst::ConstI(r, v)),
                Err(_) => return unsupported("whole numbers this large", *line),
            },
            Expr::Float(_, f) => {
                let f = *f;
                self.konst(IrTy::F64, |r| Inst::ConstF(r, f))
            }
            Expr::Bool(_, b) => {
                let b = *b;
                self.konst(IrTy::Bool, |r| Inst::ConstB(r, b))
            }
            Expr::Str(_, s) => {
                let v = Value::text(s);
                self.konst(IrTy::Val, |r| Inst::ConstV(r, v))
            }
            Expr::None(_) => self.konst(IrTy::Val, |r| Inst::ConstV(r, Value::None)),
            Expr::Name(line, n) => {
                if let Some(slot) = self.find(n) {
                    if let Place::Record(_) = slot.place {
                        return unsupported("a record type used as a value", *line);
                    }
                    let r = self.read(&slot, *line);
                    return Ok((r, slot.ty));
                }
                if self.ns.top_names.contains(n) {
                    // a global used by a function before the top level reaches it
                    return unsupported("a function that uses a variable declared after it", *line);
                }
                if let Some(&f) = self.ns.fn_index.get(n) {
                    return Ok(self.konst(IrTy::Val, |r| Inst::FnRef(r, f)));
                }
                match n.as_str() {
                    "π" | "pi" => self.konst(IrTy::F64, |r| Inst::ConstF(r, std::f64::consts::PI)),
                    "τ" => self.konst(IrTy::F64, |r| Inst::ConstF(r, std::f64::consts::TAU)),
                    "e" => self.konst(IrTy::F64, |r| Inst::ConstF(r, std::f64::consts::E)),
                    "∞" => self.konst(IrTy::F64, |r| Inst::ConstF(r, f64::INFINITY)),
                    _ => match BUILTINS.iter().find(|b| **b == n.as_str()) {
                        Some(b) => self.konst(IrTy::Val, |r| Inst::ConstV(r, Value::Builtin(b))),
                        None => return unsupported(&format!("the built-in '{}'", n), *line),
                    },
                }
            }
            Expr::List(line, items) => {
                let mut regs = vec![];
                for it in items {
                    let (r, t) = self.expr(it)?;
                    let r = self.owned(r, t, it, *line);
                    regs.push(self.boxed(r, t, *line));
                }
                let n = regs.len();
                let r = self.konst(IrTy::Val, |d| Inst::MakeList(d, regs));
                self.charge(ChargeKind::Fixed(24 + 8 * n), None, *line);
                r
            }
            Expr::Range(line, a, b) => {
                let (ra, ta) = self.expr(a)?;
                let (rb, tb) = self.expr(b)?;
                let (va, vb) = (self.boxed(ra, ta, *line), self.boxed(rb, tb, *line));
                let r = self.konst(IrTy::Val, |d| Inst::Range(d, va, vb, *line));
                self.charge(ChargeKind::List(r.0), None, *line);
                r
            }
            Expr::Index(line, x, i) => {
                let (rx, tx) = self.expr(x)?;
                let (ri, ti) = self.expr(i)?;
                let (vx, vi) = (self.boxed(rx, tx, *line), self.boxed(ri, ti, *line));
                self.konst(IrTy::Val, |d| Inst::Index(d, vx, vi, *line))
            }
            Expr::Unary(line, op, x) => {
                let (r, t) = self.expr(x)?;
                if op == "not" {
                    let c = self.truthy(r, t, *line);
                    return Ok(self.konst(IrTy::Bool, |d| Inst::Not(d, c)));
                }
                match t {
                    IrTy::I64 => self.konst(IrTy::I64, |d| Inst::NegI(d, r, *line)),
                    IrTy::F64 => self.konst(IrTy::F64, |d| Inst::NegF(d, r)),
                    _ => {
                        let v = self.boxed(r, t, *line);
                        self.konst(IrTy::Val, |d| Inst::NegV(d, v, *line))
                    }
                }
            }
            Expr::Binary(line, op, a, b) => self.binary(*line, op, a, b)?,
            Expr::Sum(line, var, iter, body) => self.sum(*line, var, iter, body)?,
            Expr::Call(line, f, args, named) => self.call(*line, f, args, named)?,
            Expr::Quantity(_, num, atoms) => {
                let v = match &**num {
                    Expr::Int(_, s) => s.replace('_', "").parse::<f64>().unwrap_or(f64::NAN),
                    Expr::Float(_, f) => *f,
                    _ => f64::NAN,
                };
                let (dims, label, scale) = unit_scale(atoms);
                let q = Value::make_qty(v * scale, dims, Some(label.into()), scale);
                self.konst(IrTy::Val, |r| Inst::ConstV(r, q))
            }
            Expr::Convert(line, x, atoms) => {
                let (r, t) = self.expr(x)?;
                let v = self.boxed(r, t, *line);
                let (dims, label, scale) = unit_scale(atoms);
                self.konst(IrTy::Val, |d| Inst::Convert(d, v, dims, label, scale, *line))
            }
            Expr::Map(line, pairs) => {
                let (m, _) = self.konst(IrTy::Val, Inst::NewMap);
                for (k, v) in pairs {
                    let (rk, tk) = self.expr(k)?;
                    let vk = self.boxed(rk, tk, *line);
                    self.b.emit(Inst::CheckKey(vk, *line));
                    let (rv, tv) = self.expr(v)?;
                    let rv = self.owned(rv, tv, v, *line);
                    let vv = self.boxed(rv, tv, *line);
                    self.b.emit(Inst::SetIndex(m, vk, vv, None, *line));
                }
                self.charge(ChargeKind::Fixed(48 + 16 * pairs.len()), None, *line);
                (m, IrTy::Val)
            }
            Expr::Field(line, obj, name) => {
                if let Some((m, member)) = self.member(obj, name) {
                    let _ = m;
                    return match member {
                        Member::Global(g) => {
                            let t = self.globals[g].ty;
                            Ok(self.konst(t, |d| Inst::GlobalGet(d, g, *line)))
                        }
                        Member::Fn(f) => Ok(self.konst(IrTy::Val, |d| Inst::FnRef(d, f))),
                        Member::Record(_) => unsupported("a record type used as a value", *line),
                    };
                }
                let (o, ot) = self.expr(obj)?;
                let o = self.boxed(o, ot, *line);
                self.konst(IrTy::Val, |d| Inst::GetField(d, o, name.clone(), *line))
            }
        })
    }

    fn binary(&mut self, line: usize, op: &str, a: &Expr, b: &Expr) -> LResult<(Reg, IrTy)> {
        if op == "and" || op == "or" {
            // short-circuit: the right side runs only when it decides the answer
            let (ra, ta) = self.expr(a)?;
            let ca = self.truthy(ra, ta, line);
            let result = self.b.reg(IrTy::Bool);
            self.b.emit(Inst::Copy(result, ca));
            let (rhs, done) = (self.b.new_block(), self.b.new_block());
            if op == "and" {
                self.b.term(Term::Br(ca, rhs, done));
            } else {
                self.b.term(Term::Br(ca, done, rhs));
            }
            self.b.switch(rhs);
            let (rb, tb) = self.expr(b)?;
            let cb = self.truthy(rb, tb, line);
            self.b.emit(Inst::Copy(result, cb));
            self.b.term(Term::Jmp(done));
            self.b.switch(done);
            return Ok((result, IrTy::Bool));
        }
        let (ra, ta) = self.expr(a)?;
        let (rb, tb) = self.expr(b)?;
        let cmp = ["==", "!=", "<", "<=", ">", ">="].contains(&op);
        let num = |t: IrTy| t == IrTy::I64 || t == IrTy::F64;
        let sop: &'static str = match op {
            "+" => "+", "-" => "-", "*" => "*", "/" => "/", "%" => "%", "^" => "^",
            "==" => "==", "!=" => "!=", "<" => "<", "<=" => "<=", ">" => ">", ">=" => ">=",
            _ => "",
        };
        if ta == IrTy::I64 && tb == IrTy::I64 && !sop.is_empty() {
            if cmp {
                return Ok(self.konst(IrTy::Bool, |d| Inst::CmpI(d, sop, ra, rb)));
            }
            if ["+", "-", "*", "%"].contains(&sop) {
                return Ok(self.konst(IrTy::I64, |d| Inst::BinI(d, sop, ra, rb, line)));
            }
        } else if num(ta) && num(tb) && !sop.is_empty() {
            let fa = self.coerce(ra, ta, IrTy::F64, None, line);
            let fb = self.coerce(rb, tb, IrTy::F64, None, line);
            if cmp {
                return Ok(self.konst(IrTy::Bool, |d| Inst::CmpF(d, sop, fa, fb)));
            }
            return Ok(self.konst(IrTy::F64, |d| Inst::BinF(d, sop, fa, fb, line)));
        } else if ta == IrTy::Bool && tb == IrTy::Bool && (sop == "==" || sop == "!=") {
            return Ok(self.konst(IrTy::Bool, |d| Inst::CmpB(d, sop, ra, rb)));
        }
        let (va, vb) = (self.boxed(ra, ta, line), self.boxed(rb, tb, line));
        let (r, _) = self.konst(IrTy::Val, |d| Inst::BinV(d, op.to_string(), va, vb, line));
        if op == "==" || op == "!=" {
            // always true or false
            return Ok(self.konst(IrTy::Bool, |d| Inst::Unbox(d, r, None, line)));
        }
        if !cmp {
            self.charge(ChargeKind::Result(r), None, line);
        }
        Ok((r, IrTy::Val))
    }

    fn sum(&mut self, line: usize, var: &str, iter: &Expr, body: &Expr) -> LResult<(Reg, IrTy)> {
        let (r, t) = self.expr(iter)?;
        let v = self.boxed(r, t, line);
        let items = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Items(items, v, line));
        let total = self.b.reg(IrTy::Val);
        self.b.emit(Inst::ConstV(total, Value::Int(0)));
        let n = self.b.reg(IrTy::I64);
        self.b.emit(Inst::Len(n, items));
        let i = self.b.reg(IrTy::I64);
        self.b.emit(Inst::ConstI(i, 0));
        let (head, inner, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.b.term(Term::Jmp(head));
        self.b.switch(head);
        let c = self.b.reg(IrTy::Bool);
        self.b.emit(Inst::CmpI(c, "<", i, n));
        self.b.term(Term::Br(c, inner, done));
        self.b.switch(inner);
        let iv = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Box(iv, i));
        let x = self.b.reg(IrTy::Val);
        self.b.emit(Inst::Index(x, items, iv, line));
        self.b.scopes.push(HashMap::new());
        let key = format!("{}:{}:{}:sum:{}", self.ns.id, self.b.name, line, var);
        self.b.scopes.last_mut().unwrap().insert(var.to_string(),
            Slot { place: Place::Local(x), ty: IrTy::Val, declared: None, key });
        let res = self.expr(body);
        self.b.scopes.pop();
        let (rb, tb) = res?;
        let vb = self.boxed(rb, tb, line);
        self.b.emit(Inst::BinV(total, "+".into(), total, vb, line));
        self.charge(ChargeKind::Made(total), None, line);
        let one = self.b.reg(IrTy::I64);
        self.b.emit(Inst::ConstI(one, 1));
        self.b.emit(Inst::BinI(i, "+", i, one, line));
        self.b.term(Term::Jmp(head));
        self.b.switch(done);
        Ok((total, IrTy::Val))
    }

    fn call(&mut self, line: usize, f: &Expr, args: &[Expr], named: &[(String, Expr)]) -> LResult<(Reg, IrTy)> {
        if let Expr::Field(_, obj, name) = f {
            match self.member(obj, name) {
                Some((_, Member::Fn(fi))) => return self.call_fn(line, fi, args, named),
                Some((_, Member::Record(r))) => return self.construct(line, r, args, named),
                _ => {}
            }
        }
        if let Expr::Name(_, n) = f {
            if let Some(Slot { place: Place::Record(rid), .. }) = self.find(n) {
                return self.construct(line, rid, args, named);
            }
            let shadowed = self.find(n).is_some();
            if !shadowed {
                if let Some(&fi) = self.ns.fn_index.get(n) {
                    return self.call_fn(line, fi, args, named);
                }
                if let Some(&r) = self.ns.rec_index.get(n) {
                    return self.construct(line, r, args, named);
                }
                if n == "remove" && args.len() == 2 && named.is_empty() {
                    let (rm, tm) = self.place(&args[0])?;
                    let m = self.boxed(rm, tm, line);
                    let (rk, tk) = self.expr(&args[1])?;
                    let k = self.boxed(rk, tk, line);
                    self.b.emit(Inst::Remove(m, k, line));
                    return Ok(self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)));
                }
                if n == "push" {
                    return self.push(line, args);
                }
                if n == "add" {
                    return self.add_to_store(line, args, named);
                }
                if let Some(b) = BUILTINS.iter().find(|b| **b == n.as_str()) {
                    let mut regs = vec![];
                    let mut numeric = true;
                    let all: Vec<&Expr> = args.iter().chain(named.iter().map(|(_, e)| e)).collect();
                    for (i, a) in all.iter().enumerate() {
                        let (mut r, t) = self.expr(a)?;
                        numeric &= t == IrTy::I64 || t == IrTy::F64;
                        if t == IrTy::Val && !fresh(a) && !self.made_by_call(a) {
                            if all[i + 1..].iter().any(|later| self.runs_program_code(later)) {
                                // print(xs, grow()): grow() may change the xs already given
                                let d = self.b.reg(IrTy::Val);
                                self.b.emit(Inst::Own(d, r));
                                r = d;
                            }
                            // the interpreter hands built-ins a copy; count it without making one
                            self.charge(ChargeKind::Owned(r), None, line);
                        }
                        regs.push(self.boxed(r, t, line));
                    }
                    if !named.is_empty() {
                        // named options go to their places; the ones left out take their defaults
                        let names: Vec<&str> = named.iter().map(|(k, _)| k.as_str()).collect();
                        regs = self.bind_options(b, regs, args.len(), &names, line)?;
                    }
                    let nregs = regs.len();
                    let (r, _) = self.konst(IrTy::Val, |d| Inst::CallBuiltin(d, b, regs, line));
                    if TENSOR_MAKERS.contains(b) {
                        self.charge(ChargeKind::Made(r), None, line);
                    }
                    // results whose type is sure (a quantity's square root is a quantity)
                    let known = match (*b, nregs) {
                        ("len", 1) => Some(IrTy::I64),
                        ("floor" | "ceil" | "round", 1) if numeric => Some(IrTy::I64),
                        ("sqrt" | "sin" | "cos" | "tan" | "log" | "exp", 1) if numeric => Some(IrTy::F64),
                        ("norm", 1) => Some(IrTy::F64),
                        _ => None,
                    };
                    return Ok(match known {
                        Some(t) => self.konst(t, |d| Inst::Unbox(d, r, None, line)),
                        None => (r, IrTy::Val),
                    });
                }
                if !self.ns.top_names.contains(n) {
                    return unsupported(&format!("the built-in {}()", n), line);
                }
            }
        }
        // the parameters are known when f is the name of a nested function
        let params = match f {
            Expr::Name(_, n) if !named.is_empty() => self.find(n).and_then(|s| self.nested.get(&s.key).cloned()),
            _ => None,
        };
        if !named.is_empty() && params.is_none() {
            return unsupported("named values for this call", line);
        }
        let (rf, tf) = self.expr(f)?;
        let vf = self.boxed(rf, tf, line);
        let mut regs = vec![];
        for a in args.iter().chain(named.iter().map(|(_, a)| a)) {
            let (r, t) = self.expr(a)?;
            let r = self.owned(r, t, a, line);
            regs.push(self.boxed(r, t, line));
        }
        if let Some(params) = params {
            // worked out in the order they are written, given in the order of the parameters
            let given = regs.split_off(args.len());
            for p in params.iter().skip(args.len()) {
                let Some(j) = named.iter().position(|(k, _)| k == p) else { break };
                regs.push(given[j]);
            }
            if regs.len() != params.len() || given.len() != params.len() - args.len() {
                return unsupported("this call (its values do not match the function)", line);
            }
        }
        Ok(self.konst(IrTy::Val, |d| Inst::CallVal(d, vf, regs, line)))
    }

    /// Point(1, y: 2): positional values first, then named; missing fields take their default.
    fn construct(&mut self, line: usize, rid: usize, args: &[Expr], named: &[(String, Expr)]) -> LResult<(Reg, IrTy)> {
        let mut vals = vec![];
        for a in args {
            let (r, t) = self.expr(a)?;
            let r = self.owned(r, t, a, line);
            vals.push(self.boxed(r, t, line));
        }
        let mut nvals = vec![];
        for (k, a) in named {
            let (r, t) = self.expr(a)?;
            let r = self.owned(r, t, a, line);
            nvals.push((k.clone(), self.boxed(r, t, line)));
        }
        let rec = self.records[rid].clone();
        if args.len() > rec.fields.len() || nvals.iter().any(|(k, _)| !rec.fields.iter().any(|(f, _, _)| f == k)) {
            return unsupported("this record (its values do not match its fields)", line);
        }
        let mut regs = vec![];
        for (i, (fname, ftype, default)) in rec.fields.iter().enumerate() {
            let v = if i < vals.len() {
                if nvals.iter().any(|(k, _)| k == fname) {
                    return unsupported("a field given twice", line);
                }
                vals[i]
            } else if let Some((_, v)) = nvals.iter().find(|(k, _)| k == fname) {
                *v
            } else if let Some(d) = default {
                let (r, _) = self.konst(IrTy::Val, |dst| Inst::Call(dst, *d, vec![], line));
                r
            } else {
                return unsupported("a record with a field left out", line);
            };
            let check = TypeCheck { typ: ftype.clone(), name: format!("{}.{}", rec.name, fname), who: None };
            let v = self.coerce(v, IrTy::Val, IrTy::Val, Some(check), line);
            regs.push(v);
        }
        let n = regs.len();
        let r = self.konst(IrTy::Val, |d| Inst::MakeRec(d, rid, regs));
        self.charge(ChargeKind::Fixed(24 + 8 * n), None, line);
        Ok(r)
    }

    fn call_fn(&mut self, line: usize, fi: usize, args: &[Expr], named: &[(String, Expr)]) -> LResult<(Reg, IrTy)> {
        let mut vals = vec![];
        for a in args {
            let (r, t) = self.expr(a)?;
            vals.push((self.owned(r, t, a, line), t));
        }
        let mut nvals = vec![];
        for (k, a) in named {
            let (r, t) = self.expr(a)?;
            nvals.push((k.clone(), self.owned(r, t, a, line), t));
        }
        let sig = self.sigs[fi].as_ref().unwrap();
        let (fname, params, ret_ty) = (sig.name.clone(), sig.params.clone(), sig.ret_ty);
        // bind_named: named values fill the parameters after the positional ones
        for (p, _, _) in params.iter().skip(args.len()) {
            match nvals.iter().position(|(k, _, _)| k == p) {
                Some(j) => {
                    let (_, r, t) = nvals.remove(j);
                    vals.push((r, t));
                }
                None => break,
            }
        }
        if !nvals.is_empty() || vals.len() != params.len() {
            return unsupported("this call (its values do not match the function)", line);
        }
        let mut regs = vec![];
        for ((p, decl, pt), (r, t)) in params.iter().zip(vals) {
            let check = decl.as_ref().map(|d| TypeCheck {
                typ: d.clone(),
                name: p.clone(),
                who: Some(format!("'{}' in {}()", p, fname)),
            });
            regs.push(self.coerce(r, t, *pt, check, line));
        }
        Ok(self.konst(ret_ty, |d| Inst::Call(d, fi, regs, line)))
    }

    /// Puts a built-in's named options in their positions (Python's keyword binding),
    /// filling the gaps before the last one given with the defaults.
    fn bind_options(&mut self, name: &str, regs: Vec<Reg>, npos: usize, names: &[&str], line: usize)
                    -> LResult<Vec<Reg>> {
        let Some((_, params)) = OPTIONS.iter().find(|(n, _)| *n == name) else {
            return unsupported(&format!("named options for {}()", name), line);
        };
        let mut slots: Vec<Option<Reg>> = vec![None; params.len().max(npos)];
        for (i, r) in regs.iter().take(npos).enumerate() {
            slots[i] = Some(*r);
        }
        for (k, r) in names.iter().zip(regs.iter().skip(npos)) {
            match params.iter().position(|(p, _)| p == k) {
                Some(i) if slots[i].is_none() => slots[i] = Some(*r),
                _ => return unsupported(&format!("the option '{}' for {}()", k, name), line),
            }
        }
        let last = slots.iter().rposition(|s| s.is_some()).unwrap_or(0);
        let mut out = vec![];
        for (i, s) in slots.into_iter().take(last + 1).enumerate() {
            out.push(match s {
                Some(r) => r,
                None => {
                    let v = match params.get(i).map(|(_, d)| *d) {
                        Some(Opt::Int(n)) => Value::Int(n),
                        Some(Opt::Text(t)) => Value::text(t),
                        Some(Opt::None) => Value::None,
                        _ => return unsupported(&format!("this call to {}()", name), line),
                    };
                    self.konst(IrTy::Val, |d| Inst::ConstV(d, v)).0
                }
            });
        }
        Ok(out)
    }

    /// add(store, value, details?, vector: t): changes the store in place, like push().
    fn add_to_store(&mut self, line: usize, args: &[Expr], named: &[(String, Expr)]) -> LResult<(Reg, IrTy)> {
        if !(2..=3).contains(&args.len()) || named.iter().any(|(k, _)| k != "vector") || named.len() > 1 {
            return unsupported("this add()", line);
        }
        let (rs, ts) = self.place(&args[0])?;
        let mut regs = vec![self.boxed(rs, ts, line)];
        for a in &args[1..] {
            let (r, t) = self.expr(a)?;
            let r = self.owned(r, t, a, line);
            regs.push(self.boxed(r, t, line));
        }
        if regs.len() == 2 {
            regs.push(self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)).0);
        }
        match named.first() {
            Some((_, e)) => {
                let (r, t) = self.expr(e)?;
                regs.push(self.boxed(r, t, line));
            }
            None => regs.push(self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)).0),
        }
        Ok(self.konst(IrTy::Val, |d| Inst::CallBuiltin(d, "add", regs, line)))
    }

    /// A value about to be changed in place (the list of push(), the map of remove(),
    /// what `x[i] = v` or `x.f = v` changes): like expr(), but each item or field on
    /// the way is reached with index_mut / field_mut, which separate it from copies
    /// that share it (lists, maps and records are copied on write).
    fn place(&mut self, e: &Expr) -> LResult<(Reg, IrTy)> {
        match e {
            Expr::Index(line, x, i) => {
                let (rx, tx) = self.place(x)?;
                let at = self.at_field.take().map(|(o, f)| (o, f + "[]"));
                let (ri, ti) = self.expr(i)?;
                self.at_field = at;
                let (vx, vi) = (self.boxed(rx, tx, *line), self.boxed(ri, ti, *line));
                Ok(self.konst(IrTy::Val, |d| Inst::CallBuiltin(d, "index_mut", vec![vx, vi], *line)))
            }
            Expr::Field(line, obj, name) if self.member(obj, name).is_none() => {
                let (o, ot) = self.place(obj)?;
                let o = self.boxed(o, ot, *line);
                self.at_field = Some((o, name.clone()));
                let (k, _) = self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::text(name)));
                Ok(self.konst(IrTy::Val, |d| Inst::CallBuiltin(d, "field_mut", vec![o, k], *line)))
            }
            _ => {
                self.at_field = None;
                self.expr(e)
            }
        }
    }

    fn push(&mut self, line: usize, args: &[Expr]) -> LResult<(Reg, IrTy)> {
        if args.len() != 2 {
            return unsupported("this push()", line);
        }
        let (rl, tl) = self.place(&args[0])?;
        let at = self.at_field.take();
        let l = self.boxed(rl, tl, line);
        let (rv, tv) = self.expr(&args[1])?;
        let rv = self.owned(rv, tv, &args[1], line);
        let v = self.boxed(rv, tv, line);
        let item = self.container_type(&args[0], at);
        self.b.emit(Inst::Push(l, v, item, line));
        self.charge(ChargeKind::Fixed(8), None, line);
        Ok(self.konst(IrTy::Val, |d| Inst::ConstV(d, Value::None)))
    }
}

/// parse_unit_atoms: dimensions, label and scale of km/h, m/s², ...
fn unit_scale(atoms: &[UnitAtom]) -> (crate::types::Dims, String, f64) {
    let (dims, label) = crate::types::unit_expr(atoms);
    let mut scale = 1.0f64;
    for a in atoms {
        let i = crate::units::UNIT_NAMES.iter().position(|u| *u == a.name).unwrap_or(0);
        let s = crate::units::UNIT_SCALES[i].powf(a.power as f64);
        if a.divide { scale /= s } else { scale *= s }
    }
    (dims, label, scale)
}


impl Builder {
    fn new(name: &str, ret: Option<String>, ret_ty: IrTy, is_main: bool) -> Self {
        Builder {
            name: name.to_string(),
            regs: vec![],
            blocks: vec![Block { insts: vec![], term: Term::Ret(None) }],
            cur: 0,
            scopes: vec![HashMap::new()],
            loops: vec![],
            ret,
            ret_ty,
            is_main,
            in_task: false,
            celled: HashSet::new(),
        }
    }
    fn reg(&mut self, t: IrTy) -> Reg {
        self.regs.push(t);
        self.regs.len() - 1
    }
    fn emit(&mut self, i: Inst) {
        self.blocks[self.cur].insts.push(i);
    }
    fn new_block(&mut self) -> BlockId {
        self.blocks.push(Block { insts: vec![], term: Term::Ret(None) });
        self.blocks.len() - 1
    }
    fn switch(&mut self, b: BlockId) {
        self.cur = b;
    }
    fn term(&mut self, t: Term) {
        self.blocks[self.cur].term = t;
    }
    /// After a return, break or continue: code that follows cannot run.
    fn start_dead(&mut self) {
        let b = self.new_block();
        self.cur = b;
    }
    fn finish(self, params: Vec<Reg>) -> Func {
        Func { name: self.name, file: None, params, param_decls: vec![], captures: 0, task: self.in_task,
               ret: self.ret_ty, regs: self.regs, blocks: self.blocks }
    }
}
