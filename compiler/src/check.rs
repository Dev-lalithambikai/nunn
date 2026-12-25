//! The type checker: finds mistakes before the program runs.
//!
//! It follows the interpreter's rules (interpreter/nunn.py) and reports the same
//! messages, but without running anything: unit mismatches (5 kg + 3 m), values of
//! the wrong type for a declared type, names that were never declared, changing a
//! `let`, calling a function with the wrong values, unknown record fields and module
//! names, conditions that are not true/false, and more.
//!
//! The rule that keeps it trustworthy: an error is only reported when it is certain
//! to happen whenever that line runs. Whenever the type of a value depends on the run
//! (a `var` that changes type, a value from a file), the checker treats it as Unknown
//! and stays silent. tests/compare_checker.py holds it to this: on every test program
//! it must either accept or print exactly the interpreter's error.

use crate::ast::*;
use crate::habits::habit;
use crate::error::NunnError;
use crate::similar::closest;
use crate::types::*;
use crate::units::BUILTIN_NAMES;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[derive(Debug, Clone)]
struct Var {
    ty: Ty,
    mutable: bool,
    declared: Option<String>,
    /// A parameter or a loop's variable: no `var` could make it change.
    given: bool,
}

#[derive(Debug, Clone, Default)]
struct Scope {
    vars: Vec<(String, Var)>,
    /// Names this block declares anywhere, so a function body may use them before
    /// they exist: it only runs when it is called.
    future: HashMap<String, usize>,
    /// The first scope of a function body; scopes outside it are its closure.
    boundary: bool,
    /// Which scope this is, the same in copies of it (FnInfo.scope).
    id: usize,
}

impl Scope {
    fn get(&self, name: &str) -> Option<&Var> {
        self.vars.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v)
    }
    fn set(&mut self, name: &str, v: Var) {
        if let Some(slot) = self.vars.iter_mut().find(|(n, _)| n == name) {
            slot.1 = v;
        } else {
            self.vars.push((name.to_string(), v));
        }
    }
}

struct FnCtx {
    name: String,
    ret: Option<String>,
    /// Types of the values its return statements give back.
    returns: Vec<Ty>,
}

pub struct Checker {
    scopes: Vec<Scope>,
    /// The variables of the ∑ seen so far, each with its line, for the hint when one is used after it.
    sums: std::collections::HashSet<(String, usize)>,
    fns: Vec<FnCtx>,
    /// > 0 while trying a loop body to find the types its variables settle on.
    silent: usize,
    errors: Vec<NunnError>,
    n_scopes: usize,
    /// each module's file name and text, in the order of their numbers (1, 2, ...)
    files: Vec<(String, String)>,
    /// Untyped `var`s changed inside some function: their type depends on calls.
    fn_assigned: HashSet<String>,
    root: PathBuf,
    /// Functions being checked for a call right now, and results already worked out.
    instances: Vec<Rc<FnInfo>>,
    /// Keyed by the function's address; the entry keeps the function alive so that
    /// address is never reused by another function while the cache lives.
    instance_cache: HashMap<(usize, String), (Ty, bool, Rc<FnInfo>)>,
    modules: HashMap<PathBuf, Rc<ModInfo>>,
    loading: Vec<PathBuf>,
}

/// Checks a whole program. `root` is the program's folder, where imports start.
pub fn check_program(prog: &[Stmt], root: &Path) -> Result<(), NunnError> {
    let mut c = Checker {
        sums: Default::default(),
        scopes: vec![],
        fns: vec![],
        silent: 0,
        errors: vec![],
        files: vec![],
        n_scopes: 0,
        fn_assigned: HashSet::new(),
        root: root.to_path_buf(),
        instances: vec![],
        instance_cache: HashMap::new(),
        modules: HashMap::new(),
        loading: vec![],
    };
    c.fn_assigned = assigned_in_functions(prog);
    c.push_scope(prog, false);
    c.block(prog);
    match c.errors.into_iter().next() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

// ------------------------------------------------------------------ pre-passes

/// The names a block declares, each with its line.
fn declared_names(body: &[Stmt]) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    for st in body {
        match st {
            Stmt::Decl { name, line, .. } | Stmt::Fn { name, line, .. } | Stmt::Task { name, line, .. } | Stmt::Record { name, line, .. } => {
                out.insert(name.clone(), *line);
            }
            Stmt::Import { alias, line, .. } => {
                out.insert(alias.clone(), *line);
            }
            _ => {}
        }
    }
    out
}

fn root_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Name(_, n) => Some(n),
        Expr::Index(_, x, _) | Expr::Field(_, x, _) => root_name(x),
        _ => None,
    }
}

/// Names changed (assigned, pushed onto, ...) inside any function body.
fn assigned_in_functions(prog: &[Stmt]) -> HashSet<String> {
    fn walk_expr(e: &Expr, inside: bool, out: &mut HashSet<String>) {
        match e {
            Expr::Call(_, f, args, named) => {
                if inside {
                    if let Expr::Name(_, n) = &**f {
                        if matches!(n.as_str(), "push" | "remove" | "add") {
                            if let Some(r) = args.first().and_then(root_name) {
                                out.insert(r.to_string());
                            }
                        }
                    }
                }
                walk_expr(f, inside, out);
                args.iter().for_each(|a| walk_expr(a, inside, out));
                named.iter().for_each(|(_, a)| walk_expr(a, inside, out));
            }
            Expr::Quantity(_, x, _) | Expr::Convert(_, x, _) | Expr::Unary(_, _, x) | Expr::Field(_, x, _) => {
                walk_expr(x, inside, out)
            }
            Expr::List(_, xs) => xs.iter().for_each(|x| walk_expr(x, inside, out)),
            Expr::Map(_, kv) => kv.iter().for_each(|(k, v)| {
                walk_expr(k, inside, out);
                walk_expr(v, inside, out)
            }),
            Expr::Range(_, a, b) | Expr::Binary(_, _, a, b) | Expr::Index(_, a, b) | Expr::Sum(_, _, a, b) => {
                walk_expr(a, inside, out);
                walk_expr(b, inside, out)
            }
            _ => {}
        }
    }
    fn walk(body: &[Stmt], inside: bool, out: &mut HashSet<String>) {
        for st in body {
            match st {
                Stmt::Decl { value, .. } => walk_expr(value, inside, out),
                Stmt::Assign { target, value, .. } => {
                    if inside {
                        if let Some(r) = root_name(target) {
                            out.insert(r.to_string());
                        }
                    }
                    walk_expr(target, inside, out);
                    walk_expr(value, inside, out);
                }
                Stmt::Fn { body, .. } | Stmt::Task { body, .. } => walk(body, true, out),
                Stmt::Record { fields, .. } => {
                    fields.iter().filter_map(|f| f.default.as_ref()).for_each(|d| walk_expr(d, true, out))
                }
                Stmt::Return { value: Some(v), .. } => walk_expr(v, inside, out),
                Stmt::If { cond, then, other, .. } => {
                    walk_expr(cond, inside, out);
                    walk(then, inside, out);
                    if let Some(o) = other {
                        walk(o, inside, out)
                    }
                }
                Stmt::While { cond, body, .. } => {
                    walk_expr(cond, inside, out);
                    walk(body, inside, out)
                }
                Stmt::For { iter, body, .. } => {
                    walk_expr(iter, inside, out);
                    walk(body, inside, out)
                }
                Stmt::Expr { expr, .. } => walk_expr(expr, inside, out),
                _ => {}
            }
        }
    }
    let mut out = HashSet::new();
    walk(prog, false, &mut out);
    out
}

/// True when every way through a block ends at a return.
fn always_returns(body: &[Stmt]) -> bool {
    match body.last() {
        Some(Stmt::Return { .. }) => true,
        Some(Stmt::If { then, other: Some(o), .. }) => always_returns(then) && always_returns(o),
        _ => false,
    }
}

/// What the interpreter's `place_text` shows for a place: xs, p.items, grid[…].
fn place_text(e: &Expr) -> String {
    match e {
        Expr::Name(_, n) => n.clone(),
        Expr::Field(_, x, f) => format!("{}.{}", place_text(x), f),
        Expr::Index(_, x, _) => format!("{}[…]", place_text(x)),
        _ => "it".into(),
    }
}

fn contents_unknown(t: &Ty) -> Ty {
    match t {
        Ty::List(_) => Ty::List(Box::new(Ty::Unknown)),
        Ty::Map(..) => Ty::Map(Box::new(Ty::Unknown), Box::new(Ty::Unknown)),
        other => other.clone(),
    }
}

const TENSOR_TYPES: &[&str] = &["Tensor", "Matrix", "Vector"];

impl Checker {
    // -------------------------------------------------------------- errors
    fn err(&mut self, e: NunnError) -> Ty {
        if self.silent == 0 {
            self.errors.push(e.in_file(|m| self.files.get(m - 1).cloned()));
        }
        Ty::Unknown
    }

    // -------------------------------------------------------------- scopes
    fn push_scope(&mut self, body: &[Stmt], boundary: bool) {
        self.n_scopes += 1;
        self.scopes.push(Scope { vars: vec![], future: declared_names(body), boundary, id: self.n_scopes });
    }

    fn declare(&mut self, name: &str, ty: Ty, mutable: bool, declared: Option<String>) {
        self.scopes.last_mut().unwrap().set(name, Var { ty, mutable, declared, given: false });
    }

    /// Is it declared further down, in this block or one around it in the same function?
    fn comes_later(&self, name: &str, line: usize) -> bool {
        let first = self.scopes.iter().rposition(|s| s.boundary).unwrap_or(0);
        self.scopes[first..].iter().any(|s| s.future.get(name).is_some_and(|l| *l > line))
    }

    /// A parameter or a loop's variable.
    fn declare_given(&mut self, name: &str, ty: Ty, declared: Option<String>) {
        self.scopes.last_mut().unwrap().set(name, Var { ty, mutable: false, declared, given: true });
    }

    fn let_error(&mut self, name: &str, line: usize) {
        let var = self.scopes.iter().rev().find_map(|s| s.get(name));
        let given = var.is_some_and(|v| v.given);
        let what = match var.map(|v| &v.ty) {
            _ if given => "",
            Some(Ty::Module(..)) => "module",
            Some(Ty::Fn(f)) if f.name == name => "function",
            Some(Ty::RecType(r)) if r.name == name => "record",
            None if matches!(builtin_ty(name), Ty::Builtin(..)) => "function",
            _ => "",
        };
        self.err(if what == "module" {
            NunnError::new(format!("'{}' is another file: only its own functions change its variables", name), line)
                .hint("write a function there that changes them, and call it")
        } else if !what.is_empty() {
            NunnError::new(format!("'{}' is a {}, so it cannot change", name, what), line).hint("give the variable another name")
        } else if given {
            NunnError::new(format!("'{}' is given by the function or loop around it, so it cannot change", name), line)
                .hint(format!("change a copy: var copy = {}", name))
        } else {
            NunnError::new(format!("'{}' was declared with let, so it cannot change", name), line)
                .hint(format!("declare it with var {} = ... if it should change", name))
        });
    }

    /// Finds a name: Some((type, mutable, declared type)), None when it does not exist.
    fn lookup(&self, name: &str) -> Option<(Ty, bool, Option<String>)> {
        let mut crossed = false; // looking from inside a function into its closure
        for s in self.scopes.iter().rev() {
            if let Some(v) = s.get(name) {
                let ty = if v.mutable && (crossed || self.fn_assigned.contains(name)) {
                    // its value depends on when the function is called
                    v.declared.as_deref().map(|t| self.place_ty(t)).unwrap_or(Ty::Unknown)
                } else {
                    v.ty.clone()
                };
                return Some((ty, v.mutable, v.declared.clone()));
            }
            if crossed && s.future.contains_key(name) {
                return Some((Ty::Unknown, true, None));
            }
            if s.boundary {
                crossed = true;
            }
        }
        if BUILTIN_NAMES.contains(&name) {
            return Some((builtin_ty(name), false, None));
        }
        None
    }

    fn all_names(&self) -> Vec<String> {
        let mut names: Vec<String> = BUILTIN_NAMES.iter().map(|s| s.to_string()).collect();
        let inside_fn = self.scopes.iter().any(|s| s.boundary);
        for s in &self.scopes {
            names.extend(s.vars.iter().map(|(n, _)| n.clone()));
            if inside_fn {
                names.extend(s.future.keys().cloned());
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// The type a variable, parameter or result declared `t` holds: like decl_ty,
    /// but a place declared f64/f32 always holds a decimal (whole numbers become one).
    fn place_ty(&self, t: &str) -> Ty {
        match split_type(t).0 {
            "f64" | "f32" => Ty::F64,
            _ => self.decl_ty(t),
        }
    }

    /// A value of type `v` stored in a place declared `t`.
    fn stored(&self, t: &str, v: Ty) -> Ty {
        match (split_type(t).0, &v) {
            ("f64" | "f32", Ty::Int | Ty::Num | Ty::F64) => Ty::F64,
            _ => v,
        }
    }

    /// The type a declared type string promises.
    fn decl_ty(&self, t: &str) -> Ty {
        let (base, args) = split_type(t);
        match base {
            "int" => Ty::Int,
            "f64" | "f32" => Ty::Num,
            "text" => Ty::Text,
            "bool" => Ty::Bool,
            "list" => Ty::List(Box::new(args.first().map(|a| self.decl_ty(a)).unwrap_or(Ty::Unknown))),
            "map" => match args.as_slice() {
                [k, v] => Ty::Map(Box::new(self.decl_ty(k)), Box::new(self.decl_ty(v))),
                _ => Ty::Map(Box::new(Ty::Unknown), Box::new(Ty::Unknown)),
            },
            b if TENSOR_TYPES.contains(&b) => Ty::Tensor(declared_shape(b, &args)),
            b => {
                if let Some(d) = kind_dims(b) {
                    return qty(d);
                }
                match self.lookup(b) {
                    Some((Ty::RecType(r), ..)) if r.name == b => Ty::Rec(r),
                    _ => Ty::Unknown,
                }
            }
        }
    }

    // -------------------------------------------------------------- type checks
    /// The interpreter's check_type, before the program runs. `expr` is the value's
    /// expression, used to check the items of a literal list or map.
    fn type_error(&mut self, val: &Ty, expr: Option<&Expr>, typ: &str, name: &str, line: usize,
                  who: Option<String>) -> Option<NunnError> {
        let decl = who.is_none();
        let who = who.unwrap_or_else(|| format!("'{}'", name));
        if !val.known() {
            return None;
        }
        let (base, args) = split_type(typ);
        let base = base.to_string();
        if TENSOR_TYPES.contains(&base.as_str()) || val.is_tensor() {
            if !val.is_tensor() {
                let got = val.name()?;
                return Some(NunnError::new(format!("{} should be a {} but this is a {}", who, base, got), line)
                    .hint("make one with tensor([...]), zeros(...) or ones(...)"));
            }
            if !TENSOR_TYPES.contains(&base.as_str()) {
                return Some(NunnError::new(format!("{} should be {} but this is a tensor", who, type_text(typ)), line));
            }
            if let Ty::Tensor(Some(shape)) = val {
                if let Some(e) = shape_error(&base, &args, shape) {
                    return Some(e.at(line).prefix(&who));
                }
            }
            return None;
        }
        if let Some(want) = kind_dims(&base) {
            let what = match val {
                Ty::Qty(d) if *d == want => return None,
                Ty::Qty(d) => describe(d),
                v if v.is_num() => {
                    if want == ZERO {
                        return None;
                    }
                    describe(&ZERO)
                }
                v => format!("a {}", v.name()?),
            };
            return Some(NunnError::new(format!("{} should be a {} but this is {}", who, base.to_lowercase(), what), line)
                .hint(if decl { "check the units on the right-hand side" } else { "check the units of the value" }));
        }
        if base.chars().next().is_some_and(|c| c.is_uppercase()) {
            let got = match val {
                Ty::Rec(r) => r.name.clone(),
                v => v.name()?,
            };
            if got != base {
                return Some(NunnError::new(format!("{} should be a {} but this is a {}", who, base, got), line));
            }
            return None;
        }
        if let Ty::Qty(d) = val {
            if ["int", "f64", "f32"].contains(&base.as_str()) {
                let kind = capitalize(&describe(d));
                return Some(NunnError::new(
                    format!("{} should be a plain {} but this is a {}", who, base, describe(d)), line)
                    .hint(if decl {
                        format!("declare it as let {}: {} = ...", name, kind)
                    } else {
                        format!("pass a plain number, or change the type to {}", kind)
                    }));
            }
        }
        let ok = match base.as_str() {
            "int" => match val {
                Ty::Int => true,
                Ty::Num => return None,
                _ => false,
            },
            "f64" | "f32" => val.is_num(),
            "text" => *val == Ty::Text,
            "bool" => *val == Ty::Bool,
            "list" => matches!(val, Ty::List(_)),
            "map" => matches!(val, Ty::Map(..)),
            _ => true,
        };
        if !ok {
            let got = val.name()?;
            return Some(NunnError::new(format!("{} should be {} but got {}", who, type_text(typ), got), line));
        }
        // list<T> and map<K, V>: every item, when the items are written out
        if base == "list" && !args.is_empty() {
            if let Some(Expr::List(_, items)) = expr {
                for (i, item) in items.iter().enumerate() {
                    let t = self.quiet_ty(item);
                    let e = self.type_error(&t, Some(item), &args[0], &format!("{}[{}]", name, i), line,
                                            Some(format!("item {} of {}", i, who)));
                    if e.is_some() || !t.known() {
                        return e;
                    }
                }
            }
        }
        if base == "map" && args.len() == 2 {
            if let Some(Expr::Map(_, pairs)) = expr {
                for (k, v) in pairs {
                    let Some(shown) = literal_text(k) else { return None };
                    let kt = self.quiet_ty(k);
                    if let Some(e) = self.type_error(&kt, Some(k), &args[0], name, line,
                                                     Some(format!("the key {} in {}", shown, who))) {
                        return Some(e);
                    }
                    let vt = self.quiet_ty(v);
                    let e = self.type_error(&vt, Some(v), &args[1], name, line,
                                            Some(format!("the value for {} in {}", shown, who)));
                    if e.is_some() || !vt.known() {
                        return e;
                    }
                }
            }
        }
        None
    }

    fn check_type(&mut self, val: &Ty, expr: Option<&Expr>, typ: &str, name: &str, line: usize, who: Option<String>) {
        if let Some(e) = self.type_error(val, expr, typ, name, line, who) {
            self.err(e);
        }
    }

    /// The type of an expression already checked once, without reporting again.
    fn quiet_ty(&mut self, e: &Expr) -> Ty {
        self.silent += 1;
        let t = self.expr(e);
        self.silent -= 1;
        t
    }

    fn truthy(&mut self, t: &Ty, line: usize) {
        if t.known() && *t != Ty::Bool {
            if let Some(n) = t.name() {
                self.err(NunnError::new(format!("a condition must be true or false, not {}", n), line)
                    .hint("compare it, e.g. x > 0 or x == 0"));
            }
        }
    }

    /// The declared type of a place that can change (xs, xs[0], p.items).
    fn declared_type(&mut self, e: &Expr) -> Option<String> {
        match e {
            Expr::Name(_, n) => self.lookup(n).and_then(|(_, _, d)| d),
            Expr::Index(_, x, _) => {
                let d = self.declared_type(x)?;
                let (base, args) = split_type(&d);
                match (base, args.len()) {
                    ("list", 1) => Some(args[0].clone()),
                    ("map", 2) => Some(args[1].clone()),
                    _ => None,
                }
            }
            Expr::Field(_, x, f) => match self.quiet_ty(x) {
                Ty::Rec(r) => r.fields.iter().find(|(n, ..)| n == f).map(|(_, t, _)| t.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// check_mutable: the place must start at a variable declared with var.
    fn check_mutable(&mut self, target: &Expr, line: usize, what: &str) -> bool {
        let Some(root) = root_name(target) else {
            self.err(NunnError::new(format!("{} needs a variable to change", what), line));
            return false;
        };
        if let Some((_, false, _)) = self.lookup(root) {
            let root = root.to_string();
            self.let_error(&root, line);
            return false;
        }
        true
    }

    /// After xs[i] = v, push(xs, v), ...: an untyped root variable may now hold other items.
    fn widen_root(&mut self, target: &Expr) {
        let Some(root) = root_name(target) else { return };
        for s in self.scopes.iter_mut().rev() {
            if let Some(slot) = s.vars.iter_mut().find(|(n, _)| n == root) {
                if slot.1.declared.is_none() {
                    slot.1.ty = contents_unknown(&slot.1.ty);
                }
                return;
            }
        }
    }

    // -------------------------------------------------------------- statements
    fn block(&mut self, body: &[Stmt]) {
        for st in body {
            self.stmt(st);
        }
    }

    fn scoped_block(&mut self, body: &[Stmt]) {
        self.push_scope(body, false);
        self.block(body);
        self.scopes.pop();
    }

    fn snapshot(&self) -> Vec<Scope> {
        self.scopes.clone()
    }

    /// Joins the variable types of two runs that started from the same scopes.
    fn join_scopes(a: &[Scope], b: &[Scope]) -> Vec<Scope> {
        let mut out = a.to_vec();
        for (sa, sb) in out.iter_mut().zip(b.iter()) {
            let mut vars = Vec::new();
            for (n, v) in &sb.vars {
                match sa.get(n) {
                    Some(va) => {
                        let mut v = v.clone();
                        v.ty = join(&va.ty, &v.ty);
                        vars.push((n.clone(), v));
                    }
                    // declared on only one path (e.g. a fn inside an if): not visible after
                    None => {}
                }
            }
            for (n, v) in &sa.vars {
                if sb.get(n).is_none() {
                    vars.push((n.clone(), v.clone()));
                }
            }
            sa.vars = vars;
        }
        out
    }

    fn same_types(a: &[Scope], b: &[Scope]) -> bool {
        a.iter().zip(b).all(|(x, y)| {
            x.vars.len() == y.vars.len() && x.vars.iter().all(|(n, v)| y.get(n).is_some_and(|w| w.ty == v.ty))
        })
    }

    /// A loop: try the body until the variable types settle, then check it for real.
    fn check_loop(&mut self, run: &mut dyn FnMut(&mut Checker)) {
        let mut start = self.snapshot();
        let mut settled = false;
        for _ in 0..6 {
            self.silent += 1;
            run(self);
            self.silent -= 1;
            let joined = Self::join_scopes(&start, &self.scopes);
            self.scopes = joined.clone();
            if Self::same_types(&joined, &start) {
                settled = true;
                break;
            }
            start = joined;
        }
        if !settled {
            for s in self.scopes.iter_mut() {
                for (_, v) in s.vars.iter_mut() {
                    if v.mutable && v.declared.is_none() {
                        v.ty = Ty::Unknown;
                    }
                }
            }
            start = self.snapshot();
        }
        run(self);
        let after = self.snapshot();
        self.scopes = Self::join_scopes(&start, &after);
    }

    fn stmt(&mut self, st: &Stmt) {
        match st {
            Stmt::Expr { expr, .. } => {
                self.expr(expr);
            }
            Stmt::Decl { line, name, ty, value, mutable } => {
                if self.scopes.last().unwrap().get(name).is_some() {
                    self.err(NunnError::new(format!("'{}' is already declared here", name), *line)
                        .hint(format!("use {} = ... to change it (declare it with var)", name)));
                    return;
                }
                let vt = self.expr(value);
                let mut t = vt.clone();
                if let Some(decl) = ty {
                    self.check_type(&vt, Some(value), decl, name, *line, None);
                    if *mutable || !vt.known() {
                        t = self.place_ty(decl);
                    } else {
                        t = self.stored(decl, t);
                    }
                }
                self.declare(name, t, *mutable, ty.clone());
            }
            Stmt::Assign { line, target, value } => self.assign(*line, target, value),
            Stmt::Fn { line, name, params, ret, body } => self.function(*line, name, params, ret, &[], body),
            Stmt::Task { line, name, params, ret, contracts, body } => {
                self.function(*line, name, params, ret, contracts, body)
            }
            Stmt::Record { line, name, fields } => {
                if self.scopes.last().unwrap().get(name).is_some() {
                    self.err(NunnError::new(format!("'{}' is already declared here", name), *line));
                    return;
                }
                // defaults are worked out when a record is built, like a function body
                self.scopes.push(Scope { boundary: true, ..Default::default() });
                let fields = fields
                    .iter()
                    .map(|f| {
                        let d = f.default.as_ref().map(|d| self.expr(d));
                        (f.name.clone(), f.ty.clone(), d)
                    })
                    .collect();
                self.scopes.pop();
                let info = Rc::new(RecInfo { name: name.clone(), fields });
                self.declare(name, Ty::RecType(info), false, None);
            }
            Stmt::Import { line, path, alias } => {
                if self.scopes.last().unwrap().get(alias).is_some() {
                    self.err(NunnError::new(format!("'{}' is already declared here", alias), *line)
                        .hint(format!("import it under another name: import {} as other", path)));
                    return;
                }
                let t = self.load_module(path, *line);
                self.declare(alias, t, false, None);
            }
            Stmt::Return { line, value } => {
                let t = value.as_ref().map(|v| self.expr(v));
                if let Some(ctx) = self.fns.last_mut() {
                    ctx.returns.push(t.clone().unwrap_or(Ty::None));
                }
                let ctx = self.fns.last().map(|c| (c.name.clone(), c.ret.clone()));
                if let (Some(t), Some((fname, Some(ret)))) = (t, ctx) {
                    if t != Ty::None {
                        self.check_type(&t, value.as_ref(), &ret, &fname, *line,
                                        Some(format!("the result of {}()", fname)));
                    }
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::If { line, cond, then, other } => {
                let ct = self.expr(cond);
                self.truthy(&ct, *line);
                let start = self.snapshot();
                self.scoped_block(then);
                let after_then = std::mem::replace(&mut self.scopes, start.clone());
                if let Some(o) = other {
                    self.scoped_block(o);
                }
                let after_else = self.snapshot();
                self.scopes = Self::join_scopes(&after_then, &after_else);
            }
            Stmt::While { line, cond, body } => {
                let line = *line;
                self.check_loop(&mut |c: &mut Checker| {
                    let ct = c.expr(cond);
                    c.truthy(&ct, line);
                    c.scoped_block(body);
                });
            }
            Stmt::For { line, var, iter, body } => {
                let it = self.expr(iter);
                let item = match &it {
                    Ty::List(t) => (**t).clone(),
                    Ty::Text => Ty::Text,
                    Ty::Map(k, _) => (**k).clone(),
                    Ty::Unknown | Ty::Tensor(_) => Ty::Unknown,
                    other => {
                        if let Some(n) = other.name() {
                            self.err(NunnError::new(format!("cannot loop over a {}", n), *line)
                                .hint("loop over a list, text or range like 1..10"));
                        }
                        Ty::Unknown
                    }
                };
                self.check_loop(&mut |c: &mut Checker| {
                    c.push_scope(body, false);
                    c.declare_given(var, item.clone(), None);
                    c.block(body);
                    c.scopes.pop();
                });
            }
        }
    }

    fn function(&mut self, line: usize, name: &str, params: &[Param], ret: &Option<String>,
                contracts: &[Contract], body: &[Stmt]) {
        if self.scopes.last().unwrap().get(name).is_some() {
            self.err(NunnError::new(format!("'{}' is already declared here", name), line).hint("give one of the two another name"));
            return;
        }
        let info = Rc::new(FnInfo {
            name: name.to_string(),
            params: params.iter().map(|p| (p.name.clone(), p.ty.clone())).collect(),
            ret: ret.clone(),
            body: body.to_vec(),
            scope: self.scopes.last().map_or(0, |s| s.id),
        });
        self.declare(name, Ty::Fn(info), false, None);
        // contracts are worked out in the closure each time the task is called
        self.scopes.push(Scope { boundary: true, ..Default::default() });
        for c in contracts {
            match c {
                Contract::Memory(l, e) => {
                    let t = self.expr(e);
                    if t.known() && t != Ty::Qty(DATA) {
                        self.err(NunnError::new("a memory limit must be a data size", *l).hint("e.g. memory <= 512 KB"));
                    }
                }
                Contract::Latency(l, e) => {
                    let t = self.expr(e);
                    if t.known() && t != Ty::Qty(TIME) {
                        self.err(NunnError::new("a latency limit must be a time", *l).hint("e.g. latency < 200 ms"));
                    }
                }
                Contract::Power(..) => {}
            }
        }
        self.scopes.pop();
        self.push_scope(body, true);
        for p in params {
            let t = p.ty.as_deref().map(|t| self.place_ty(t)).unwrap_or(Ty::Unknown);
            self.declare_given(&p.name, t, p.ty.clone());
        }
        self.fns.push(FnCtx { name: name.to_string(), ret: ret.clone(), returns: vec![] });
        self.block(body);
        self.fns.pop();
        self.scopes.pop();
    }

    fn assign(&mut self, line: usize, target: &Expr, value: &Expr) {
        let vt = self.expr(value);
        match target {
            Expr::Name(_, name) => {
                let Some((_, mutable, declared)) = self.lookup(name) else {
                    self.err(NunnError::new(format!("'{}' has not been declared", name), line)
                        .hint(format!("declare it first: var {} = ...", name)));
                    return;
                };
                if !mutable {
                    self.let_error(name, line);
                    return;
                }
                if let Some(d) = &declared {
                    self.check_type(&vt, Some(value), d, name, line, None);
                }
                // the variable now holds the new value
                let new_ty = match &declared {
                    Some(d) => self.place_ty(d),
                    None => vt,
                };
                for s in self.scopes.iter_mut().rev() {
                    if let Some(slot) = s.vars.iter_mut().find(|(n, _)| n == name) {
                        slot.1.ty = new_ty;
                        break;
                    }
                }
            }
            Expr::Field(_, obj, field) => {
                if !self.check_mutable(target, line, "changing a field") {
                    return;
                }
                let ot = self.expr(obj);
                if let Ty::Module(m) = &ot {
                    self.err(NunnError::new(format!("cannot change '{}' inside module {}", field, m.name), line));
                    return;
                }
                self.field_of(&ot, field, line);
                if let Ty::Rec(r) = &ot {
                    if let Some((fname, ftype, _)) = r.fields.iter().find(|(n, ..)| n == field) {
                        let who = format!("{}.{}", r.name, fname);
                        self.check_type(&vt, Some(value), &ftype.clone(), &who, line, None);
                    }
                }
            }
            Expr::Index(_, obj, idx) => {
                if !self.check_mutable(target, line, "changing an item") {
                    return;
                }
                let lt = self.expr(obj);
                let it = self.expr(idx);
                if let Ty::Tensor(shape) = &lt {
                    self.tensor_position(shape, &it, Some(idx), line);
                    return;
                }
                if !lt.known() {
                    self.widen_root(target);
                    return;
                }
                let declared = self.declared_type(obj).unwrap_or_default();
                let (base, args) = split_type(&declared);
                let place = format!("'{}'", place_text(obj));
                if let Ty::Map(..) = lt {
                    if self.check_key(&it, line) {
                        if base == "map" && args.len() == 2 {
                            if let Some(shown) = literal_text(idx) {
                                let (k, v) = (args[0].clone(), args[1].clone());
                                if let Some(e) = self.type_error(&it, Some(idx), &k, "", line,
                                                                 Some(format!("the key {} in {}", shown, place))) {
                                    self.err(e);
                                    return;
                                }
                                self.check_type(&vt, Some(value), &v, "", line,
                                                Some(format!("the value for {} in {}", shown, place)));
                            }
                        }
                    }
                    self.widen_root(target);
                    return;
                }
                if !self.check_index(&lt, &it, line) {
                    return;
                }
                if base == "list" && args.len() == 1 && lt != Ty::Text {
                    if let Some(shown) = literal_text(idx) {
                        let a = args[0].clone();
                        self.check_type(&vt, Some(value), &a, "", line, Some(format!("item {} of {}", shown, place)));
                    }
                }
                self.widen_root(target);
            }
            _ => {}
        }
    }

    // -------------------------------------------------------------- modules
    fn load_module(&mut self, path: &str, line: usize) -> Ty {
        let rel: PathBuf = path.split('.').collect::<PathBuf>().with_extension("nn");
        let here = self.loading.last().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| self.root.clone());
        let full = crate::lower::find_module(&self.root, &here, &rel);
        let key = std::fs::canonicalize(&full).unwrap_or(full.clone());
        if self.loading.contains(&key) {
            let chain: Vec<String> = self
                .loading
                .iter()
                .chain(std::iter::once(&key))
                .map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned())
                .collect();
            return self.err(NunnError::new(format!("circular import: {}", chain.join(" -> ")), line)
                .hint("move the shared parts into a third module"));
        }
        if let Some(m) = self.modules.get(&key) {
            return Ty::Module(m.clone());
        }
        let src = match crate::package::read_module(&full, &self.root, line, true) {
            Ok(Some(src)) => src,
            Ok(None) => {
                let shown = rel.to_string_lossy().into_owned();
                return self.err(NunnError::new(format!("cannot find module '{}'", path), line)
                    .hint(habit(&format!("import:{}", path)).map(String::from).unwrap_or_else(||
                        format!("looked for {} next to the program and in the folder above it", shown))));
            }
            Err(e) => return self.err(e),
        };
        let file = key.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.files.push((file.clone(), src.clone()));
        let prog = match crate::parser::parse_module(&src, self.files.len()) {
            Ok(p) => p,
            Err(e) => {
                self.silent_saved(|c| c.err(e));
                return Ty::Unknown;
            }
        };
        // a module runs in its own top-level scope, once, with errors always reported
        let saved_scopes = std::mem::take(&mut self.scopes);
        let saved_fns = std::mem::take(&mut self.fns);
        let saved_silent = std::mem::replace(&mut self.silent, 0);
        let saved_assigned = std::mem::replace(&mut self.fn_assigned, assigned_in_functions(&prog));
        self.loading.push(key.clone());
        self.push_scope(&prog, false);
        self.block(&prog);
        self.loading.pop();
        let scope = self.scopes.pop().unwrap();
        let vars = scope
            .vars
            .iter()
            .map(|(n, v)| {
                let t = if v.mutable {
                    v.declared.as_deref().map(|d| self.decl_ty_in(&scope, d)).unwrap_or(Ty::Unknown)
                } else {
                    v.ty.clone()
                };
                (n.clone(), t)
            })
            .collect();
        self.scopes = saved_scopes;
        self.fns = saved_fns;
        self.silent = saved_silent;
        self.fn_assigned = saved_assigned;
        let name = path.rsplit('.').next().unwrap_or(path).to_string();
        let m = Rc::new(ModInfo { name, vars });
        self.modules.insert(key, m.clone());
        Ty::Module(m)
    }

    fn silent_saved(&mut self, f: impl FnOnce(&mut Checker) -> Ty) {
        let saved = std::mem::replace(&mut self.silent, 0);
        f(self);
        self.silent = saved;
    }

    fn decl_ty_in(&mut self, scope: &Scope, d: &str) -> Ty {
        self.scopes.push(scope.clone());
        let t = self.decl_ty(d);
        self.scopes.pop();
        t
    }

    // -------------------------------------------------------------- expressions
    fn check_key(&mut self, k: &Ty, line: usize) -> bool {
        match k {
            Ty::Text | Ty::Int | Ty::F64 | Ty::Num | Ty::Unknown => true,
            other => {
                if let Some(n) = other.name() {
                    self.err(NunnError::new(format!("a map key must be text or a number, not {}", n), line));
                }
                false
            }
        }
    }

    /// t[i]: the position must be a whole number inside the first size.
    fn tensor_position(&mut self, shape: &Shape, it: &Ty, idx: Option<&Expr>, line: usize) -> Ty {
        if it.known() && !matches!(it, Ty::Int | Ty::Num) {
            return self.err(NunnError::new("tensor positions must be whole numbers", line));
        }
        let Some(sh) = shape else { return Ty::Unknown };
        if let (Some(Some(n)), Some(i)) = (sh.first(), idx.and_then(literal_number)) {
            let i = i as i64;
            if !(-n <= i && i < *n) {
                return self.err(NunnError::new(format!("position {} is outside the tensor (its first size is {})", i, n), line)
                    .hint(format!("positions start at 0, so the last one is {}", n - 1)));
            }
        }
        if sh.len() > 1 { Ty::Tensor(Some(sh[1..].to_vec())) } else { Ty::Num }
    }

    /// + - * / ^ % and · where one side is a tensor and the other a number or tensor.
    fn tensor_arith(&mut self, op: &str, a: &Ty, b: &Ty, line: usize) -> Ty {
        let shape = |t: &Ty| -> Shape {
            match t {
                Ty::Tensor(s) => s.clone(),
                _ => Some(vec![]), // a single number
            }
        };
        let (sa, sb) = (shape(a), shape(b));
        if op == "·" && a.is_tensor() && b.is_tensor() {
            let (Some(sa), Some(sb)) = (sa, sb) else { return Ty::Unknown };
            if sa.len() > 2 || sb.len() > 2 {
                return self.err(NunnError::new("· works on vectors and matrices; use matmul over batches later", line));
            }
            if sa.is_empty() || sb.is_empty() {
                return Ty::Unknown;
            }
            let (ia, ib) = (sa[sa.len() - 1], sb[0]);
            if let (Some(x), Some(y), Some(fa), Some(fb)) = (ia, ib, full(&sa), full(&sb)) {
                if x != y {
                    let hint = if (fa.len() == 2 && fa[0] == y) || (fb.len() == 2 && fb[fb.len() - 1] == x) {
                        "transpose one side with .T"
                    } else {
                        "the last size on the left must equal the first size on the right"
                    };
                    return self.err(NunnError::new(format!("cannot multiply shapes {} · {}: inner sizes {} and {} differ",
                                                            shape_text(&fa), shape_text(&fb), x, y), line).hint(hint));
                }
            }
            let mut out: Vec<Option<i64>> = sa[..sa.len() - 1].to_vec();
            out.extend_from_slice(&sb[1..]);
            return if out.is_empty() { Ty::Num } else { Ty::Tensor(Some(out)) };
        }
        let op = if op == "·" { "*" } else { op };
        let (Some(sa), Some(sb)) = (sa, sb) else { return Ty::Tensor(None) };
        // numpy broadcasting: line the sizes up from the right; equal, or one of them 1
        let n = sa.len().max(sb.len());
        let mut out = vec![None; n];
        for k in 0..n {
            let x = if k < n - sa.len() { Some(1) } else { sa[k - (n - sa.len())] };
            let y = if k < n - sb.len() { Some(1) } else { sb[k - (n - sb.len())] };
            out[k] = match (x, y) {
                (Some(1), y) => y,
                (x, Some(1)) => x,
                (Some(x), Some(y)) if x == y => Some(x),
                (Some(_), Some(_)) => {
                    if let (Some(fa), Some(fb)) = (full(&sa), full(&sb)) {
                        return self.err(NunnError::new(
                            format!("cannot use '{}' on shapes {} and {}", op, shape_text(&fa), shape_text(&fb)), line)
                            .hint("shapes must match, or one side must be a single number or a row that repeats"));
                    }
                    return Ty::Tensor(None);
                }
                _ => None,
            };
        }
        Ty::Tensor(Some(out))
    }

    fn check_index(&mut self, lt: &Ty, it: &Ty, line: usize) -> bool {
        if !matches!(lt, Ty::List(_) | Ty::Text) {
            if let Some(n) = lt.name() {
                self.err(NunnError::new(format!("cannot index into a {}", n), line));
            }
            return false;
        }
        if it.known() && !matches!(it, Ty::Int | Ty::Num) {
            let e = NunnError::new("list positions must be whole numbers", line);
            self.err(if matches!(it, Ty::List(_)) { e.hint("to copy a part, push() the items you want in a loop") } else { e });
            return false;
        }
        true
    }

    fn field_of(&mut self, ot: &Ty, name: &str, line: usize) -> Ty {
        let fixed = |fields: &[(&str, Ty)], what: &str, all: &str| -> Result<Ty, NunnError> {
            fields.iter().find(|(n, _)| *n == name).map(|(_, t)| t.clone()).ok_or_else(|| {
                NunnError::new(format!("{} has no field '{}'", what, name), line).hint(format!("fields: {}", all))
            })
        };
        let r = match ot {
            Ty::Unknown => return Ty::Unknown,
            Ty::Tensor(shape) => {
                if name == "T" {
                    return match shape {
                        Some(sh) if sh.len() == 2 => Ty::Tensor(Some(vec![sh[1], sh[0]])),
                        Some(sh) => self.err(NunnError::new(".T transposes a matrix (2 dimensions)", line)
                            .hint(format!("this tensor has {}; use transpose()", sh.len()))),
                        None => Ty::Tensor(None),
                    };
                }
                fixed(&[("shape", Ty::List(Box::new(Ty::Int))), ("rank", Ty::Int), ("size", Ty::Int),
                        ("dtype", Ty::Text)], "a tensor", "shape, rank, size, dtype, T")
            }
            Ty::Store => fixed(&[("dim", Ty::Int), ("count", Ty::Int)], "a store", "dim, count"),
            Ty::Image => fixed(&[("width", Ty::Int), ("height", Ty::Int), ("channels", Ty::Int), ("mode", Ty::Unknown)],
                               "an image", "width, height, channels, mode"),
            Ty::Audio => fixed(&[("duration", Ty::Qty(TIME)), ("rate", qty(dpow(&TIME, -1))), ("channels", Ty::Int),
                                 ("frames", Ty::Int)], "audio", "duration, rate, channels, frames"),
            Ty::Rec(r) => match r.fields.iter().find(|(n, ..)| n == name) {
                Some((_, t, _)) => {
                    let t = t.clone();
                    return self.decl_ty(&t);
                }
                None => {
                    let names: Vec<&str> = r.fields.iter().map(|(n, ..)| n.as_str()).collect();
                    let hint = match closest(name, &names, 0.6) {
                        Some(c) => format!("did you mean '{}'?", c),
                        None => format!("fields: {}", names.join(", ")),
                    };
                    Err(NunnError::new(format!("{} has no field '{}'", r.name, name), line).hint(hint))
                }
            },
            Ty::Module(m) => {
                if let Some((_, t)) = m.vars.iter().find(|(n, _)| n == name) {
                    if !name.starts_with('_') {
                        return t.clone();
                    }
                    Err(NunnError::new(format!("'{}' is private to module {}", name, m.name), line)
                        .hint("names starting with _ are not visible outside their file"))
                } else {
                    let public: Vec<&str> =
                        m.vars.iter().map(|(n, _)| n.as_str()).filter(|n| !n.starts_with('_')).collect();
                    Err(NunnError::new(format!("module {} has no '{}'", m.name, name), line)
                        .maybe_hint(closest(name, &public, 0.6).map(|c| format!("did you mean '{}'?", c))))
                }
            }
            other => match other.name() {
                Some(n) => Err(NunnError::new(format!("a {} has no fields", n), line)
                    .hint(habit(&format!(".{}", name)).unwrap_or("only records and modules have fields"))),
                None => return Ty::Unknown,
            },
        };
        match r {
            Ok(t) => t,
            Err(e) => self.err(e),
        }
    }

    pub fn expr(&mut self, e: &Expr) -> Ty {
        match e {
            Expr::Int(..) => Ty::Int,
            Expr::Float(..) => Ty::F64,
            Expr::Str(..) => Ty::Text,
            Expr::Bool(..) => Ty::Bool,
            Expr::None(_) => Ty::None,
            Expr::Quantity(_, _, atoms) => {
                let (d, _) = unit_expr(atoms);
                if d == ZERO { Ty::Unknown } else { Ty::Qty(d) }
            }
            Expr::Convert(line, x, atoms) => {
                let t = self.expr(x);
                let (d, label) = unit_expr(atoms);
                match t {
                    Ty::Qty(have) if have == d => Ty::Qty(d),
                    Ty::Qty(have) => self.err(NunnError::new(
                        format!("cannot convert {} to {}", describe(&have), describe(&d)), *line)),
                    Ty::Unknown => Ty::Qty(d),
                    other => match other.name() {
                        Some(n) => self.err(NunnError::new(format!("cannot convert a {} to {}", n, label), *line)
                            .hint("only quantities with units can be converted")),
                        None => Ty::Unknown,
                    },
                }
            }
            Expr::Name(line, n) => match self.lookup(n) {
                Some((t, ..)) => t,
                None => {
                    let names = self.all_names();
                    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                    let hint = match (habit(n), closest(n, &refs, 0.6)) {
                        _ if self.sums.contains(&(n.clone(), *line)) =>
                            format!("∑ adds only what comes right after its brackets: write ∑({} in ...) ({} * 2)", n, n),
                        _ if self.comes_later(n, *line) => "it is declared further down: this line must come after it".into(),
                        (Some(h), _) => h.to_string(),
                        (_, Some(c)) => format!("did you mean '{}'?", c),
                        _ => format!("declare it first: let {} = ...", n),
                    };
                    self.err(NunnError::new(format!("'{}' has not been declared", n), *line).hint(hint))
                }
            },
            Expr::List(_, items) => {
                let mut t: Option<Ty> = None;
                for it in items {
                    let x = self.expr(it);
                    t = Some(match t {
                        None => x,
                        Some(prev) => join(&prev, &x),
                    });
                }
                Ty::List(Box::new(t.unwrap_or(Ty::Unknown)))
            }
            Expr::Map(line, pairs) => {
                let (mut kt, mut vt): (Option<Ty>, Option<Ty>) = (None, None);
                for (k, v) in pairs {
                    let a = self.expr(k);
                    self.check_key(&a, *line);
                    let b = self.expr(v);
                    kt = Some(kt.map_or(a.clone(), |p| join(&p, &a)));
                    vt = Some(vt.map_or(b.clone(), |p| join(&p, &b)));
                }
                Ty::Map(Box::new(kt.unwrap_or(Ty::Unknown)), Box::new(vt.unwrap_or(Ty::Unknown)))
            }
            Expr::Range(line, a, b) => {
                let ta = self.expr(a);
                let tb = self.expr(b);
                let whole = |t: &Ty| matches!(t, Ty::Int | Ty::Bool | Ty::Num | Ty::Unknown);
                if !whole(&ta) || !whole(&tb) {
                    return self.err(NunnError::new("ranges need whole numbers, like 1..10", *line));
                }
                Ty::List(Box::new(Ty::Int))
            }
            Expr::Sum(line, var, iter, body) => {
                let it = self.expr(iter);
                let item = match &it {
                    Ty::List(t) => (**t).clone(),
                    Ty::Text => Ty::Text,
                    Ty::Map(k, _) => (**k).clone(),
                    _ => Ty::Unknown,
                };
                self.scopes.push(Scope::default());
                self.declare_given(var, item, None);
                let bt = self.expr(body);
                self.scopes.pop();
                self.sums.insert((var.clone(), *line));
                match bt {
                    Ty::Int | Ty::F64 | Ty::Num | Ty::Qty(_) => bt,
                    _ => Ty::Unknown,
                }
            }
            Expr::Index(line, x, i) => {
                let lt = self.expr(x);
                let it = self.expr(i);
                match &lt {
                    Ty::Tensor(shape) => {
                        let shape = shape.clone();
                        self.tensor_position(&shape, &it, Some(i), *line)
                    }
                    Ty::Unknown => Ty::Unknown,
                    Ty::Map(_, v) => (**v).clone(),
                    _ => {
                        if !self.check_index(&lt, &it, *line) {
                            return Ty::Unknown;
                        }
                        match lt {
                            Ty::List(t) => *t,
                            _ => Ty::Text,
                        }
                    }
                }
            }
            Expr::Field(line, x, name) => {
                let ot = self.expr(x);
                self.field_of(&ot, name, *line)
            }
            Expr::Unary(line, op, x) => {
                let t = self.expr(x);
                if op == "not" {
                    self.truthy(&t, *line);
                    return Ty::Bool;
                }
                match t {
                    Ty::List(_) | Ty::Qty(_) | Ty::Tensor(_) | Ty::Unknown => t,
                    Ty::Int | Ty::F64 | Ty::Num => t,
                    other => self.need_num(&other, "-", *line),
                }
            }
            Expr::Binary(line, op, a, b) => {
                if op == "and" || op == "or" {
                    let ta = self.expr(a);
                    self.truthy(&ta, *line);
                    let tb = self.expr(b);
                    self.truthy(&tb, *line);
                    return Ty::Bool;
                }
                let ta = self.expr(a);
                let tb = self.expr(b);
                self.binop(op, &ta, &tb, a, b, *line)
            }
            Expr::Call(line, f, args, named) => self.call(*line, f, args, named),
        }
    }

    fn need_num(&mut self, t: &Ty, op: &str, line: usize) -> Ty {
        if t.is_num() || !t.known() {
            return Ty::Unknown;
        }
        match t.name() {
            Some(n) => self.err(NunnError::new(format!("'{}' needs numbers, but got {}", op, n), line)),
            None => Ty::Unknown,
        }
    }

    fn binop<'e>(&mut self, op: &str, a: &Ty, b: &Ty, aexpr: &'e Expr, bexpr: &'e Expr, line: usize) -> Ty {
        if op == "==" || op == "!=" {
            return Ty::Bool;
        }
        if !a.known() || !b.known() {
            return Ty::Unknown;
        }
        if a.is_tensor() || b.is_tensor() {
            for v in [a, b] {
                if let Ty::Qty(_) = v {
                    return self.err(NunnError::new("tensors with units are not supported yet", line)
                        .hint("use value() to take the plain number first"));
                }
                if !v.is_num() && !v.is_tensor() {
                    let n = v.name().unwrap();
                    let hint = matches!(v, Ty::List(_)).then(|| "turn a list into a tensor with tensor([...])".to_string());
                    return self.err(NunnError::new(format!("cannot use '{}' on a tensor and a {}", op, n), line)
                        .maybe_hint(hint));
                }
            }
            if ["<", "<=", ">", ">="].contains(&op) {
                return self.err(NunnError::new(format!("tensors cannot be compared with '{}'", op), line)
                    .hint("compare a single value, e.g. max(t) > 1, or use =="));
            }
            return self.tensor_arith(op, a, b, line);
        }
        let media = |t: &Ty| matches!(t, Ty::Image | Ty::Audio);
        if media(a) || media(b) {
            if op == "+" && *a == Ty::Audio && *b == Ty::Audio {
                return Ty::Audio;
            }
            let (na, nb) = (a.name().unwrap_or_default(), b.name().unwrap_or_default());
            return self.err(NunnError::new(format!("'{}' does not work on {} and {}", op, na, nb), line)
                .hint("audio clips join with +; use mix(a, b) to play them together"));
        }
        let mut op = op;
        if op == "·" {
            if matches!(a, Ty::List(_)) && matches!(b, Ty::List(_)) {
                return Ty::Unknown;
            }
            op = "*";
        }
        if let (Ty::List(x), _) | (_, Ty::List(x)) = (a, b) {
            // element by element. An empty list never fails, so stay quiet unless the
            // list is written out with items; then the first pair shows what happens.
            let (ea, eb) = match (a, b) {
                (Ty::List(p), Ty::List(q)) => ((**p).clone(), (**q).clone()),
                (Ty::List(p), other) => ((**p).clone(), other.clone()),
                (other, _) => (other.clone(), (**x).clone()),
            };
            let items = |t: &Ty, e: &Expr| -> Option<usize> {
                match (t, e) {
                    (Ty::List(_), Expr::List(_, xs)) if !xs.is_empty() => Some(xs.len()),
                    (Ty::List(_), _) => None,
                    _ => Some(0),
                }
            };
            let first = |e: &'e Expr| -> &'e Expr {
                match e {
                    Expr::List(_, xs) if !xs.is_empty() => &xs[0],
                    other => other,
                }
            };
            let certain = items(a, aexpr).is_some() && items(b, bexpr).is_some();
            if certain && op == "+" {
                if let (Some(n), Some(m)) = (items(a, aexpr), items(b, bexpr)) {
                    if n > 0 && m > 0 && n != m {
                        return self.err(NunnError::new(format!("cannot add vectors of length {} and {}", n, m), line)
                            .hint("lists add item by item, like vectors; to put one after the other, push() its items in a loop"));
                    }
                }
            }
            if !certain {
                self.silent += 1;
            }
            let r = self.binop(op, &ea, &eb, first(aexpr), first(bexpr), line);
            if !certain {
                self.silent -= 1;
            }
            return Ty::List(Box::new(r));
        }
        if op == "+" && (*a == Ty::Text || *b == Ty::Text) {
            return Ty::Text;
        }
        if matches!(a, Ty::Qty(_)) || matches!(b, Ty::Qty(_)) {
            return self.quantity_op(op, a, b, aexpr, bexpr, line);
        }
        if ["<", "<=", ">", ">="].contains(&op) && *a == Ty::Bool && *b != Ty::Bool {
            return self.err(NunnError::new("comparisons cannot be chained like a < b < c", line)
                .hint("write it as a < b and b < c"));
        }
        if !a.is_num() {
            return self.need_num(a, op, line);
        }
        if !b.is_num() {
            return self.need_num(b, op, line);
        }
        if (op == "/" || op == "%") && literal_number(bexpr) == Some(0.0) {
            return self.err(NunnError::new("division by zero", line)
                .hint("check the divisor is not 0 before dividing"));
        }
        let both_int = *a == Ty::Int && *b == Ty::Int;
        let any_float = *a == Ty::F64 || *b == Ty::F64;
        match op {
            "<" | "<=" | ">" | ">=" => Ty::Bool,
            "+" | "-" | "*" | "%" if both_int => Ty::Int,
            "+" | "-" | "*" | "%" | "/" | "^" if any_float => Ty::F64,
            _ => Ty::Num,
        }
    }

    fn quantity_op(&mut self, op: &str, a: &Ty, b: &Ty, aexpr: &Expr, bexpr: &Expr, line: usize) -> Ty {
        for v in [a, b] {
            if !matches!(v, Ty::Qty(_)) && !v.is_num() {
                return self.need_num(v, op, line);
            }
        }
        let unit_err = |msg: String| NunnError::new(msg, line).hint("both sides must measure the same kind of thing");
        match op {
            "+" | "-" => match (a, b) {
                (Ty::Qty(x), Ty::Qty(y)) if x == y => Ty::Qty(*x),
                (Ty::Qty(x), Ty::Qty(y)) => {
                    self.err(unit_err(format!("cannot use '{}' on {} and {}", op, describe(x), describe(y))))
                }
                (Ty::Qty(x), _) => {
                    // a plain number: only 0 is allowed, and that is only known for literals
                    match literal_number(bexpr) {
                        Some(v) if v != 0.0 => self.err(unit_err(format!(
                            "cannot use '{}' on {} and a plain number", op, describe(x)))),
                        _ => Ty::Qty(*x),
                    }
                }
                (_, Ty::Qty(y)) => {
                    // 3 - 5 kg runs as (-(5 kg)) + 3, so the message says '+'
                    match literal_number(aexpr) {
                        Some(v) if v != 0.0 => self.err(unit_err(format!(
                            "cannot use '+' on {} and a plain number", describe(y)))),
                        _ => Ty::Qty(*y),
                    }
                }
                _ => Ty::Unknown,
            },
            "*" => match (a, b) {
                (Ty::Qty(x), Ty::Qty(y)) => qty(dmul(x, y)),
                (Ty::Qty(x), _) | (_, Ty::Qty(x)) => Ty::Qty(*x),
                _ => Ty::Unknown,
            },
            "/" => {
                if literal_number(bexpr) == Some(0.0) {
                    return self.err(NunnError::new("division by zero", line)
                        .hint("check the divisor is not 0 before dividing"));
                }
                match (a, b) {
                    (Ty::Qty(x), Ty::Qty(y)) => qty(ddiv(x, y)),
                    (Ty::Qty(x), _) => Ty::Qty(*x),
                    (_, Ty::Qty(y)) => qty(dpow(y, -1)),
                    _ => Ty::Unknown,
                }
            }
            "^" => match (a, b) {
                (Ty::Qty(_), Ty::Qty(_)) => self.err(NunnError::new(
                    "a power must be a plain number, not a quantity with units", line)),
                (Ty::Qty(x), _) => match literal_number(bexpr) {
                    Some(n) if n.fract() != 0.0 => self.err(NunnError::new(
                        "quantities with units can only be raised to whole-number powers", line)
                        .hint("use sqrt() for square roots")),
                    Some(n) => qty(dpow(x, n as i32)),
                    None => Ty::Unknown,
                },
                _ => Ty::Unknown,
            },
            "<" | "<=" | ">" | ">=" => match (a, b) {
                (Ty::Qty(x), Ty::Qty(y)) if x == y => Ty::Bool,
                (Ty::Qty(x), Ty::Qty(y)) => {
                    self.err(unit_err(format!("cannot compare {} and {}", describe(x), describe(y))))
                }
                (Ty::Qty(x), _) | (_, Ty::Qty(x)) => {
                    self.err(unit_err(format!("cannot compare {} and a plain number", describe(x))))
                }
                _ => Ty::Unknown,
            },
            _ => self.err(NunnError::new(format!("'{}' does not work on quantities with units", op), line)),
        }
    }

    // -------------------------------------------------------------- calls
    fn call(&mut self, line: usize, f: &Expr, args: &[Expr], named: &[(String, Expr)]) -> Ty {
        let ft = self.expr(f);
        match ft {
            Ty::Builtin("push") => {
                if args.len() != 2 {
                    return self.err(NunnError::new("push() takes a list and a value", line).hint("e.g. push(items, 5)"));
                }
                if !self.check_mutable(&args[0], line, "push()") {
                    return Ty::Unknown;
                }
                let lt = self.expr(&args[0]);
                if lt.known() && !matches!(lt, Ty::List(_)) {
                    if let Some(n) = lt.name() {
                        return self.err(NunnError::new(format!("push() needs a list, not a {}", n), line));
                    }
                }
                let vt = self.expr(&args[1]);
                if let Some(d) = self.declared_type(&args[0]) {
                    let (base, targs) = split_type(&d);
                    if base == "list" && targs.len() == 1 {
                        let who = format!("the item pushed onto '{}'", place_text(&args[0]));
                        self.check_type(&vt, Some(&args[1]), &targs[0].clone(), "", line, Some(who));
                    }
                }
                // an untyped list may now hold a new kind of item
                if let (Expr::Name(_, n), Ty::List(old)) = (&args[0], &lt) {
                    let joined = Ty::List(Box::new(join(old, &vt)));
                    let n = n.clone();
                    for s in self.scopes.iter_mut().rev() {
                        if let Some(slot) = s.vars.iter_mut().find(|(x, _)| *x == n) {
                            if slot.1.declared.is_none() {
                                slot.1.ty = joined;
                            }
                            break;
                        }
                    }
                } else {
                    self.widen_root(&args[0]);
                }
                Ty::None
            }
            Ty::Builtin("remove") => {
                if args.len() != 2 || !named.is_empty() {
                    return self.err(NunnError::new("remove() takes a map and a key", line)
                        .hint("e.g. remove(ages, \"ravi\")"));
                }
                if !self.check_mutable(&args[0], line, "remove()") {
                    return Ty::Unknown;
                }
                let mt = self.expr(&args[0]);
                self.expr(&args[1]);
                if mt.known() && !matches!(mt, Ty::Map(..)) {
                    if let Some(n) = mt.name() {
                        return self.err(NunnError::new(format!("remove() needs a map, not a {}", n), line));
                    }
                }
                Ty::None
            }
            Ty::Builtin("add") => {
                if !(2..=3).contains(&args.len()) || named.iter().any(|(k, _)| k != "vector") {
                    return self.err(NunnError::new("add() takes a store, a value and optional details", line)
                        .hint("e.g. add(docs, \"some text\", {\"source\": \"notes.txt\"})"));
                }
                if !self.check_mutable(&args[0], line, "add()") {
                    return Ty::Unknown;
                }
                let st = self.expr(&args[0]);
                if st.known() && st != Ty::Store {
                    if let Some(n) = st.name() {
                        return self.err(NunnError::new(format!("add() needs a store, not a {}", n), line)
                            .hint("make one with: var docs = store()"));
                    }
                }
                for a in &args[1..] {
                    self.expr(a);
                }
                for (_, a) in named {
                    self.expr(a);
                }
                Ty::Int
            }
            _ => {
                let ats: Vec<Ty> = args.iter().map(|a| self.expr(a)).collect();
                let kts: Vec<Ty> = named.iter().map(|(_, a)| self.expr(a)).collect();
                match ft {
                    Ty::RecType(r) => self.construct(&r, args, &ats, named, &kts, line),
                    Ty::Fn(info) => {
                        let closure = match f {
                            Expr::Name(..) => self.scope_of(&info),
                            _ => None,
                        };
                        self.call_fn(&info, closure, args, &ats, named, &kts, line)
                    }
                    Ty::Builtin(name) => self.builtin(name, args, &ats, named, &kts, line),
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        if !named.is_empty() {
                            return self.err(NunnError::new("this does not take named values", line));
                        }
                        match other.name() {
                            Some(n) => self.err(NunnError::new(format!("a {} is not a function", n), line)),
                            None => Ty::Unknown,
                        }
                    }
                }
            }
        }
    }

    fn construct(&mut self, r: &Rc<RecInfo>, args: &[Expr], ats: &[Ty], named: &[(String, Expr)], kts: &[Ty],
                 line: usize) -> Ty {
        if args.len() > r.fields.len() {
            return self.err(NunnError::new(
                format!("{} has {} field(s) but got {} values", r.name, r.fields.len(), args.len()), line));
        }
        let names: Vec<&str> = r.fields.iter().map(|(n, ..)| n.as_str()).collect();
        for (k, _) in named {
            if !names.contains(&k.as_str()) {
                let hint = match closest(k, &names, 0.6) {
                    Some(c) => format!("did you mean '{}'?", c),
                    None => format!("fields: {}", names.join(", ")),
                };
                return self.err(NunnError::new(format!("{} has no field '{}'", r.name, k), line).hint(hint));
            }
        }
        for (i, (fname, ftype, default)) in r.fields.iter().enumerate() {
            let (t, e) = if i < args.len() {
                if named.iter().any(|(k, _)| k == fname) {
                    return self.err(NunnError::new(format!("'{}' is given twice", fname), line));
                }
                (ats[i].clone(), Some(&args[i]))
            } else if let Some(j) = named.iter().position(|(k, _)| k == fname) {
                (kts[j].clone(), Some(&named[j].1))
            } else if let Some(d) = default {
                (d.clone(), None)
            } else {
                let example: Vec<String> = names.iter().map(|n| format!("{}: ...", n)).collect();
                return self.err(NunnError::new(format!("{} needs a value for '{}'", r.name, fname), line)
                    .hint(format!("e.g. {}({})", r.name, example.join(", "))));
            };
            let who = format!("{}.{}", r.name, fname);
            if let Some(err) = self.type_error(&t, e, ftype, &who, line, None) {
                return self.err(err);
            }
        }
        Ty::Rec(r.clone())
    }

    /// How many scopes a function can see (its closure), when the scope it was defined in is
    /// still there: not when another function made it and gave it back, nor a module's.
    fn scope_of(&self, info: &FnInfo) -> Option<usize> {
        self.scopes.iter().rposition(|s| s.id == info.scope).map(|i| i + 1)
    }

    /// Checks a function's body again with the types of the values it is called with,
    /// as the interpreter runs it: `add(1, none)` fails inside add(). Gives back the type
    /// of its result.
    fn instantiate(&mut self, f: &Rc<FnInfo>, closure: usize, vals: &[Ty]) -> Ty {
        let declared = f.ret.as_deref().map(|r| self.place_ty(r));
        if self.instances.len() >= 6 || self.instances.iter().any(|g| Rc::ptr_eq(g, f)) {
            return declared.unwrap_or(Ty::Unknown); // recursion: the result depends on the run
        }
        let key = (Rc::as_ptr(f) as usize, format!("{:?}", vals));
        if let Some((t, reported, _)) = self.instance_cache.get(&key) {
            if *reported || self.silent > 0 {
                return t.clone();
            }
        }
        let caller = self.scopes.split_off(closure);
        let saved_loops = self.fns.len();
        self.instances.push(f.clone());
        self.push_scope(&f.body, true);
        for ((p, typ), t) in f.params.iter().zip(vals) {
            let t = match typ.as_deref() {
                Some(d) if t.known() => self.stored(d, t.clone()),
                Some(d) => self.place_ty(d),
                None => t.clone(),
            };
            self.declare_given(p, t, typ.clone());
        }
        self.fns.push(FnCtx { name: f.name.clone(), ret: f.ret.clone(), returns: vec![] });
        self.block(&f.body);
        let ctx = self.fns.pop().unwrap();
        self.fns.truncate(saved_loops);
        self.instances.pop();
        self.scopes.pop();
        self.scopes.extend(caller);
        let mut result = match declared {
            Some(d) => d,
            None => {
                let mut r: Option<Ty> = if always_returns(&f.body) { None } else { Some(Ty::None) };
                for t in ctx.returns {
                    r = Some(r.map_or(t.clone(), |p| join(&p, &t)));
                }
                r.unwrap_or(Ty::Unknown)
            }
        };
        if let Ty::Rec(_) | Ty::Fn(_) | Ty::Module(_) | Ty::RecType(_) = result {
            // keep these as they are
        } else if !result.known() {
            result = Ty::Unknown;
        }
        self.instance_cache.insert(key, (result.clone(), self.silent == 0, f.clone()));
        result
    }

    fn call_fn(&mut self, f: &Rc<FnInfo>, closure: Option<usize>, args: &[Expr], ats: &[Ty], named: &[(String, Expr)], kts: &[Ty],
               line: usize) -> Ty {
        // bind_named: named values fill the parameters after the positional ones, in order
        let mut vals: Vec<(Ty, &Expr)> = ats.iter().cloned().zip(args.iter()).collect();
        let mut used = vec![false; named.len()];
        for (p, _) in f.params.iter().skip(args.len()) {
            match named.iter().position(|(k, _)| k == p) {
                Some(j) => {
                    used[j] = true;
                    vals.push((kts[j].clone(), &named[j].1));
                }
                None => break,
            }
        }
        if let Some(j) = used.iter().position(|u| !u) {
            let ps: Vec<&str> = f.params.iter().map(|(n, _)| n.as_str()).collect();
            return self.err(NunnError::new(
                format!("{}() has no parameter '{}' (or it was given twice)", f.name, named[j].0), line)
                .hint(format!("parameters: {}", ps.join(", "))));
        }
        if vals.len() != f.params.len() {
            return self.err(NunnError::new(
                format!("{}() takes {} value(s) but got {}", f.name, f.params.len(), vals.len()), line));
        }
        for ((p, typ), (t, e)) in f.params.iter().zip(vals.iter()) {
            if let Some(typ) = typ {
                if let Some(err) = self.type_error(t, Some(e), typ, p, line, Some(format!("'{}' in {}()", p, f.name))) {
                    return self.err(err);
                }
            }
        }
        match closure {
            Some(c) => {
                let ts: Vec<Ty> = vals.iter().map(|(t, _)| t.clone()).collect();
                self.instantiate(f, c, &ts)
            }
            None => f.ret.as_deref().map(|r| self.place_ty(r)).unwrap_or(Ty::Unknown),
        }
    }

    /// What a built-in gives back, and the argument mistakes that are certain.
    fn builtin(&mut self, name: &str, args: &[Expr], a: &[Ty], named: &[(String, Expr)], kts: &[Ty],
               line: usize) -> Ty {
        // the options each built-in takes by name (its Python parameter names)
        let options: Option<&[&str]> = match name {
            "search" => Some(&["st", "q", "top", "where", "mode", "vector"]),
            "store" => Some(&["dim"]),
            "vectors" => Some(&["folder", "words", "piece", "dim"]),
            "tensor" => Some(&["v", "dtype"]),
            "embed" => Some(&["v", "dim"]),
            "round" => Some(&["x", "n"]),
            "quantize" => Some(&["t", "bits", "per_row"]),
            "read" => Some(&["p", "quantize", "key", "sha512"]),
            "write" => Some(&["p", "value", "key"]),
            "print" => Some(&[]),
            _ => None,
        };
        if !named.is_empty() {
            let Some(options) = options else { return Ty::Unknown };
            // search() checks its store before it looks at the options
            if name == "search" && a.first() != Some(&Ty::Store) {
                return Ty::Unknown;
            }
            if let Some((k, _)) = named.iter().find(|(k, _)| !options.contains(&k.as_str())) {
                return self.err(NunnError::new(format!("{}() has no option '{}'", name, k), line));
            }
        }
        // a value given by position or by name
        let arg = |i: usize, key: &str| -> Option<(Ty, &Expr)> {
            if i < args.len() {
                return Some((a[i].clone(), &args[i]));
            }
            named.iter().position(|(k, _)| k == key).map(|j| (kts[j].clone(), &named[j].1))
        };
        let fail = |c: &mut Checker, msg: String, hint: Option<&str>| -> Ty {
            c.err(NunnError::new(format!("{}(): {}", name, msg), line).maybe_hint(hint.map(String::from)))
        };
        let freq = qty(dpow(&TIME, -1));
        let is = |t: &Ty, want: &Ty| -> Option<bool> { t.known().then(|| t == want) };
        match name {
            "tone" if (2..=3).contains(&args.len()) && named.is_empty() => {
                match is(&a[0], &freq) {
                    Some(false) => return fail(self, "the pitch must be a frequency, e.g. 440 Hz".into(), None),
                    None => return Ty::Audio,
                    _ => {}
                }
                if is(&a[1], &Ty::Qty(TIME)) == Some(false) {
                    return fail(self, "the duration must be a time, e.g. 2 s or 500 ms".into(), None);
                }
                return Ty::Audio;
            }
            "silence" if args.len() == 1 && named.is_empty() => {
                if is(&a[0], &Ty::Qty(TIME)) == Some(false) {
                    return fail(self, "the duration must be a time, e.g. 2 s or 500 ms".into(), None);
                }
                return Ty::Audio;
            }
            "trim" if args.len() == 3 && named.is_empty() && a[0] == Ty::Audio => {
                for (i, what) in [(1, "the start"), (2, "the end")] {
                    match is(&a[i], &Ty::Qty(TIME)) {
                        Some(false) => return fail(self, format!("{} must be a time, e.g. 2 s or 500 ms", what), None),
                        None => return Ty::Audio,
                        _ => {}
                    }
                }
                return Ty::Audio;
            }
            "tensor" if (1..=2).contains(&(args.len() + named.len())) => {
                if let Some((t, e)) = arg(0, "v") {
                    if t.known() && !matches!(t, Ty::List(_) | Ty::Tensor(_)) {
                        return fail(self, "tensor() needs a list of numbers, e.g. tensor([[1, 2], [3, 4]])".into(), None);
                    }
                    let literal = matches!(e, Expr::List(..));
                    if let Some(Some(msg)) = if literal { self.tensor_items(e) } else { None } {
                        let hint = msg.starts_with("rows").then_some("e.g. tensor([[1, 2], [3, 4]])");
                        return fail(self, msg, hint);
                    }
                    if let Ty::Tensor(shape) = t {
                        return Ty::Tensor(shape);
                    }
                    return Ty::Tensor(if literal { literal_shape(e) } else { None });
                }
                return Ty::Tensor(None);
            }
            "zeros" | "ones" | "eye" | "rand" if named.is_empty() => {
                let mut sizes = args;
                let mut types = a;
                if let Some(last) = args.last() {
                    if a.last() == Some(&Ty::Text) {
                        let Expr::Str(_, dt) = last else { return Ty::Tensor(None) };
                        if !["f64", "f32", "f16", "i64", "i32", "i8", "int"].contains(&dt.as_str()) {
                            return fail(self, format!("unknown number type '{}'", dt),
                                        Some("use f64, f32, f16, i64, i32 or i8"));
                        }
                        sizes = &args[..args.len() - 1];
                        types = &a[..a.len() - 1];
                    }
                }
                let bad_size = |t: &Ty, e: &Expr| -> Option<bool> {
                    match t {
                        Ty::Int => literal_number(e).map(|v| v < 0.0).or(Some(false)),
                        Ty::Unknown | Ty::Num | Ty::List(_) => None,
                        _ => Some(true),
                    }
                };
                let checks: Vec<Option<bool>> = types.iter().zip(sizes).map(|(t, e)| bad_size(t, e)).collect();
                let single_list = sizes.len() == 1 && matches!(types[0], Ty::List(_) | Ty::Unknown);
                if !single_list && (sizes.is_empty() || checks.iter().any(|c| *c == Some(true)))
                    && checks.iter().all(|c| c.is_some())
                {
                    return fail(self, format!("{}() needs sizes as whole numbers, e.g. {}(3, 4)", name, name), None);
                }
                // the shape, when the sizes are written as numbers
                let lits: Option<Vec<i64>> = match sizes {
                    [Expr::List(_, xs)] => xs.iter().map(|x| literal_number(x).map(|v| v as i64)).collect(),
                    _ => sizes.iter().map(|x| literal_number(x).map(|v| v as i64)).collect(),
                };
                let shape = match (name, lits) {
                    ("eye", Some(v)) if v.len() == 1 => Some(vec![Some(v[0]), Some(v[0])]),
                    ("eye", _) => None,
                    (_, Some(v)) if !v.is_empty() => Some(v.into_iter().map(Some).collect()),
                    _ => None,
                };
                return Ty::Tensor(shape);
            }
            "transpose" if args.len() == 1 && named.is_empty() => {
                return match &a[0] {
                    Ty::Tensor(Some(sh)) => Ty::Tensor(Some(sh.iter().rev().cloned().collect())),
                    _ => Ty::Tensor(None),
                };
            }
            "reshape" if args.len() == 2 && named.is_empty() && a[0].is_tensor() => {
                let sizes: Option<Vec<i64>> = match &args[1] {
                    Expr::List(_, xs) => xs.iter().map(|x| match literal_number(x) {
                        Some(v) if v.fract() == 0.0 => Some(v as i64),
                        _ => None,
                    }).collect(),
                    _ => None,
                };
                if a[1].known() && !matches!(a[1], Ty::List(_)) {
                    return fail(self, "reshape() needs a list of sizes, e.g. reshape(t, [2, 3])".into(), None);
                }
                let Some(sizes) = sizes else { return Ty::Tensor(None) };
                if let Ty::Tensor(Some(old)) = &a[0] {
                    if let Some(old) = full(old) {
                        let (have, want) = (old.iter().product::<i64>(), sizes.iter().product::<i64>());
                        if have != want {
                            return fail(self, format!("cannot reshape {} ({} values) to {} ({} values)",
                                                      shape_text(&old), have, shape_text(&sizes), want), None);
                        }
                    }
                }
                return Ty::Tensor(Some(sizes.into_iter().map(Some).collect()));
            }
            "quantize" if (args.len() == 2 && named.is_empty()
                           || args.len() == 3 && named.is_empty()
                           || args.len() == 2 && named.len() == 1 && named[0].0 == "per_row")
                          && a[0].is_tensor() => {
                let bits = literal_number(&args[1]);
                if let Some(b) = bits {
                    if b != 8.0 && b != 4.0 {
                        return fail(self, "quantize() supports 8 or 4 bits".into(), None);
                    }
                }
                // per_row is looked at only after the bits, so only when they are certainly right
                if let (Some((t, e)), Some(_)) = (arg(2, "per_row"), bits) {
                    if t.known() && t != Ty::Bool {
                        return fail(self, "per_row must be true or false".into(), None);
                    }
                    if let (Expr::Bool(_, true), Ty::Tensor(Some(shape))) = (e, &a[0]) {
                        if shape.len() < 2 {
                            return fail(self, "per_row needs a matrix or more dimensions".into(),
                                        Some("a vector has one scale: quantize(v, 8)"));
                        }
                    }
                }
                return a[0].clone();
            }
            "dequantize" if args.len() == 1 && a[0].is_tensor() => return a[0].clone(),
            "read" if args.len() + named.len() == 2 => {
                if let Some((t, e)) = arg(1, "quantize") {
                    let bad = match literal_number(e) {
                        Some(b) => b != 8.0 && b != 4.0 && b != 2.0,
                        None => matches!(t, Ty::Bool | Ty::Text),
                    };
                    if bad {
                        return fail(self, "quantize must be 8, 4 or 2 bits".into(),
                                    Some("read(\"model.safetensors\", quantize: 8) keeps each weight in 1 byte"));
                    }
                }
            }
            "store" if args.len() + named.len() <= 1 => {
                if let Some((t, e)) = arg(0, "dim") {
                    let bad = match t {
                        Ty::Int => literal_number(e).map(|v| !(1.0..=8192.0).contains(&v)).unwrap_or(false),
                        Ty::Unknown | Ty::Num => false,
                        _ => true,
                    };
                    if bad {
                        return fail(self, "a store's dim must be a whole number from 1 to 8192".into(), None);
                    }
                }
                return Ty::Store;
            }
            "search" if a.first() == Some(&Ty::Store) && arg(1, "q").is_some() && args.len() <= 6 => {
                if let Some((t, e)) = arg(2, "top") {
                    let bad = match t {
                        Ty::Int => literal_number(e).map(|v| v < 1.0).unwrap_or(false),
                        Ty::Unknown | Ty::Num => return Ty::Unknown,
                        _ => true,
                    };
                    if bad {
                        return fail(self, "top: must be a whole number of results, 1 or more".into(), None);
                    }
                }
                if let Some((t, e)) = arg(4, "mode") {
                    match e {
                        Expr::Str(_, m) if !["hybrid", "meaning", "keyword"].contains(&m.as_str()) => {
                            return fail(self, format!("unknown search mode '{}'", m),
                                        Some("use hybrid, meaning or keyword"));
                        }
                        Expr::Str(..) => {}
                        _ => {
                            let _ = t;
                            return Ty::Unknown;
                        }
                    }
                }
                if let Some((t, _)) = arg(3, "where") {
                    if t.known() && !matches!(t, Ty::Map(..) | Ty::None) {
                        return fail(self, "where: must be a map, e.g. where: {\"type\": \"image\"}".into(), None);
                    }
                }
            }
            _ => {}
        }
        if !named.is_empty() {
            return match name {
                "search" => Ty::List(Box::new(Ty::Map(Box::new(Ty::Text), Box::new(Ty::Unknown)))),
                "store" | "vectors" => Ty::Store,
                "tensor" | "embed" => Ty::Tensor(None),
                _ => Ty::Unknown,
            };
        }
        let first = a.first().cloned().unwrap_or(Ty::Unknown);
        let needs = |want: &[Ty], what: &str| -> Option<String> {
            if a.is_empty() || !first.known() || want.contains(&first) {
                return None;
            }
            first.name().map(|n| format!("{}(): this needs {}, not a {}", name, what, n))
        };
        let need: Option<(Option<String>, Option<&str>)> = match name {
            "gray" | "resize" | "crop" | "flip" | "pixels" => Some((needs(&[Ty::Image], "an image"), None)),
            "volume" | "mix" | "loudness" | "samples" => Some((needs(&[Ty::Audio], "audio"), None)),
            "words" | "tokens" | "lines" | "split" | "lower" | "upper" | "replace" | "find" | "char_kind" | "code" | "from_json" => {
                Some((needs(&[Ty::Text], "text"), None))
            }
            "search" | "get" => Some((needs(&[Ty::Store], "a store"), Some("make one with store() or vectors(\"folder/\")"))),
            _ => None,
        };
        if let Some((Some(msg), hint)) = need {
            let mut e = NunnError::new(msg, line);
            if let Some(h) = hint {
                e = e.hint(h);
            }
            return self.err(e);
        }
        let all_num = !a.is_empty() && a.iter().all(|t| t.is_num());
        match name {
            "print" | "seed" | "delete" | "sleep" | "close" => Ty::None,
            "listen" | "connect" | "accept" | "threads" | "peer" => Ty::Int,
            "clock" => Ty::Qty(TIME),
            "receive" => Ty::Text,
            "waiting" | "send" => Ty::Bool,
            "len" | "find" | "code" => Ty::Int,
            "text" | "type" | "unit" | "join" | "lower" | "upper" | "replace" | "power_mode" | "char_kind" | "char" => Ty::Text,
            "has" | "exists" => Ty::Bool,
            "int" | "bits" => Ty::Int,
            "bit_and" | "bit_or" | "bit_xor" | "bit_not" | "shift_left" | "shift_right" | "wrap_add" | "wrap_mul" => Ty::Int,
            "file_sha512" => Ty::Text,
            "random_bytes" | "receive_bytes" => Ty::List(Box::new(Ty::Int)),
            "send_bytes" => Ty::Bool,
            "float" | "from_bits" => Ty::F64,
            "sizeof" | "memory_used" => Ty::Qty(DATA),
            "floor" | "ceil" if all_num => Ty::Int,
            "round" if a.len() == 1 && all_num => Ty::Int,
            "sin" | "cos" | "tan" if all_num => Ty::F64,
            "exp" | "log" if first.is_tensor() => first,
            "norm" if first.is_tensor() => Ty::Unknown,
            "exp" | "log" if all_num => Ty::F64,
            "abs" if a.len() == 1 && matches!(first, Ty::Int | Ty::F64 | Ty::Num | Ty::Qty(_) | Ty::Tensor(_)) => first,
            "value" if a.len() == 1 => match first {
                Ty::Qty(_) => Ty::Num,
                t if t.is_num() => t,
                _ => Ty::Unknown,
            },
            "sqrt" if a.len() == 1 => match first {
                Ty::Qty(d) => {
                    if d.iter().any(|p| p % 2 != 0) {
                        return self.err(NunnError::new(
                            format!("sqrt(): cannot take the square root of {}", describe(&d)), line)
                            .hint("every unit inside the root must have an even power, like m²"));
                    }
                    qty(d.map(|p| p / 2))
                }
                Ty::Tensor(_) => first,
                t if t.is_num() => Ty::F64,
                _ => Ty::Unknown,
            },
            "keys" => match first {
                Ty::Map(k, _) => Ty::List(k),
                _ => Ty::List(Box::new(Ty::Unknown)),
            },
            "values" => match first {
                Ty::Map(_, v) => Ty::List(v),
                _ => Ty::List(Box::new(Ty::Unknown)),
            },
            "tensor" | "zeros" | "ones" | "eye" | "rand" | "reshape" | "quantize" | "dequantize" | "transpose"
            | "embed" => Ty::Tensor(None),
            "conv" | "pool" | "concat" | "permute" | "take" => Ty::Tensor(None),
            "hadamard" if first.is_tensor() => match first {
                Ty::Tensor(Some(sh)) => Ty::Tensor(Some(sh)),
                _ => Ty::Tensor(None),
            },
            "relu" | "softmax" if first.is_tensor() => first,
            "image" | "gray" | "resize" | "crop" | "flip" => Ty::Image,
            "tone" | "silence" | "volume" | "mix" => Ty::Audio,
            "trim" => match first {
                Ty::Text if a.len() == 1 => Ty::Text,
                Ty::Audio => Ty::Audio,
                _ => Ty::Unknown,
            },
            "words" | "tokens" | "lines" | "split" | "args" | "files" | "folders" => Ty::List(Box::new(Ty::Text)),
            "store" | "vectors" => Ty::Store,
            "search" => Ty::List(Box::new(Ty::Map(Box::new(Ty::Text), Box::new(Ty::Unknown)))),
            _ => Ty::Unknown,
        }
    }
}

impl Checker {
    /// tensor([...]) checks its rows before running: Some(Some(message)) for a certain
    /// mistake, Some(None) when the literal is fine, None when it depends on the run.
    fn tensor_items(&mut self, e: &Expr) -> Option<Option<String>> {
        match e {
            Expr::List(_, items) => {
                let mut lens = Vec::new();
                for it in items {
                    match it {
                        Expr::List(_, xs) => lens.push(xs.len() as i64),
                        other => match self.quiet_ty(other) {
                            Ty::List(_) | Ty::Unknown => return None,
                            _ => lens.push(-1),
                        },
                    }
                }
                lens.sort();
                lens.dedup();
                if lens.len() > 1 {
                    return Some(Some("rows of a tensor must all be the same length".into()));
                }
                for it in items {
                    match self.tensor_items(it)? {
                        Some(m) => return Some(Some(m)),
                        None => {}
                    }
                }
                Some(None)
            }
            other => match self.quiet_ty(other) {
                t if t.is_num() => Some(None),
                Ty::Unknown | Ty::List(_) => None,
                _ => Some(Some("a tensor can only hold numbers".into())),
            },
        }
    }
}

/// Every size, when all of them are known.
fn full(shape: &[Option<i64>]) -> Option<Vec<i64>> {
    shape.iter().cloned().collect()
}

/// [2, 3], as the interpreter shows a shape.
fn shape_text<T: std::fmt::Display>(shape: &[T]) -> String {
    format!("[{}]", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))
}

/// The shape of tensor([[1, 2], [3, 4]]) when the rows are written out.
fn literal_shape(e: &Expr) -> Shape {
    match e {
        Expr::List(_, items) => {
            let mut shape = vec![Some(items.len() as i64)];
            if let Some(first) = items.first() {
                if let Expr::List(..) = first {
                    shape.extend(literal_shape(first)?);
                } else if literal_number(first).is_none() {
                    return None; // a name may hold a list: the depth is not known
                }
            }
            Some(shape)
        }
        _ => None,
    }
}

/// The dimension names of Vector<f32, 3>, Matrix<f64, n, n>, Tensor<f16, [2, 3]>.
fn declared_dims(args: &[String]) -> Vec<String> {
    let dims: Vec<String> = args.iter().skip(1).cloned().collect();
    if dims.first().map(|d| d.as_str()) == Some("[") {
        dims.into_iter().filter(|d| d != "[" && d != "]").collect()
    } else {
        dims
    }
}

fn declared_shape(base: &str, args: &[String]) -> Shape {
    if args.is_empty() {
        return None;
    }
    let dims = declared_dims(args);
    let rank = match base {
        "Vector" => 1,
        "Matrix" => 2,
        _ => dims.len(),
    };
    if dims.len() != rank {
        return None;
    }
    Some(dims.iter().map(|d| d.parse::<i64>().ok()).collect())
}

/// tensors.check_shape: a value's shape against its declared type.
fn shape_error(base: &str, args: &[String], shape: &[Option<i64>]) -> Option<NunnError> {
    if args.is_empty() {
        return None;
    }
    let dims = declared_dims(args);
    let want_rank = match base {
        "Vector" => 1,
        "Matrix" => 2,
        _ => dims.len(),
    };
    let got = full(shape)?; // messages show the whole shape
    if got.len() != want_rank {
        return Some(NunnError::new(format!("expected a {} with {} dimension(s) but got shape {}",
                                            base, want_rank, shape_text(&got)), 0));
    }
    let mut names: Vec<(&str, i64)> = vec![];
    for (i, (d, actual)) in dims.iter().zip(got.iter()).enumerate() {
        if !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()) {
            if d.parse::<i64>().ok() != Some(*actual) {
                return Some(NunnError::new(format!("expected shape {} but got {}", shape_text(&dims), shape_text(&got)), 0)
                    .hint(format!("dimension {} should be {}, not {}", i, d, actual)));
            }
        } else if d != "_" {
            match names.iter().find(|(n, _)| n == d) {
                Some((_, first)) if first != actual => {
                    return Some(NunnError::new(format!("'{}' must be the same size everywhere, but got {} and {} in shape {}",
                                                        d, first, actual, shape_text(&got)), 0));
                }
                Some(_) => {}
                None => names.push((d.as_str(), *actual)),
            }
        }
    }
    None
}

fn builtin_ty(name: &str) -> Ty {
    match name {
        "π" | "pi" | "τ" | "e" | "∞" => Ty::F64,
        _ => Ty::Builtin(BUILTIN_NAMES.iter().find(|n| **n == name).unwrap()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(src: &str) -> Result<(), String> {
        let prog = crate::parser::parse(src).map_err(|e| e.msg)?;
        check_program(&prog, Path::new(".")).map_err(|e| format!("{}: {}", e.line, e.msg))
    }

    #[test]
    fn units_are_checked_before_running() {
        assert_eq!(check("let x = 5 kg + 3 m"), Err("1: cannot use '+' on mass and length".into()));
        assert_eq!(check("let F: Force = 70 kg * 9.8 m/s²\nprint(F to J)"),
                   Err("2: cannot convert force to energy".into()));
        assert_eq!(check("print(3 + 5 kg)"), Err("1: cannot use '+' on mass and a plain number".into()));
        assert!(check("print(0 + 5 kg, 2 m * 3 m to m²)").is_ok());
    }

    #[test]
    fn declared_types() {
        assert_eq!(check("let xs: list<int> = [1, 2, \"3\"]"),
                   Err("1: item 2 of 'xs' should be int but got text".into()));
        assert_eq!(check("let x: int = 2.5"), Err("1: 'x' should be int but got f64".into()));
        assert!(check("let x: f64 = 2\nvar y: int = 7 / 2").is_ok()); // 7 / 2 may be whole
    }

    #[test]
    fn names_and_changes() {
        assert_eq!(check("let x = 1\nx = 2"), Err("2: 'x' was declared with let, so it cannot change".into()));
        assert_eq!(check("print(totl)\nlet total = 1"), Err("1: 'totl' has not been declared".into()));
        // a function may use names declared after it: it runs only when called
        assert!(check("fn f() { return later }\nlet later = 1\nprint(f())").is_ok());
    }

    #[test]
    fn function_bodies_see_their_arguments() {
        assert_eq!(check("fn add(a, b) { return a + b }\nprint(add(1, none))"),
                   Err("1: '+' needs numbers, but got none".into()));
        assert_eq!(check("fn half(a) { return a / 2 }\nprint(half(4 m) + 3 s)"),
                   Err("2: cannot use '+' on length and time".into()));
        assert!(check("fn fib(n) { if n < 2 { return n }\nreturn fib(n - 1) + fib(n - 2) }\nprint(fib(9))").is_ok());
    }

    #[test]
    fn values_that_change_type_are_not_guessed() {
        assert!(check("var t = 0\nfor m in [1 kg, 2 kg] { t = t + m }\nprint(t + 1 m)").is_ok());
        assert!(check("var x = 5\nx = \"text\"\nprint(x + \"!\")").is_ok());
    }

    #[test]
    fn records() {
        assert_eq!(check("record P { x: f64 }\nlet p = P(1)\nprint(p.y)"), Err("3: P has no field 'y'".into()));
        assert_eq!(check("record P { x: Length }\nlet p = P(3 s)"),
                   Err("2: 'P.x' should be a length but this is time".into()));
    }
}
