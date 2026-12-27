//! Tokens -> syntax tree. Follows docs/grammar.md and mirrors interpreter/nunn.py's
//! Parser rule for rule, so both accept the same programs and report the same errors.

use crate::ast::*;
use crate::error::{NunnError, Result};
use crate::habits::habit;
use crate::lexer::{Kind, Tok};
use crate::similar::closest;
use crate::units::UNIT_NAMES;

const SCALAR_TYPES: &[&str] = &["bool", "f32", "f64", "int", "list", "map", "text"];
const TENSOR_TYPES: &[&str] = &["Tensor", "Matrix", "Vector"];
/// Type names from other languages, so the error can say what Nunn calls them.
const TYPE_ALIASES: &[(&str, &str)] = &[
    ("array", "list"), ("boolean", "bool"), ("dict", "map"), ("double", "f64"), ("float", "f64"),
    ("float32", "f32"), ("float64", "f64"), ("hashmap", "map"), ("i32", "int"), ("i64", "int"),
    ("integer", "int"), ("number", "f64"), ("str", "text"), ("string", "text"), ("vec", "list"),
];

pub struct Parser {
    t: Vec<Tok>,
    p: usize,
    /// How deep we are in loops and functions, so break and return are checked.
    loops: usize,
    fns: usize,
    /// How deeply the code being read is nested (MAX_NEST).
    nest: usize,
    /// Names this program gives to things.
    names: std::collections::HashSet<String>,
    /// The first word that looks like another language's (primary).
    foreign: Option<(String, usize)>,
}

/// How deeply code may be nested: brackets, blocks, operators in a chain, calls and fields
/// in a chain. Deeper is a mistake, so no program can exhaust a parser's or an evaluator's
/// stack; interpreter/nunn.py and selfhost/parser.nn count the same places.
pub const MAX_NEST: usize = 256;
/// What a call to these gives is all they do.
const ONLY_A_RESULT: &[&str] = &["sqrt", "sin", "cos", "tan", "log", "exp", "abs", "floor", "ceil", "round", "sum", "mean",
                                 "min", "max", "norm"];

impl Parser {
    pub fn new(toks: Vec<Tok>) -> Self {
        Parser { t: toks, p: 0, loops: 0, fns: 0, nest: 0, names: Default::default(), foreign: None }
    }

    // ------------------------------------------------------------ token helpers
    fn peek(&self) -> &Tok {
        &self.t[self.p.min(self.t.len() - 1)]
    }
    fn peek_at(&self, k: usize) -> &Tok {
        &self.t[(self.p + k).min(self.t.len() - 1)]
    }
    fn next(&mut self) -> Tok {
        let tok = self.peek().clone();
        self.p += 1;
        tok
    }
    /// A keyword or symbol with this text.
    fn at(&self, val: &str) -> bool {
        matches!(&self.peek().kind, Kind::Op(s) | Kind::Kw(s) if s == val)
    }
    fn op_in(&self, vals: &[&str]) -> bool {
        matches!(&self.peek().kind, Kind::Op(s) if vals.contains(&s.as_str()))
    }
    fn expect(&mut self, val: &str, hint: Option<&str>) -> Result<Tok> {
        self.expect_in(val, hint, val, None)
    }
    /// The next token, which must be val. `place` names the place in interpreter/habits.txt;
    /// `opened` is the token of the bracket this may be missing the end of.
    fn expect_in(&mut self, val: &str, hint: Option<&str>, place: &str, opened: Option<&Tok>) -> Result<Tok> {
        if !self.at(val) {
            let tok = self.peek();
            let word = tok.text();
            let known = match tok.kind {
                Kind::Id(_) if self.is_foreign(tok) => habit(&word),
                Kind::Op(_) | Kind::Kw(_) => habit(&format!("{} {}", place, word)),
                _ => None,
            };
            let mut hint = hint.map(String::from);
            if let Some(h) = known {
                hint = Some(h.into());
            } else if let Some(o) = opened.filter(|_| tok.nl) {
                let close = format!("close the {} from line {}", o.text(), o.line);
                hint = Some(hint.filter(|_| val == ",").map(|h| format!("{}, or {}", h, close)).unwrap_or(close));
            }
            return Err(NunnError::new(format!("expected '{}' but found {}", val, tok.found()), tok.line).maybe_hint(hint));
        }
        Ok(self.next())
    }
    /// A word from another language that this program does not use as a name of its own.
    fn is_foreign(&self, tok: &Tok) -> bool {
        matches!(&tok.kind, Kind::Id(s) if habit(s).is_some() && !self.names.contains(s))
    }
    fn ident(&mut self, what: &str) -> Result<String> {
        let tok = self.peek();
        match &tok.kind {
            Kind::Id(s) => {
                let s = s.clone();
                self.p += 1;
                self.names.insert(s.clone());
                Ok(s)
            }
            _ => Err(NunnError::new(format!("expected {} but found {}", what, tok.found()), tok.line)),
        }
    }
    /// One level deeper; more than MAX_NEST levels is a mistake.
    fn deeper(&mut self, line: usize) -> Result<()> {
        self.nest += 1;
        if self.nest > MAX_NEST {
            return Err(NunnError::new(format!("this is nested too deeply (more than {} levels)", MAX_NEST), line)
                .hint("split it into smaller pieces, e.g. with let"));
        }
        Ok(())
    }
    fn is_id(&self, tok: &Tok, val: &str) -> bool {
        matches!(&tok.kind, Kind::Id(s) if s == val)
    }

    // ------------------------------------------------------------ statements
    pub fn program(&mut self) -> Result<Vec<Stmt>> {
        let mut body = Vec::new();
        while self.peek().kind != Kind::Eof {
            match self.statement() {
                Ok(s) => body.push(s),
                // `def add(a, b):` is the mistake, not the : it ends with
                Err(e) => return Err(match &self.foreign {
                    Some((w, line)) => NunnError::new(format!("Nunn has no '{}'", w), *line).maybe_hint(habit(w).map(String::from)),
                    None => e,
                }),
            }
        }
        Ok(body)
    }

    fn block(&mut self) -> Result<Vec<Stmt>> {
        let line = self.expect("{", Some("blocks of code go inside { }"))?.line;
        self.deeper(line)?;
        let mut body = Vec::new();
        while !self.at("}") {
            if self.peek().kind == Kind::Eof {
                return Err(NunnError::new("a block was opened with { but never closed", line)
                    .hint("add a closing }"));
            }
            body.push(self.statement()?);
        }
        self.next();
        self.nest -= 1;
        Ok(body)
    }

    /// int, f64, Length, Point, list<f64>, map<text, int>, Matrix<f64, n, n>
    fn parse_type(&mut self) -> Result<String> {
        let line = self.peek().line;
        let name = self.ident("a type")?;
        let first = name.chars().next().unwrap();
        if first.is_lowercase() && !SCALAR_TYPES.contains(&name.as_str()) {
            let alias = TYPE_ALIASES.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
            let suggestion = alias.or_else(|| {
                let mut all: Vec<&str> = SCALAR_TYPES.to_vec();
                all.extend(TYPE_ALIASES.iter().map(|(k, _)| *k));
                closest(&name, &all, 0.5)
                    .map(|c| TYPE_ALIASES.iter().find(|(k, _)| *k == c).map(|(_, v)| *v).unwrap_or(c))
            });
            let hint = match suggestion {
                _ if self.at(".") => "a record of another file is written by its own name: Account, not bank.Account".into(),
                Some(s) => format!("did you mean '{}'?", s),
                None => "types are int, f64, f32, text, bool, list, map, a kind like Length, or a record name".into(),
            };
            return Err(NunnError::new(format!("unknown type '{}'", name), line).hint(hint));
        }
        if !self.at("<") {
            return Ok(name);
        }
        if name == "list" || name == "map" {
            let lt = self.next().line;
            self.deeper(lt)?;
            let mut args = vec![self.parse_type()?];
            while self.at(",") {
                self.next();
                args.push(self.parse_type()?);
            }
            let example = if name == "list" { "list<f64>" } else { "map<text, int>" };
            self.expect(">", Some(&format!("close the type with >, e.g. {}", example)))?;
            self.nest -= 1;
            let want = if name == "list" { 1 } else { 2 };
            if args.len() != want {
                return Err(NunnError::new(
                    format!("{} takes {} type{} inside < >, not {}", name, want, if want > 1 { "s" } else { "" }, args.len()),
                    line,
                )
                .hint("e.g. list<f64> or map<text, int>"));
            }
            return Ok(format!("{}<{}>", name, args.join(",")));
        }
        if !TENSOR_TYPES.contains(&name.as_str()) {
            return Err(NunnError::new(format!("the type {} does not take anything inside < >", name), line)
                .hint("only list, map, Vector, Matrix and Tensor do"));
        }
        let (mut depth, mut args) = (0i32, Vec::new());
        loop {
            let tok = self.next();
            match &tok.kind {
                Kind::Op(s) if s == "<" => depth += 1,
                Kind::Op(s) if s == ">" => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Kind::Eof => return Err(NunnError::new("type is missing its closing >", tok.line)),
                Kind::Op(s) if s == "," => {}
                _ => args.push(tok.text()),
            }
        }
        Ok(if args.is_empty() { name } else { format!("{}<{}>", name, args.join(",")) })
    }

    /// One statement. What follows a statement on its line must be another one: `let c = 2 π`
    /// would otherwise be c = 2 and a π that nobody asked for.
    fn statement(&mut self) -> Result<Stmt> {
        let tok = self.peek().clone();
        let after = self.p > 0 && !matches!(&self.t[self.p - 1].kind, Kind::Op(s) if s == "{");
        let st = self.one_statement()?;
        if let (Stmt::Expr { expr, .. }, true, false) = (&st, after, tok.nl) {
            let only_a_result = match expr {
                Expr::Call(_, f, ..) => matches!(&**f, Expr::Name(_, n) if ONLY_A_RESULT.contains(&n.as_str())),
                _ => true,
            };
            if only_a_result {
                return Err(NunnError::new(format!("{} does not belong to what comes before it on this line", tok.found()), tok.line)
                    .hint("to multiply, write *, e.g. 2 * π; a new statement goes on its own line"));
            }
        }
        Ok(st)
    }

    fn one_statement(&mut self) -> Result<Stmt> {
        let line = self.peek().line;
        if self.at("record") {
            return self.record_decl();
        }
        if self.at("import") {
            self.next();
            let mut parts = vec![self.ident("a module name")?];
            while self.at(".") && !self.peek().nl {
                self.next();
                parts.push(self.ident("a module name after '.'")?);
            }
            let mut alias = parts.last().unwrap().clone();
            if self.is_id(self.peek(), "as") && !self.peek().nl {
                self.next();
                alias = self.ident("a short name for the module")?;
            }
            return Ok(Stmt::Import { line, path: parts.join("."), alias });
        }
        if self.at("let") || self.at("var") {
            let mutable = self.next().text() == "var";
            let name = self.ident("a variable name")?;
            let mut ty = None;
            if self.at(":") {
                self.next();
                ty = Some(self.parse_type()?);
            }
            let mut hint = format!("give {} a value, e.g. let {} = 0", name, name);
            if let (Some(h), Kind::Id(_)) = (habit(&name), &self.peek().kind) {
                hint = h.into(); // let mut x = 5
            }
            self.expect_in("=", Some(&hint), "let", None)?;
            let value = self.expr()?;
            return Ok(Stmt::Decl { line, name, ty, value, mutable });
        }
        if self.at("fn") || self.at("task") {
            let is_task = self.next().text() == "task";
            let name = self.ident(if is_task { "a task name" } else { "a function name" })?;
            self.expect("(", None)?;
            let mut params = Vec::new();
            while !self.at(")") {
                let pline = self.peek().line;
                let pname = self.ident("a parameter name")?;
                if params.iter().any(|p: &Param| p.name == pname) {
                    return Err(NunnError::new(format!("parameter '{}' appears twice in {}()", pname, name), pline));
                }
                let mut ty = None;
                if self.at(":") {
                    self.next();
                    ty = Some(self.parse_type()?);
                }
                params.push(Param { name: pname, ty });
                if !self.at(")") {
                    self.expect_in(",", Some("separate parameters with commas"), "params", None)?;
                }
            }
            self.next();
            let mut ret = None;
            if self.at("->") {
                self.next();
                ret = Some(self.parse_type()?);
            }
            let contracts = if is_task { self.contracts()? } else { Vec::new() };
            // break inside a function never leaves the caller's loop
            let loops = std::mem::replace(&mut self.loops, 0);
            self.fns += 1;
            let body = self.block()?;
            self.loops = loops;
            self.fns -= 1;
            if !is_task {
                return Ok(Stmt::Fn { line, name, params, ret, body });
            }
            return Ok(Stmt::Task { line, name, params, ret, contracts, body });
        }
        if self.at("return") {
            if self.fns == 0 {
                return Err(NunnError::new("'return' can only be used inside a function", line)
                    .hint("return gives back the result of a fn or task"));
            }
            self.next();
            if self.at("}") {
                return Ok(Stmt::Return { line, value: None });
            }
            return Ok(Stmt::Return { line, value: Some(self.expr()?) });
        }
        if self.at("break") || self.at("continue") {
            let is_break = self.at("break");
            self.next();
            if self.loops == 0 {
                let word = if is_break { "break" } else { "continue" };
                return Err(NunnError::new(format!("'{}' can only be used inside a loop", word), line).hint(
                    if self.fns == 0 {
                        "use it inside a while or for loop"
                    } else {
                        "a function cannot stop the loop that called it; return a value and test it there"
                    },
                ));
            }
            return Ok(if is_break { Stmt::Break(line) } else { Stmt::Continue(line) });
        }
        if self.at("if") {
            return self.if_stmt();
        }
        if self.at("while") {
            self.next();
            let cond = self.expr()?;
            let body = self.loop_body()?;
            return Ok(Stmt::While { line, cond, body });
        }
        if self.at("for") {
            self.next();
            let var = self.ident("a loop variable")?;
            self.expect("in", Some("write: for item in list { ... }"))?;
            let iter = self.expr()?;
            let body = self.loop_body()?;
            return Ok(Stmt::For { line, var, iter, body });
        }
        let e = self.expr()?;
        if self.at("=") {
            self.next();
            if !matches!(e, Expr::Name(..) | Expr::Index(..) | Expr::Field(..)) {
                return Err(NunnError::new("you can only assign to a variable or a list item", line));
            }
            let value = self.expr()?;
            return Ok(Stmt::Assign { line, target: e, value });
        }
        Ok(Stmt::Expr { line, expr: e })
    }

    fn loop_body(&mut self) -> Result<Vec<Stmt>> {
        self.loops += 1;
        let body = self.block();
        self.loops -= 1;
        body
    }

    fn record_decl(&mut self) -> Result<Stmt> {
        let line = self.next().line;
        let name = self.ident("a record name")?;
        self.expect("{", Some("list the fields inside { }"))?;
        let mut fields: Vec<Field> = Vec::new();
        while !self.at("}") {
            if self.peek().kind == Kind::Eof {
                return Err(NunnError::new(format!("record {} was opened with {{ but never closed", name), line)
                    .hint("add a closing }"));
            }
            let fline = self.peek().line;
            let fname = self.ident("a field name")?;
            if fields.iter().any(|f| f.name == fname) {
                return Err(NunnError::new(format!("field '{}' appears twice in record {}", fname, name), fline));
            }
            self.expect(":", Some(&format!("give the field a type, e.g. {}: f64", fname)))?;
            let ty = self.parse_type()?;
            let mut default = None;
            if self.at("=") {
                self.next();
                default = Some(self.expr()?);
            }
            fields.push(Field { name: fname, ty, default });
            if self.at(",") {
                self.next();
            }
        }
        self.next();
        Ok(Stmt::Record { line, name, fields })
    }

    /// memory <= 2 MB      latency < 200 ms      power eco
    fn contracts(&mut self) -> Result<Vec<Contract>> {
        let mut out: Vec<Contract> = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        while !self.at("{") {
            let tok = self.peek().clone();
            let word = match &tok.kind {
                Kind::Id(s) if s == "memory" || s == "latency" || s == "power" => s.clone(),
                _ => {
                    return Err(NunnError::new(
                        format!("expected a contract (memory, latency or power) or '{{' but found {}", tok.found()),
                        tok.line,
                    )
                    .hint("e.g. memory <= 1 MB, latency < 200 ms, power eco"))
                }
            };
            self.next();
            if seen.contains(&word) {
                return Err(NunnError::new(format!("'{}' is given twice for this task", word), tok.line));
            }
            seen.push(word.clone());
            if word == "power" {
                let mode = self.ident("a power mode")?;
                if !["eco", "balanced", "max"].contains(&mode.as_str()) {
                    return Err(NunnError::new(format!("unknown power mode '{}'", mode), tok.line)
                        .hint("use eco, balanced or max"));
                }
                out.push(Contract::Power(tok.line, mode));
            } else {
                if !(self.at("<=") || self.at("<")) {
                    let hint = if word == "memory" { "e.g. memory <= 1 MB" } else { "e.g. latency < 200 ms" };
                    return Err(NunnError::new(format!("write the limit as {} <= amount", word), tok.line).hint(hint));
                }
                self.next();
                let limit = self.add()?;
                out.push(if word == "memory" { Contract::Memory(tok.line, limit) } else { Contract::Latency(tok.line, limit) });
            }
        }
        Ok(out)
    }

    fn if_stmt(&mut self) -> Result<Stmt> {
        let line = self.next().line;
        let cond = self.expr()?;
        let then = self.block()?;
        let mut other = None;
        if self.at("else") {
            self.next();
            other = Some(if self.at("if") {
                let l = self.peek().line;
                self.deeper(l)?;
                let s = self.if_stmt()?;
                self.nest -= 1;
                vec![s]
            } else {
                self.block()?
            });
        }
        Ok(Stmt::If { line, cond, then, other })
    }

    // ------------------------------------------------------------ expressions
    pub fn expr(&mut self) -> Result<Expr> {
        let line = self.peek().line;
        self.deeper(line)?;
        let e = self.or()?;
        self.nest -= 1;
        Ok(e)
    }

    fn or(&mut self) -> Result<Expr> {
        let mut e = self.and()?;
        let nest = self.nest;
        while self.at("or") {
            let line = self.next().line;
            self.deeper(line)?;
            e = Expr::Binary(line, "or".into(), Box::new(e), Box::new(self.and()?));
        }
        self.nest = nest;
        Ok(e)
    }

    fn and(&mut self) -> Result<Expr> {
        let mut e = self.not()?;
        let nest = self.nest;
        while self.at("and") {
            let line = self.next().line;
            self.deeper(line)?;
            e = Expr::Binary(line, "and".into(), Box::new(e), Box::new(self.not()?));
        }
        self.nest = nest;
        Ok(e)
    }

    fn not(&mut self) -> Result<Expr> {
        if self.at("not") {
            let line = self.next().line;
            self.deeper(line)?;
            let e = Expr::Unary(line, "not".into(), Box::new(self.not()?));
            self.nest -= 1;
            return Ok(e);
        }
        self.cmp()
    }

    fn cmp(&mut self) -> Result<Expr> {
        let mut e = self.range()?;
        let nest = self.nest;
        while self.op_in(&["==", "!=", "<", "<=", ">", ">="]) {
            let tok = self.next();
            self.deeper(tok.line)?;
            e = Expr::Binary(tok.line, tok.text(), Box::new(e), Box::new(self.range()?));
        }
        self.nest = nest;
        Ok(e)
    }

    fn range(&mut self) -> Result<Expr> {
        let mut e = self.add()?;
        if self.at("..") {
            let line = self.next().line;
            e = Expr::Range(line, Box::new(e), Box::new(self.add()?));
        }
        let tok = self.peek().clone();
        if self.is_id(&tok, "to") && !tok.nl {
            self.next();
            if !self.is_unit(self.peek()) {
                return Err(NunnError::new(format!("{} is not a unit I know", self.peek().found()), tok.line)
                    .hint("e.g. distance to km, speed to km/h"));
            }
            let units = self.unit_atoms()?;
            e = Expr::Convert(tok.line, Box::new(e), units);
        }
        Ok(e)
    }

    fn is_unit(&self, tok: &Tok) -> bool {
        matches!(&tok.kind, Kind::Id(s) if UNIT_NAMES.contains(&s.as_str()))
    }

    /// 5 kg, 9.8 m/s², 3 km/h, 4 GB
    fn unit_atoms(&mut self) -> Result<Vec<UnitAtom>> {
        let (mut atoms, mut divide) = (Vec::new(), false);
        loop {
            let name = self.next().text();
            let mut power = 1i64;
            if self.at("²") || self.at("³") {
                power = if self.next().text() == "²" { 2 } else { 3 };
            } else if self.at("^") {
                let minus = matches!(&self.peek_at(1).kind, Kind::Op(s) if s == "-");
                if matches!(self.peek_at(1 + minus as usize).kind, Kind::Int(_) | Kind::Float(_)) {
                    self.next();
                    if minus {
                        self.next();
                    }
                    let tok = self.next();
                    let Kind::Int(s) = &tok.kind else {
                        return Err(NunnError::new("the power of a unit must be a whole number", tok.line)
                            .hint("e.g. 5 m^2 or 3 s^-1"));
                    };
                    power = s.parse().unwrap_or(i64::MAX);
                    if minus {
                        power = -power;
                    }
                }
            }
            atoms.push(UnitAtom { divide, name, power });
            let nxt = self.peek().clone();
            if matches!(&nxt.kind, Kind::Op(s) if s == "/" || s == "*" || s == "·")
                && !nxt.nl
                && self.is_unit(self.peek_at(1))
                // 5 m * min(a, b): the function, not minutes
                && !(self.peek_at(2).kind == Kind::Op("(".into()) && !self.peek_at(2).nl)
            {
                divide = self.next().text() == "/";
                continue;
            }
            return Ok(atoms);
        }
    }

    fn add(&mut self) -> Result<Expr> {
        let mut e = self.mul()?;
        let nest = self.nest;
        while self.op_in(&["+", "-"]) && !self.peek().nl {
            let tok = self.next();
            self.deeper(tok.line)?;
            e = Expr::Binary(tok.line, tok.text(), Box::new(e), Box::new(self.mul()?));
        }
        self.nest = nest;
        Ok(e)
    }

    fn mul(&mut self) -> Result<Expr> {
        let mut e = self.unary()?;
        let nest = self.nest;
        while self.op_in(&["*", "/", "%", "·"]) {
            let tok = self.next();
            self.deeper(tok.line)?;
            e = Expr::Binary(tok.line, tok.text(), Box::new(e), Box::new(self.unary()?));
        }
        self.nest = nest;
        Ok(e)
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.at("-") {
            let line = self.next().line;
            self.deeper(line)?;
            let e = Expr::Unary(line, "-".into(), Box::new(self.unary()?));
            self.nest -= 1;
            return Ok(e);
        }
        if self.at("√") {
            let line = self.next().line;
            self.deeper(line)?;
            let arg = self.unary()?;
            self.nest -= 1;
            return Ok(Expr::Call(line, Box::new(Expr::Name(line, "sqrt".into())), vec![arg], vec![]));
        }
        self.power()
    }

    fn power(&mut self) -> Result<Expr> {
        let e = self.postfix()?;
        if self.at("^") {
            let line = self.next().line;
            self.deeper(line)?;
            let e = Expr::Binary(line, "^".into(), Box::new(e), Box::new(self.unary()?));
            self.nest -= 1;
            return Ok(e);
        }
        Ok(e)
    }

    fn postfix(&mut self) -> Result<Expr> {
        let mut e = self.primary()?;
        let nest = self.nest;
        loop {
            let tok = self.peek().clone();
            if (self.at("(") || self.at(".") || self.at("[")) && !tok.nl || self.at("²") || self.at("³") {
                self.deeper(tok.line)?;
            }
            if self.at("(") && !tok.nl {
                self.next();
                let (mut args, mut named): (Vec<Expr>, Vec<(String, Expr)>) = (vec![], vec![]);
                while !self.at(")") {
                    let is_named = matches!(self.peek().kind, Kind::Id(_))
                        && matches!(&self.peek_at(1).kind, Kind::Op(s) if s == ":");
                    if is_named {
                        let aline = self.peek().line;
                        let key = self.next().text();
                        self.next();
                        if named.iter().any(|(k, _)| *k == key) {
                            return Err(NunnError::new(format!("'{}' is given twice", key), aline));
                        }
                        let v = self.expr()?;
                        named.push((key, v));
                    } else {
                        if !named.is_empty() {
                            return Err(NunnError::new("positional values must come before named ones", self.peek().line)
                                .hint("e.g. Point(1, y: 2)"));
                        }
                        args.push(self.expr()?);
                    }
                    if !self.at(")") {
                        self.expect_in(",", Some("separate arguments with commas"), "call", Some(&tok))?;
                    }
                }
                self.next();
                e = Expr::Call(tok.line, Box::new(e), args, named);
            } else if self.at(".") && !tok.nl {
                self.next();
                let name = self.ident("a field name after '.'")?;
                e = Expr::Field(tok.line, Box::new(e), name);
            } else if self.at("[") && !tok.nl {
                self.next();
                let idx = self.expr()?;
                self.expect_in("]", None, "[", Some(&tok))?;
                e = Expr::Index(tok.line, Box::new(e), Box::new(idx));
            } else if self.at("²") || self.at("³") {
                self.next();
                let p = if tok.text() == "²" { "2" } else { "3" };
                e = Expr::Binary(tok.line, "^".into(), Box::new(e), Box::new(Expr::Int(tok.line, p.into())));
            } else {
                self.nest = nest;
                return Ok(e);
            }
        }
    }

    fn primary(&mut self) -> Result<Expr> {
        let tok = self.next();
        let line = tok.line;
        match &tok.kind {
            Kind::Int(_) | Kind::Float(_) => {
                let num = match &tok.kind {
                    Kind::Int(s) => Expr::Int(line, s.clone()),
                    Kind::Float(f) => Expr::Float(line, *f),
                    _ => unreachable!(),
                };
                if self.is_unit(self.peek()) && !self.peek().nl {
                    let units = self.unit_atoms()?;
                    return Ok(Expr::Quantity(line, Box::new(num), units));
                }
                return Ok(num);
            }
            Kind::Str(s) => return Ok(Expr::Str(line, s.clone())),
            Kind::Id(s) => {
                // `def add`, `elif x`, `loop {`: a word, then something on the same line
                let nxt = self.peek();
                let follows = match &nxt.kind {
                    Kind::Op(o) => o == "{" || o == "(" && s == "elif",
                    Kind::Eof => false,
                    _ => true,
                };
                if self.foreign.is_none() && follows && !nxt.nl && self.is_foreign(&tok) {
                    self.foreign = Some((s.clone(), line));
                }
                return Ok(Expr::Name(line, s.clone()));
            }
            _ => {}
        }
        match tok.text().as_str() {
            "true" if matches!(tok.kind, Kind::Kw(_)) => Ok(Expr::Bool(line, true)),
            "false" if matches!(tok.kind, Kind::Kw(_)) => Ok(Expr::Bool(line, false)),
            "none" if matches!(tok.kind, Kind::Kw(_)) => Ok(Expr::None(line)),
            "(" if matches!(tok.kind, Kind::Op(_)) => {
                let e = self.expr()?;
                self.expect_in(")", Some("every ( needs a matching )"), "(", Some(&tok))?;
                Ok(e)
            }
            "[" if matches!(tok.kind, Kind::Op(_)) => {
                let mut items = Vec::new();
                while !self.at("]") {
                    items.push(self.expr()?);
                    if !self.at("]") {
                        self.expect_in(",", Some("separate list items with commas"), "list", Some(&tok))?;
                    }
                }
                self.next();
                Ok(Expr::List(line, items))
            }
            "{" if matches!(tok.kind, Kind::Op(_)) => {
                let mut pairs = Vec::new();
                while !self.at("}") {
                    let key = self.expr()?;
                    self.expect(":", Some("write map entries as key: value, e.g. {\"a\": 1}"))?;
                    let value = self.expr()?;
                    pairs.push((key, value));
                    if !self.at("}") {
                        self.expect_in(",", Some("separate map entries with commas"), "map", Some(&tok))?;
                    }
                }
                self.next();
                Ok(Expr::Map(line, pairs))
            }
            "∑" if matches!(tok.kind, Kind::Op(_)) => {
                self.expect("(", None)?;
                let var = self.ident("a name")?;
                self.expect("in", None)?;
                let iter = self.expr()?;
                self.expect(")", None)?;
                self.deeper(line)?;
                let body = self.unary()?;
                self.nest -= 1;
                Ok(Expr::Sum(line, var, Box::new(iter), Box::new(body)))
            }
            word => {
                let mut before = if self.p > 1 { self.t[self.p - 2].text() } else { String::new() };
                if word == "," && !["(", "[", "{", ","].contains(&before.as_str()) {
                    before = "return".into();
                }
                if word == ":" && self.at(":") {
                    before = ":".into();
                }
                if word == "+" && tok.nl {
                    before = "line".into();
                }
                Err(NunnError::new(format!("expected a value but found {}", tok.found()), line)
                    .maybe_hint(habit(&format!("{} {}", before, word)).map(String::from)))
            }
        }
    }
}

pub fn parse(src: &str) -> Result<Vec<Stmt>> {
    Parser::new(crate::lexer::lex(src)?).program()
}

/// The program of the module with this number (1, 2, ...): its lines say so.
pub fn parse_module(src: &str, number: usize) -> Result<Vec<Stmt>> {
    Parser::new(crate::lexer::lex_after(src, number * crate::error::MODULE_LINES)?).program()
}
