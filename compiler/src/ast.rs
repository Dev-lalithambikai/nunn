//! The syntax tree. Every node carries the line it came from, for error messages.

#[derive(Debug, Clone, PartialEq)]
pub struct UnitAtom {
    pub divide: bool,
    pub name: String,
    pub power: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(usize, String),
    Float(usize, f64),
    Str(usize, String),
    Bool(usize, bool),
    None(usize),
    Name(usize, String),
    /// 9.8 m/s²
    Quantity(usize, Box<Expr>, Vec<UnitAtom>),
    /// speed to km/h
    Convert(usize, Box<Expr>, Vec<UnitAtom>),
    List(usize, Vec<Expr>),
    Map(usize, Vec<(Expr, Expr)>),
    Range(usize, Box<Expr>, Box<Expr>),
    Binary(usize, String, Box<Expr>, Box<Expr>),
    Unary(usize, String, Box<Expr>),
    Call(usize, Box<Expr>, Vec<Expr>, Vec<(String, Expr)>),
    Field(usize, Box<Expr>, String),
    Index(usize, Box<Expr>, Box<Expr>),
    /// ∑(i in 1..n) body
    Sum(usize, String, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Contract {
    Memory(usize, Expr),
    Latency(usize, Expr),
    Power(usize, String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub name: String,
    pub ty: String,
    pub default: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Decl { line: usize, name: String, ty: Option<String>, value: Expr, mutable: bool },
    Assign { line: usize, target: Expr, value: Expr },
    Fn { line: usize, name: String, params: Vec<Param>, ret: Option<String>, body: Vec<Stmt> },
    Task { line: usize, name: String, params: Vec<Param>, ret: Option<String>, contracts: Vec<Contract>, body: Vec<Stmt> },
    Record { line: usize, name: String, fields: Vec<Field> },
    Import { line: usize, path: String, alias: String },
    Return { line: usize, value: Option<Expr> },
    Break(usize),
    Continue(usize),
    If { line: usize, cond: Expr, then: Vec<Stmt>, other: Option<Vec<Stmt>> },
    While { line: usize, cond: Expr, body: Vec<Stmt> },
    For { line: usize, var: String, iter: Expr, body: Vec<Stmt> },
    Expr { line: usize, expr: Expr },
}

// ------------------------------------------------------------------ S-expressions
// `ganitc sexpr` prints the tree in this form; selfhost/parser.gn (the parser written
// in Ganit) prints the same form, and tests/compare_selfhost.py compares the two.

fn q(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn opt(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "_".into())
}

fn units(us: &[UnitAtom]) -> String {
    let parts: Vec<String> = us.iter().map(|u| format!("({} {} {})", if u.divide { "/" } else { "*" }, u.name, u.power)).collect();
    format!("({})", parts.join(" "))
}

fn list(xs: &[Expr]) -> String {
    let parts: Vec<String> = xs.iter().map(expr_sexpr).collect();
    format!("({})", parts.join(" "))
}

pub fn expr_sexpr(e: &Expr) -> String {
    match e {
        Expr::Int(l, s) => format!("(int {} {})", l, s),
        Expr::Float(l, f) => format!("(float {} {})", l, crate::lexer::py_float(*f)),
        Expr::Str(l, s) => format!("(str {} {})", l, q(s)),
        Expr::Bool(l, b) => format!("(bool {} {})", l, b),
        Expr::None(l) => format!("(none {})", l),
        Expr::Name(l, s) => format!("(name {} {})", l, s),
        Expr::Quantity(l, v, us) => format!("(qty {} {} {})", l, expr_sexpr(v), units(us)),
        Expr::Convert(l, v, us) => format!("(convert {} {} {})", l, expr_sexpr(v), units(us)),
        Expr::List(l, xs) => format!("(list {} {})", l, list(xs)),
        Expr::Map(l, ps) => {
            let parts: Vec<String> = ps.iter().map(|(k, v)| format!("({} {})", expr_sexpr(k), expr_sexpr(v))).collect();
            format!("(map {} ({}))", l, parts.join(" "))
        }
        Expr::Range(l, a, b) => format!("(range {} {} {})", l, expr_sexpr(a), expr_sexpr(b)),
        Expr::Binary(l, op, a, b) => format!("(bin {} {} {} {})", l, op, expr_sexpr(a), expr_sexpr(b)),
        Expr::Unary(l, op, a) => format!("(un {} {} {})", l, op, expr_sexpr(a)),
        Expr::Call(l, f, args, named) => {
            let ns: Vec<String> = named.iter().map(|(k, v)| format!("({} {})", k, expr_sexpr(v))).collect();
            format!("(call {} {} {} ({}))", l, expr_sexpr(f), list(args), ns.join(" "))
        }
        Expr::Field(l, o, name) => format!("(field {} {} {})", l, expr_sexpr(o), name),
        Expr::Index(l, o, i) => format!("(index {} {} {})", l, expr_sexpr(o), expr_sexpr(i)),
        Expr::Sum(l, v, it, body) => format!("(sum {} {} {} {})", l, v, expr_sexpr(it), expr_sexpr(body)),
    }
}

fn params(ps: &[Param]) -> String {
    let parts: Vec<String> = ps.iter().map(|p| format!("({} {})", p.name, opt(&p.ty))).collect();
    format!("({})", parts.join(" "))
}

fn body(ss: &[Stmt]) -> String {
    let parts: Vec<String> = ss.iter().map(stmt_sexpr).collect();
    format!("({})", parts.join(" "))
}

pub fn stmt_sexpr(s: &Stmt) -> String {
    match s {
        Stmt::Decl { line, name, ty, value, mutable } => {
            format!("(decl {} {} {} {} {})", line, if *mutable { "var" } else { "let" }, name, opt(ty), expr_sexpr(value))
        }
        Stmt::Assign { line, target, value } => format!("(assign {} {} {})", line, expr_sexpr(target), expr_sexpr(value)),
        Stmt::Fn { line, name, params: ps, ret, body: b } => {
            format!("(fn {} {} {} {} {})", line, name, params(ps), opt(ret), body(b))
        }
        Stmt::Task { line, name, params: ps, ret, contracts, body: b } => {
            let cs: Vec<String> = contracts.iter().map(|c| match c {
                Contract::Memory(l, e) => format!("(memory {} {})", l, expr_sexpr(e)),
                Contract::Latency(l, e) => format!("(latency {} {})", l, expr_sexpr(e)),
                Contract::Power(l, m) => format!("(power {} {})", l, m),
            }).collect();
            format!("(task {} {} {} {} ({}) {})", line, name, params(ps), opt(ret), cs.join(" "), body(b))
        }
        Stmt::Record { line, name, fields } => {
            let fs: Vec<String> = fields.iter().map(|f| {
                format!("({} {} {})", f.name, f.ty, f.default.as_ref().map(expr_sexpr).unwrap_or_else(|| "_".into()))
            }).collect();
            format!("(record {} {} ({}))", line, name, fs.join(" "))
        }
        Stmt::Import { line, path, alias } => format!("(import {} {} {})", line, path, alias),
        Stmt::Return { line, value } => {
            format!("(return {} {})", line, value.as_ref().map(expr_sexpr).unwrap_or_else(|| "_".into()))
        }
        Stmt::Break(l) => format!("(break {})", l),
        Stmt::Continue(l) => format!("(continue {})", l),
        Stmt::If { line, cond, then, other } => {
            format!("(if {} {} {} {})", line, expr_sexpr(cond), body(then), other.as_ref().map(|o| body(o)).unwrap_or_else(|| "_".into()))
        }
        Stmt::While { line, cond, body: b } => format!("(while {} {} {})", line, expr_sexpr(cond), body(b)),
        Stmt::For { line, var, iter, body: b } => format!("(for {} {} {} {})", line, var, expr_sexpr(iter), body(b)),
        Stmt::Expr { line, expr } => format!("(expr {} {})", line, expr_sexpr(expr)),
    }
}
