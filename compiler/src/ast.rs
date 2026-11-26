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
