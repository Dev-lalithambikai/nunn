//! What the checker knows about a value before the program runs, and the
//! dimension arithmetic behind units. Mirrors interpreter/units.py.

use crate::ast::{Expr, UnitAtom};
use crate::units::{KINDS, UNIT_DIMS, UNIT_NAMES};
use std::rc::Rc;

pub type Dims = [i32; 8];
/// Each size of a tensor, None where it depends on the run.
pub type Shape = Option<Vec<Option<i64>>>;
pub const ZERO: Dims = [0; 8];
const DIM_NAMES: [&str; 8] = ["m", "kg", "s", "A", "K", "mol", "cd", "B"];
pub const TIME: Dims = [0, 0, 1, 0, 0, 0, 0, 0];
pub const DATA: Dims = [0, 0, 0, 0, 0, 0, 0, 1];

/// A record type: its name and fields (name, declared type, type of the default).
#[derive(Debug)]
pub struct RecInfo {
    pub name: String,
    pub fields: Vec<(String, String, Option<Ty>)>,
}

#[derive(Debug)]
pub struct FnInfo {
    pub name: String,
    pub params: Vec<(String, Option<String>)>,
    pub ret: Option<String>,
    pub body: Vec<crate::ast::Stmt>,
    /// the number of the scope it was defined in: a call re-checks its body only while that
    /// scope is still there
    pub scope: usize,
}

#[derive(Debug)]
pub struct ModInfo {
    pub name: String,
    /// Every top-level name in the module, in order, with its type.
    pub vars: Vec<(String, Ty)>,
}

/// The type of a value as far as the checker can tell. `Unknown` means "could be
/// anything": no error is ever reported about an Unknown value.
#[derive(Debug, Clone)]
pub enum Ty {
    Unknown,
    Int,
    F64,
    /// int or f64 (e.g. 7 / 2, or a value declared f64 that may hold an int)
    Num,
    Bool,
    Text,
    None,
    Qty(Dims),
    List(Box<Ty>),
    Map(Box<Ty>, Box<Ty>),
    /// A tensor and its shape, as far as it is known (None: not even the rank).
    Tensor(Shape),
    Image,
    Audio,
    Store,
    Rec(Rc<RecInfo>),
    RecType(Rc<RecInfo>),
    Fn(Rc<FnInfo>),
    /// A built-in function, by name. push, remove and add are special in the interpreter.
    Builtin(&'static str),
    Module(Rc<ModInfo>),
}

impl PartialEq for Ty {
    fn eq(&self, o: &Ty) -> bool {
        use Ty::*;
        match (self, o) {
            (Qty(a), Qty(b)) => a == b,
            (List(a), List(b)) => a == b,
            (Map(a, b), Map(c, d)) => a == c && b == d,
            (Rec(a), Rec(b)) | (RecType(a), RecType(b)) => Rc::ptr_eq(a, b),
            (Fn(a), Fn(b)) => Rc::ptr_eq(a, b),
            (Module(a), Module(b)) => Rc::ptr_eq(a, b),
            (Builtin(a), Builtin(b)) => a == b,
            (Tensor(a), Tensor(b)) => a == b,
            _ => std::mem::discriminant(self) == std::mem::discriminant(o),
        }
    }
}

impl Ty {
    pub fn is_num(&self) -> bool {
        matches!(self, Ty::Int | Ty::F64 | Ty::Num)
    }
    pub fn is_tensor(&self) -> bool {
        matches!(self, Ty::Tensor(_))
    }
    pub fn known(&self) -> bool {
        !matches!(self, Ty::Unknown)
    }

    /// The interpreter's type_name(), or None when it depends on the run.
    pub fn name(&self) -> Option<String> {
        Some(match self {
            Ty::Unknown | Ty::Num => return None,
            Ty::Int => "int".into(),
            Ty::F64 => "f64".into(),
            Ty::Bool => "bool".into(),
            Ty::Text => "text".into(),
            Ty::None => "none".into(),
            Ty::Qty(d) => describe(d),
            Ty::List(_) => "list".into(),
            Ty::Map(..) => "map".into(),
            Ty::Tensor(_) => "tensor".into(),
            Ty::Image => "image".into(),
            Ty::Audio => "audio".into(),
            Ty::Store => "store".into(),
            Ty::Rec(r) => r.name.clone(),
            Ty::RecType(_) => "record type".into(),
            Ty::Module(_) => "module".into(),
            // push, remove and add are stored as text by the interpreter
            Ty::Builtin("push" | "remove" | "add") => "text".into(),
            Ty::Fn(_) | Ty::Builtin(_) => "fn".into(),
        })
    }
}

/// The type a value can have after two different paths (an if and its else,
/// one loop pass and the next).
pub fn join(a: &Ty, b: &Ty) -> Ty {
    if a == b {
        return a.clone();
    }
    match (a, b) {
        (x, y) if x.is_num() && y.is_num() => Ty::Num,
        (Ty::List(x), Ty::List(y)) => Ty::List(Box::new(join(x, y))),
        (Ty::Map(k1, v1), Ty::Map(k2, v2)) => Ty::Map(Box::new(join(k1, k2)), Box::new(join(v1, v2))),
        (Ty::Rec(x), Ty::Rec(y)) if x.name == y.name => a.clone(),
        (Ty::Tensor(_), Ty::Tensor(_)) => Ty::Tensor(None),
        _ => Ty::Unknown,
    }
}

pub fn dmul(a: &Dims, b: &Dims) -> Dims {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn ddiv(a: &Dims, b: &Dims) -> Dims {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn dpow(a: &Dims, n: i32) -> Dims {
    std::array::from_fn(|i| a[i] * n)
}

/// A quantity's type, or a plain number when all units cancelled.
pub fn qty(d: Dims) -> Ty {
    if d == ZERO {
        Ty::Num
    } else {
        Ty::Qty(d)
    }
}

pub fn kind_dims(name: &str) -> Option<Dims> {
    KINDS.iter().find(|(k, _)| *k == name).map(|(_, d)| *d)
}

pub fn unit_dims(name: &str) -> Dims {
    UNIT_NAMES.iter().position(|u| *u == name).map(|i| UNIT_DIMS[i]).unwrap_or(ZERO)
}

/// Dimensions and label of a unit expression like km/h or m/s², as parse_unit_atoms.
pub fn unit_expr(atoms: &[UnitAtom]) -> (Dims, String) {
    let (mut dims, mut label) = (ZERO, String::new());
    for a in atoms {
        let d = dpow(&unit_dims(&a.name), a.power as i32);
        dims = if a.divide { ddiv(&dims, &d) } else { dmul(&dims, &d) };
        let sup = match a.power {
            1 => String::new(),
            2 => "²".into(),
            3 => "³".into(),
            p => format!("^{}", p),
        };
        if !label.is_empty() {
            label.push_str(if a.divide { "/" } else { "·" });
        }
        label.push_str(&a.name);
        label.push_str(&sup);
    }
    (dims, label)
}

/// A human name for a dimension, for error messages (units.describe).
pub fn describe(d: &Dims) -> String {
    if *d == ZERO {
        return "a plain number".into();
    }
    if let Some((k, _)) = KINDS.iter().find(|(_, kd)| kd == d) {
        return k.to_lowercase();
    }
    base_formula(d)
}

pub fn base_formula(d: &Dims) -> String {
    let sup = |n: i32| -> String {
        n.abs()
            .to_string()
            .chars()
            .map(|c| ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][c.to_digit(10).unwrap() as usize])
            .collect()
    };
    let (mut top, mut bottom) = (Vec::new(), Vec::new());
    for (name, &p) in DIM_NAMES.iter().zip(d.iter()) {
        if p == 0 {
            continue;
        }
        let part = format!("{}{}", name, if p.abs() != 1 { sup(p) } else { String::new() });
        if p > 0 { top.push(part) } else { bottom.push(part) }
    }
    let mut s = if top.is_empty() { "1".to_string() } else { top.join("·") };
    if !bottom.is_empty() {
        s.push('/');
        s.push_str(&if bottom.len() == 1 { bottom[0].clone() } else { format!("({})", bottom.join("·")) });
    }
    s
}

/// Python's str.capitalize(): first letter upper case, the rest lower case.
pub fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c.flat_map(|x| x.to_lowercase())).collect(),
        None => String::new(),
    }
}

/// 'map<text,list<int>>' -> ('map', ['text', 'list<int>']), as split_type.
pub fn split_type(t: &str) -> (&str, Vec<String>) {
    let Some(i) = t.find('<') else { return (t, vec![]) };
    let inner = &t[i + 1..t.len() - 1];
    let (mut args, mut depth, mut cur) = (Vec::new(), 0, String::new());
    for ch in inner.chars() {
        if ch == '<' {
            depth += 1
        } else if ch == '>' {
            depth -= 1
        }
        if ch == ',' && depth == 0 {
            args.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    args.push(cur);
    (&t[..i], args)
}

/// The declared type of what a list or map of this declared type holds; `field` may end in
/// "[]" for each step further in (Container.field_of in ir.rs): "grid[]" is an item of grid.
pub fn item_type(t: &str) -> Option<String> {
    match split_type(t) {
        ("list", args) if args.len() == 1 => Some(args[0].clone()),
        ("map", args) if args.len() == 2 => Some(args[1].clone()),
        _ => None,
    }
}

pub fn type_inside(field_type: &str, field: &str) -> Option<String> {
    let mut t = field_type.to_string();
    for _ in 0..field.matches("[]").count() {
        t = item_type(&t)?;
    }
    Some(t)
}

/// A type as a person writes it, for messages.
pub fn type_text(t: &str) -> String {
    t.replace(',', ", ")
}

/// The number a literal stands for, if the expression is one (5, 2.5, -3).
pub fn literal_number(e: &Expr) -> Option<f64> {
    match e {
        Expr::Int(_, s) => s.replace('_', "").parse::<f64>().ok(),
        Expr::Float(_, f) => Some(*f),
        Expr::Unary(_, op, x) if op == "-" => literal_number(x).map(|v| -v),
        _ => None,
    }
}

/// How a literal map key or list position is shown in a message (show_inner).
pub fn literal_text(e: &Expr) -> Option<String> {
    match e {
        Expr::Str(_, s) => Some(format!("\"{}\"", s.replace('"', "\\\""))),
        Expr::Int(_, s) => s.replace('_', "").parse::<i64>().ok().map(|v| v.to_string()),
        Expr::Unary(_, op, x) if op == "-" => match &**x {
            Expr::Int(..) => literal_text(x).map(|v| format!("-{}", v)),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_like_python() {
        assert_eq!(describe(&[1, 1, -2, 0, 0, 0, 0, 0]), "force");
        assert_eq!(describe(&[1, 0, -1, 0, 0, 0, 0, 0]), "speed");
        assert_eq!(describe(&[1, 1, 0, 0, 0, 0, 0, 0]), "m·kg");
        assert_eq!(describe(&[0, 1, -1, 0, -2, 0, 0, 0]), "kg/(s·K²)");
        assert_eq!(capitalize("m·kg"), "M·kg");
    }
}
