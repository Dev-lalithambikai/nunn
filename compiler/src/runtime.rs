//! The runtime library: values whose type is only known while the program runs,
//! and the operations on them. It follows interpreter/ganit.py exactly (same
//! results, same printing, same error messages), so compiled programs behave like
//! interpreted ones. The IR machine (vm.rs) uses it today; native code will call it.

use crate::error::GanitError;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(Rc<str>),
    /// Lists are shared while a value is passed along, and copied when it is bound
    /// to a name (value semantics): see `owned`.
    List(Rc<RefCell<Vec<Value>>>),
    Fn(usize),
    Builtin(&'static str),
}

pub type RtResult<T> = Result<T, GanitError>;

pub fn err(msg: impl Into<String>, line: usize) -> GanitError {
    GanitError::new(msg, line)
}

impl Value {
    pub fn text(s: &str) -> Value {
        Value::Text(Rc::from(s))
    }
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    /// The interpreter's type_name().
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "f64",
            Value::Text(_) => "text",
            Value::List(_) => "list",
            Value::Fn(_) => "fn",
            Value::Builtin("push" | "remove" | "add") => "text",
            Value::Builtin(_) => "fn",
        }
    }

    /// A copy that shares nothing with the original: binding a value never aliases.
    pub fn owned(&self) -> Value {
        match self {
            Value::List(l) => Value::list(l.borrow().iter().map(|v| v.owned()).collect()),
            v => v.clone(),
        }
    }

    pub fn is_num(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Value::Int(i) => *i as f64,
            Value::Float(f) => *f,
            Value::Bool(b) => *b as i64 as f64,
            _ => f64::NAN,
        }
    }
}

impl PartialEq for Value {
    /// Python's ==: 1 == 1.0, lists item by item, different kinds are unequal.
    fn eq(&self, o: &Value) -> bool {
        use Value::*;
        match (self, o) {
            (None, None) => true,
            (Bool(a), Bool(b)) => a == b,
            (Int(a), Int(b)) => a == b,
            (Bool(_) | Int(_) | Float(_), Bool(_) | Int(_) | Float(_)) => self.as_f64() == o.as_f64(),
            (Text(a), Text(b)) => a == b,
            (List(a), List(b)) => *a.borrow() == *b.borrow(),
            (Fn(a), Fn(b)) => a == b,
            (Builtin(a), Builtin(b)) => a == b,
            _ => false,
        }
    }
}

// ------------------------------------------------------------------ printing

/// Python's format(v, ".{prec}g").
pub fn format_g(v: f64, prec: usize) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{:.*e}", prec - 1, v);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= prec as i32 {
        format!("{}e{}{:02}", strip(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let decimals = (prec as i32 - 1 - exp).max(0) as usize;
        strip(&format!("{:.*}", decimals, v))
    }
}

/// The interpreter's show(): how print() writes a value.
pub fn show(v: &Value) -> String {
    match v {
        Value::None => "none".into(),
        Value::Bool(b) => if *b { "true".into() } else { "false".into() },
        Value::Int(i) => i.to_string(),
        Value::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format_g(*f, 10)
            }
        }
        Value::Text(s) => s.to_string(),
        Value::List(l) => format!("[{}]", l.borrow().iter().map(show_inner).collect::<Vec<_>>().join(", ")),
        Value::Fn(_) => "<fn>".into(),
        Value::Builtin(n) => format!("<built-in {}>", n),
    }
}

/// Inside a list, text is shown with its quotes.
pub fn show_inner(v: &Value) -> String {
    match v {
        Value::Text(s) => format!("\"{}\"", s.replace('"', "\\\"")),
        v => show(v),
    }
}

// ------------------------------------------------------------------ operators

fn need_num(v: &Value, op: &str, line: usize) -> RtResult<()> {
    if v.is_num() {
        Ok(())
    } else {
        Err(err(format!("'{}' needs numbers, but got {}", op, v.type_name()), line))
    }
}

fn zero_div(line: usize) -> GanitError {
    err("division by zero", line).hint("check the divisor is not 0 before dividing")
}

fn too_big(line: usize) -> GanitError {
    err("this whole number is too big for 64 bits", line)
        .hint("compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values")
}

/// Python's % on floats: the result takes the sign of the divisor.
pub fn py_fmod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
}

pub fn int_op(op: &str, a: i64, b: i64, line: usize) -> RtResult<i64> {
    match op {
        "+" => a.checked_add(b).ok_or_else(|| too_big(line)),
        "-" => a.checked_sub(b).ok_or_else(|| too_big(line)),
        "*" => a.checked_mul(b).ok_or_else(|| too_big(line)),
        "%" => {
            if b == 0 {
                return Err(zero_div(line));
            }
            Ok(a.rem_euclid(b) + if b < 0 && a.rem_euclid(b) != 0 { b } else { 0 })
        }
        _ => unreachable!("int_op {}", op),
    }
}

pub fn float_op(op: &str, a: f64, b: f64, line: usize) -> RtResult<f64> {
    Ok(match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => {
            if b == 0.0 {
                return Err(zero_div(line));
            }
            a / b
        }
        "%" => {
            if b == 0.0 {
                return Err(zero_div(line));
            }
            py_fmod(a, b)
        }
        "^" => a.powf(b),
        _ => unreachable!("float_op {}", op),
    })
}

/// The interpreter's binop() for the values the compiler supports.
pub fn binop(op: &str, a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    if op == "==" {
        return Ok(Value::Bool(a == b));
    }
    if op == "!=" {
        return Ok(Value::Bool(a != b));
    }
    let mut op = op;
    if op == "·" {
        if let (Value::List(x), Value::List(y)) = (a, b) {
            let (x, y) = (x.borrow(), y.borrow());
            if x.len() != y.len() {
                return Err(err(format!("vectors must be the same length for · (got {} and {})", x.len(), y.len()), line));
            }
            let mut total = Value::Int(0);
            for (p, q) in x.iter().zip(y.iter()) {
                let prod = binop("*", p, q, line)?;
                total = binop("+", &total, &prod, line)?;
            }
            return Ok(total);
        }
        op = "*";
    }
    if matches!(a, Value::List(_)) || matches!(b, Value::List(_)) {
        if let (Value::List(x), Value::List(y)) = (a, b) {
            let (x, y) = (x.borrow(), y.borrow());
            if op == "+" && x.len() != y.len() {
                return Err(err(format!("cannot add vectors of length {} and {}", x.len(), y.len()), line));
            }
            let items: RtResult<Vec<Value>> = x.iter().zip(y.iter()).map(|(p, q)| binop(op, p, q, line)).collect();
            return Ok(Value::list(items?));
        }
        if let Value::List(x) = a {
            let items: RtResult<Vec<Value>> = x.borrow().iter().map(|p| binop(op, p, b, line)).collect();
            return Ok(Value::list(items?));
        }
        if let Value::List(y) = b {
            let items: RtResult<Vec<Value>> = y.borrow().iter().map(|q| binop(op, a, q, line)).collect();
            return Ok(Value::list(items?));
        }
    }
    if op == "+" && (matches!(a, Value::Text(_)) || matches!(b, Value::Text(_))) {
        return Ok(Value::text(&(show(a) + &show(b))));
    }
    let cmp = ["<", "<=", ">", ">="].contains(&op);
    if cmp && matches!(a, Value::Bool(_)) && !matches!(b, Value::Bool(_)) {
        return Err(err("comparisons cannot be chained like a < b < c", line).hint("write it as a < b and b < c"));
    }
    need_num(a, op, line)?;
    need_num(b, op, line)?;
    if cmp {
        let (x, y) = (a.as_f64(), b.as_f64());
        let r = match (a, b) {
            (Value::Int(p), Value::Int(q)) => match op {
                "<" => p < q,
                "<=" => p <= q,
                ">" => p > q,
                _ => p >= q,
            },
            _ => match op {
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                _ => x >= y,
            },
        };
        return Ok(Value::Bool(r));
    }
    match (a, b, op) {
        (Value::Int(x), Value::Int(y), "+" | "-" | "*" | "%") => Ok(Value::Int(int_op(op, *x, *y, line)?)),
        (Value::Int(x), Value::Int(y), "/") => {
            if *y == 0 {
                return Err(zero_div(line));
            }
            // whole when it divides exactly, as in the interpreter
            if x % y == 0 { Ok(Value::Int(x / y)) } else { Ok(Value::Float(*x as f64 / *y as f64)) }
        }
        (Value::Int(x), Value::Int(y), "^") => {
            if *y >= 0 {
                let e = u32::try_from(*y).map_err(|_| too_big(line))?;
                x.checked_pow(e).map(Value::Int).ok_or_else(|| too_big(line))
            } else {
                Ok(Value::Float((*x as f64).powf(*y as f64)))
            }
        }
        _ => Ok(Value::Float(float_op(op, a.as_f64(), b.as_f64(), line)?)),
    }
}

pub fn truthy(v: &Value, line: usize) -> RtResult<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(err(format!("a condition must be true or false, not {}", other.type_name()), line)
            .hint("compare it, e.g. x > 0 or x == 0")),
    }
}

pub fn negate(v: &Value, line: usize) -> RtResult<Value> {
    match v {
        Value::Int(i) => i.checked_neg().map(Value::Int).ok_or_else(|| too_big(line)),
        Value::Float(f) => Ok(Value::Float(-f)),
        Value::List(l) => {
            let items: RtResult<Vec<Value>> = l.borrow().iter().map(|x| negate(x, line)).collect();
            Ok(Value::list(items?))
        }
        other => Err(err(format!("'-' needs numbers, but got {}", other.type_name()), line)),
    }
}

// ------------------------------------------------------------------ lists

pub fn check_index(len: usize, idx: &Value, line: usize) -> RtResult<usize> {
    let Value::Int(i) = idx else {
        return Err(err("list positions must be whole numbers", line));
    };
    let n = len as i64;
    if !(-n <= *i && *i < n) {
        return Err(err(format!("position {} is outside the list (it has {} items)", i, len), line)
            .hint(format!("positions start at 0, so the last one is {}", n - 1)));
    }
    Ok(if *i < 0 { (*i + n) as usize } else { *i as usize })
}

pub fn index(v: &Value, idx: &Value, line: usize) -> RtResult<Value> {
    match v {
        Value::List(l) => {
            let l = l.borrow();
            let i = check_index(l.len(), idx, line)?;
            Ok(l[i].clone())
        }
        Value::Text(s) => {
            let chars: Vec<char> = s.chars().collect();
            let i = check_index(chars.len(), idx, line)?;
            Ok(Value::text(&chars[i].to_string()))
        }
        other => Err(err(format!("cannot index into a {}", other.type_name()), line)),
    }
}

pub fn set_index(v: &Value, idx: &Value, item: Value, line: usize) -> RtResult<()> {
    match v {
        Value::List(l) => {
            let n = l.borrow().len();
            let i = check_index(n, idx, line)?;
            l.borrow_mut()[i] = item;
            Ok(())
        }
        other => Err(err(format!("cannot index into a {}", other.type_name()), line)),
    }
}

/// What a for loop goes through.
pub fn items(v: &Value, line: usize) -> RtResult<Vec<Value>> {
    match v {
        Value::List(l) => Ok(l.borrow().clone()),
        Value::Text(s) => Ok(s.chars().map(|c| Value::text(&c.to_string())).collect()),
        other => Err(err(format!("cannot loop over a {}", other.type_name()), line)
            .hint("loop over a list, text or range like 1..10")),
    }
}

pub fn range(a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    let whole = |v: &Value| match v {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    };
    match (whole(a), whole(b)) {
        (Some(x), Some(y)) => Ok(Value::list((x..=y).map(Value::Int).collect())),
        _ => Err(err("ranges need whole numbers, like 1..10", line)),
    }
}

// ------------------------------------------------------------------ declared types

fn type_text(t: &str) -> String {
    t.replace(',', ", ")
}

/// The interpreter's check_type, for the types compiled programs use.
pub fn check_type(v: &Value, typ: &str, name: &str, line: usize, who: Option<String>) -> RtResult<()> {
    let who = who.unwrap_or_else(|| format!("'{}'", name));
    let (base, args) = crate::types::split_type(typ);
    let ok = match base {
        "int" => matches!(v, Value::Int(_)),
        "f64" | "f32" => v.is_num(),
        "text" => matches!(v, Value::Text(_)),
        "bool" => matches!(v, Value::Bool(_)),
        "list" => matches!(v, Value::List(_)),
        _ => true,
    };
    if !ok {
        return Err(err(format!("{} should be {} but got {}", who, type_text(typ), v.type_name()), line));
    }
    if let (Value::List(l), "list", [item]) = (v, base, args.as_slice()) {
        for (i, x) in l.borrow().iter().enumerate() {
            check_type(x, item, &format!("{}[{}]", name, i), line, Some(format!("item {} of {}", i, who)))?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ built-ins

/// The built-ins compiled programs can call so far.
pub const BUILTINS: &[&str] = &[
    "print", "len", "abs", "min", "max", "sum", "sqrt", "round", "floor", "ceil", "text", "int", "float", "type",
    "sin", "cos", "tan", "log", "exp", "mean", "norm", "dot", "join", "words", "lower", "upper",
];

fn nums(items: &[Value], name: &str, line: usize) -> RtResult<Vec<f64>> {
    items
        .iter()
        .map(|v| if v.is_num() { Ok(v.as_f64()) } else {
            Err(err(format!("{}() could not use those values", name), line))
        })
        .collect()
}

pub fn call_builtin(name: &str, args: &[Value], line: usize, out: &mut String) -> RtResult<Value> {
    let bad = || err(format!("{}() could not use those values", name), line);
    let one = || -> RtResult<&Value> { if args.len() == 1 { Ok(&args[0]) } else { Err(bad()) } };
    let float = |f: f64| Value::Float(f);
    Ok(match name {
        "print" => {
            out.push_str(&args.iter().map(show).collect::<Vec<_>>().join(" "));
            out.push('\n');
            Value::None
        }
        "len" => match one()? {
            Value::List(l) => Value::Int(l.borrow().len() as i64),
            Value::Text(s) => Value::Int(s.chars().count() as i64),
            _ => return Err(bad()),
        },
        "abs" => match one()? {
            Value::Int(i) => Value::Int(i.checked_abs().ok_or_else(|| too_big(line))?),
            Value::Float(f) => float(f.abs()),
            _ => return Err(bad()),
        },
        "min" | "max" => {
            let items: Vec<Value> = match args {
                [Value::List(l)] => l.borrow().clone(),
                _ => args.to_vec(),
            };
            if items.is_empty() {
                return Err(bad());
            }
            let mut best = items[0].clone();
            for x in &items[1..] {
                need_num(x, "<", line).map_err(|_| bad())?;
                need_num(&best, "<", line).map_err(|_| bad())?;
                let better = if name == "min" { x.as_f64() < best.as_f64() } else { x.as_f64() > best.as_f64() };
                if better {
                    best = x.clone();
                }
            }
            best
        }
        "sum" => match one()? {
            Value::List(l) => {
                let mut t = Value::Int(0);
                for x in l.borrow().iter() {
                    if !x.is_num() {
                        return Err(bad());
                    }
                    t = binop("+", &t, x, line)?;
                }
                t
            }
            _ => return Err(bad()),
        },
        "mean" => match one()? {
            Value::List(l) => {
                let v = nums(&l.borrow(), name, line)?;
                if v.is_empty() {
                    return Err(zero_div(line));
                }
                float(v.iter().sum::<f64>() / v.len() as f64)
            }
            _ => return Err(bad()),
        },
        "norm" => match one()? {
            Value::List(l) => float(nums(&l.borrow(), name, line)?.iter().map(|x| x * x).sum::<f64>().sqrt()),
            _ => return Err(bad()),
        },
        "dot" => match args {
            [a, b] => binop("·", a, b, line)?,
            _ => return Err(bad()),
        },
        "sqrt" | "sin" | "cos" | "tan" | "log" | "exp" => {
            let x = one()?;
            if !x.is_num() {
                return Err(bad());
            }
            let x = x.as_f64();
            float(match name {
                "sqrt" if x < 0.0 => return Err(err("sqrt() could not use those values (math domain error)", line)),
                "sqrt" => x.sqrt(),
                "sin" => x.sin(),
                "cos" => x.cos(),
                "tan" => x.tan(),
                "log" if x <= 0.0 => return Err(err("log() could not use those values (math domain error)", line)),
                "log" => x.ln(),
                _ => x.exp(),
            })
        }
        "floor" | "ceil" => {
            let x = one()?;
            if !x.is_num() {
                return Err(bad());
            }
            let f = if name == "floor" { x.as_f64().floor() } else { x.as_f64().ceil() };
            Value::Int(f as i64)
        }
        "round" => match args {
            // round(x, n) if n else round(x): a missing or "false" n means whole numbers
            [x] | [x, Value::None | Value::Bool(false) | Value::Int(0)] if x.is_num() => {
                Value::Int(round_half_even(x.as_f64()) as i64)
            }
            [x, Value::Int(n)] if x.is_num() => {
                if *n == 0 {
                    return Ok(Value::Int(round_half_even(x.as_f64()) as i64));
                }
                let p = 10f64.powi(*n as i32);
                match x {
                    Value::Int(i) if *n > 0 => Value::Int(*i),
                    _ => float(round_half_even(x.as_f64() * p) / p),
                }
            }
            _ => return Err(bad()),
        },
        "text" => Value::text(&show(one()?)),
        "type" => Value::text(one()?.type_name()),
        "int" => match one()? {
            Value::Int(i) => Value::Int(*i),
            Value::Float(f) => Value::Int(f.trunc() as i64),
            Value::Bool(b) => Value::Int(*b as i64),
            Value::Text(s) => Value::Int(s.trim().parse().map_err(|_| bad())?),
            _ => return Err(bad()),
        },
        "float" => match one()? {
            v if v.is_num() => float(v.as_f64()),
            Value::Bool(b) => float(*b as i64 as f64),
            Value::Text(s) => float(s.trim().parse().map_err(|_| bad())?),
            _ => return Err(bad()),
        },
        "words" => match one()? {
            Value::Text(s) => Value::list(s.split_whitespace().map(Value::text).collect()),
            other => return Err(err(format!("words(): this needs text, not a {}", other.type_name()), line)),
        },
        "lower" | "upper" => match one()? {
            Value::Text(s) => Value::text(&if name == "lower" { s.to_lowercase() } else { s.to_uppercase() }),
            other => return Err(err(format!("{}(): this needs text, not a {}", name, other.type_name()), line)),
        },
        "join" => {
            let sep = match args.get(1) {
                Some(Value::Text(s)) => s.to_string(),
                None => " ".into(),
                _ => return Err(bad()),
            };
            match args.first() {
                Some(Value::List(l)) if l.borrow().iter().all(|x| matches!(x, Value::Text(_))) => {
                    Value::text(&l.borrow().iter().map(show).collect::<Vec<_>>().join(&sep))
                }
                _ => return Err(err("join(): join() needs a list of text, e.g. join([\"a\", \"b\"], \", \")", line)),
            }
        }
        _ => return Err(err(format!("{}() is not in the compiler yet", name), line)),
    })
}

/// Python's round(): halves go to the even neighbour.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prints_like_python() {
        assert_eq!(show(&Value::Float(12.566370614359172)), "12.56637061");
        assert_eq!(show(&Value::Float(3.0)), "3");
        assert_eq!(show(&Value::Float(1e20)), "1e+20");
        assert_eq!(show(&Value::Float(0.0001234)), "0.0001234");
        assert_eq!(show(&Value::Float(1.5e-7)), "1.5e-07");
        assert_eq!(show(&Value::list(vec![Value::Int(1), Value::text("a")])), "[1, \"a\"]");
    }

    #[test]
    fn python_arithmetic() {
        assert_eq!(binop("/", &Value::Int(6), &Value::Int(3), 1).unwrap(), Value::Int(2));
        assert_eq!(binop("%", &Value::Int(-7), &Value::Int(3), 1).unwrap(), Value::Int(2));
        assert_eq!(binop("%", &Value::Int(7), &Value::Int(-3), 1).unwrap(), Value::Int(-2));
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
    }
}
