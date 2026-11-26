//! Runs Ganit IR directly. This is the reference for the native code generators:
//! whatever machine code is produced must print exactly what this prints, and this
//! must print exactly what the interpreter prints (tests/compare_run.py).

use crate::error::GanitError;
use crate::ir::*;
use crate::runtime::{self, err, RtResult, Value};

#[derive(Debug, Clone)]
enum R {
    Unset,
    I(i64),
    F(f64),
    B(bool),
    V(Value),
}

pub struct Vm<'a> {
    m: &'a Module,
    globals: Vec<Option<R>>,
    pub out: String,
    depth: usize,
}

/// Python stops at about 1000 frames; a Ganit call takes several of them.
const MAX_DEPTH: usize = 900;

impl<'a> Vm<'a> {
    pub fn new(m: &'a Module) -> Self {
        Vm { m, globals: vec![None; m.globals.len()], out: String::new(), depth: 0 }
    }

    /// Runs the program. A run-time mistake is returned as the error the interpreter
    /// would print; None as the line means "a function called itself too many times".
    pub fn run(&mut self) -> RtResult<()> {
        self.call(0, vec![], 0).map(|_| ())
    }

    fn call(&mut self, f: usize, args: Vec<R>, line: usize) -> RtResult<R> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(GanitError::new("a function called itself too many times", 0)
                .hint("check that the recursion has a stopping case"));
        }
        let func = &self.m.funcs[f];
        let mut regs = vec![R::Unset; func.regs.len()];
        for (p, a) in func.params.iter().zip(args) {
            regs[*p] = a;
        }
        let r = self.exec(func, &mut regs, line);
        self.depth -= 1;
        r
    }

    fn val(regs: &[R], r: Reg) -> Value {
        match &regs[r] {
            R::V(v) => v.clone(),
            R::I(i) => Value::Int(*i),
            R::F(f) => Value::Float(*f),
            R::B(b) => Value::Bool(*b),
            R::Unset => Value::None,
        }
    }
    fn int(regs: &[R], r: Reg) -> i64 {
        match regs[r] {
            R::I(i) => i,
            _ => panic!("register %{} is not an i64", r),
        }
    }
    fn float(regs: &[R], r: Reg) -> f64 {
        match regs[r] {
            R::F(f) => f,
            R::I(i) => i as f64,
            _ => panic!("register %{} is not an f64", r),
        }
    }
    fn boolean(regs: &[R], r: Reg) -> bool {
        match regs[r] {
            R::B(b) => b,
            _ => panic!("register %{} is not a bool", r),
        }
    }

    fn exec(&mut self, func: &Func, regs: &mut [R], call_line: usize) -> RtResult<R> {
        let mut b = 0;
        loop {
            let block = &func.blocks[b];
            for inst in &block.insts {
                self.step(inst, regs, call_line)?;
            }
            match &block.term {
                Term::Jmp(t) => b = *t,
                Term::Br(c, t, e) => b = if Self::boolean(regs, *c) { *t } else { *e },
                Term::Ret(Some(r)) => return Ok(regs[*r].clone()),
                Term::Ret(None) => return Ok(R::V(Value::None)),
            }
        }
    }

    fn step(&mut self, inst: &Inst, regs: &mut [R], call_line: usize) -> RtResult<()> {
        use Inst::*;
        match inst {
            ConstI(d, v) => regs[*d] = R::I(*v),
            ConstF(d, v) => regs[*d] = R::F(*v),
            ConstB(d, v) => regs[*d] = R::B(*v),
            ConstV(d, v) => regs[*d] = R::V(v.clone()),
            Copy(d, s) => regs[*d] = regs[*s].clone(),
            Own(d, s) => regs[*d] = R::V(Self::val(regs, *s).owned()),
            Box(d, s) => regs[*d] = R::V(Self::val(regs, *s)),
            Unbox(d, s, check, line) => {
                let v = Self::val(regs, *s);
                regs[*d] = Self::unbox(&v, check, *line)?;
            }
            IntToF64(d, s) => regs[*d] = R::F(Self::int(regs, *s) as f64),
            BinI(d, op, a, b, line) => {
                regs[*d] = R::I(runtime::int_op(op, Self::int(regs, *a), Self::int(regs, *b), *line)?)
            }
            BinF(d, op, a, b, line) => {
                regs[*d] = R::F(runtime::float_op(op, Self::float(regs, *a), Self::float(regs, *b), *line)?)
            }
            CmpI(d, op, a, b) => {
                let (x, y) = (Self::int(regs, *a), Self::int(regs, *b));
                regs[*d] = R::B(cmp(op, x.cmp(&y)));
            }
            CmpF(d, op, a, b) => {
                let (x, y) = (Self::float(regs, *a), Self::float(regs, *b));
                regs[*d] = R::B(match *op {
                    "==" => x == y,
                    "!=" => x != y,
                    "<" => x < y,
                    "<=" => x <= y,
                    ">" => x > y,
                    _ => x >= y,
                });
            }
            CmpB(d, op, a, b) => {
                let (x, y) = (Self::boolean(regs, *a), Self::boolean(regs, *b));
                regs[*d] = R::B(if *op == "==" { x == y } else { x != y });
            }
            Not(d, s) => regs[*d] = R::B(!Self::boolean(regs, *s)),
            NegI(d, s, line) => {
                regs[*d] = R::I(Self::int(regs, *s).checked_neg().ok_or_else(|| {
                    err("this whole number is too big for 64 bits", *line)
                })?)
            }
            NegF(d, s) => regs[*d] = R::F(-Self::float(regs, *s)),
            BinV(d, op, a, b, line) => {
                regs[*d] = R::V(runtime::binop(op, &Self::val(regs, *a), &Self::val(regs, *b), *line)?)
            }
            NegV(d, s, line) => regs[*d] = R::V(runtime::negate(&Self::val(regs, *s), *line)?),
            Truthy(d, s, line) => regs[*d] = R::B(runtime::truthy(&Self::val(regs, *s), *line)?),
            MakeList(d, xs) => regs[*d] = R::V(Value::list(xs.iter().map(|x| Self::val(regs, *x)).collect())),
            Range(d, a, b, line) => {
                regs[*d] = R::V(runtime::range(&Self::val(regs, *a), &Self::val(regs, *b), *line)?)
            }
            Items(d, s, line) => regs[*d] = R::V(Value::list(runtime::items(&Self::val(regs, *s), *line)?)),
            Len(d, s) => {
                regs[*d] = R::I(match Self::val(regs, *s) {
                    Value::List(l) => l.borrow().len() as i64,
                    _ => 0,
                })
            }
            Index(d, a, i, line) => {
                regs[*d] = R::V(runtime::index(&Self::val(regs, *a), &Self::val(regs, *i), *line)?)
            }
            SetIndex(a, i, v, item, line) => {
                let (obj, idx, value) = (Self::val(regs, *a), Self::val(regs, *i), Self::val(regs, *v));
                if let Value::List(l) = &obj {
                    let n = l.borrow().len();
                    runtime::check_index(n, &idx, *line)?;
                    if let Some((typ, place)) = item {
                        let shown = runtime::show(&idx);
                        runtime::check_type(&value, typ, "", *line, Some(format!("item {} of {}", shown, place)))?;
                    }
                }
                runtime::set_index(&obj, &idx, value, *line)?;
            }
            Push(l, v, item, line) => {
                let (list, value) = (Self::val(regs, *l), Self::val(regs, *v));
                let Value::List(items) = &list else {
                    return Err(err(format!("push() needs a list, not a {}", list.type_name()), *line));
                };
                if let Some((typ, place)) = item {
                    runtime::check_type(&value, typ, "", *line, Some(format!("the item pushed onto {}", place)))?;
                }
                items.borrow_mut().push(value);
            }
            CheckType(s, c, line) => {
                runtime::check_type(&Self::val(regs, *s), &c.typ, &c.name, *line, c.who.clone())?;
            }
            GlobalGet(d, g, line) => {
                regs[*d] = match &self.globals[*g] {
                    Some(v) => v.clone(),
                    None => {
                        let name = &self.m.globals[*g].name;
                        return Err(err(format!("'{}' has not been declared", name), *line)
                            .hint(format!("declare it first: let {} = ...", name)));
                    }
                }
            }
            GlobalSet(g, s) => self.globals[*g] = Some(regs[*s].clone()),
            Call(d, f, args, line) => {
                let a: Vec<R> = args.iter().map(|x| regs[*x].clone()).collect();
                regs[*d] = self.call(*f, a, *line)?;
            }
            CallBuiltin(d, name, args, line) => {
                let a: Vec<Value> = args.iter().map(|x| Self::val(regs, *x)).collect();
                regs[*d] = R::V(runtime::call_builtin(name, &a, *line, &mut self.out)?);
            }
            CallVal(d, f, args, line) => {
                let a: Vec<Value> = args.iter().map(|x| Self::val(regs, *x)).collect();
                regs[*d] = R::V(match Self::val(regs, *f) {
                    Value::Builtin(name) => runtime::call_builtin(name, &a, *line, &mut self.out)?,
                    Value::Fn(fi) => {
                        let func = &self.m.funcs[fi];
                        if a.len() != func.params.len() {
                            return Err(err(format!("{}() takes {} value(s) but got {}", func.name, func.params.len(),
                                                   a.len()), *line));
                        }
                        let mut args = vec![];
                        for (p, v) in func.params.iter().zip(a) {
                            args.push(match func.regs[*p] {
                                IrTy::Val => R::V(v),
                                t => to_typed(&v, t).ok_or_else(|| {
                                    err(format!("{}() was given a {}", func.name, v.type_name()), *line)
                                })?,
                            });
                        }
                        let r = self.call(fi, args, *line)?;
                        match r {
                            R::V(v) => v,
                            R::I(i) => Value::Int(i),
                            R::F(f) => Value::Float(f),
                            R::B(b) => Value::Bool(b),
                            R::Unset => Value::None,
                        }
                    }
                    other => return Err(err(format!("a {} is not a function", other.type_name()), *line)),
                });
            }
            FnRef(d, f) => regs[*d] = R::V(Value::Fn(*f)),
            NoResult(name, typ) => {
                return Err(err(format!("{}() should give back {} but ended without a result", name, typ), call_line)
                    .hint(format!("end every path through {}() with return ...", name)));
            }
            Convert(d, s, dims, label, scale, line) => {
                regs[*d] = R::V(runtime::convert(&Self::val(regs, *s), *dims, label, *scale, *line)?)
            }
            LoopGuard(g, line) => {
                let n = Self::int(regs, *g) + 1;
                if n > 10_000_000 {
                    return Err(err("this loop ran 10 million times and was stopped", *line)
                        .hint("check that the loop condition eventually becomes false"));
                }
                regs[*g] = R::I(n);
            }
        }
        Ok(())
    }

    fn unbox(v: &Value, check: &Option<TypeCheck>, line: usize) -> RtResult<R> {
        // the target type is told by the kind of check, or by the value itself
        if let Some(c) = check {
            runtime::check_type(v, &c.typ, &c.name, line, c.who.clone())?;
            let t = match crate::types::split_type(&c.typ).0 {
                "int" => IrTy::I64,
                "f64" | "f32" => IrTy::F64,
                "bool" => IrTy::Bool,
                _ => IrTy::Val,
            };
            return Ok(to_typed(v, t).unwrap_or(R::V(v.clone())));
        }
        Ok(match v {
            Value::Int(i) => R::I(*i),
            Value::Float(f) => R::F(*f),
            Value::Bool(b) => R::B(*b),
            other => R::V(other.clone()),
        })
    }
}

fn to_typed(v: &Value, t: IrTy) -> Option<R> {
    match (t, v) {
        (IrTy::I64, Value::Int(i)) => Some(R::I(*i)),
        (IrTy::F64, Value::Int(i)) => Some(R::F(*i as f64)),
        (IrTy::F64, Value::Float(f)) => Some(R::F(*f)),
        (IrTy::Bool, Value::Bool(b)) => Some(R::B(*b)),
        (IrTy::Val, v) => Some(R::V(v.clone())),
        _ => None,
    }
}

fn cmp(op: &str, o: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::*;
    match op {
        "==" => o == Equal,
        "!=" => o != Equal,
        "<" => o == Less,
        "<=" => o != Greater,
        ">" => o == Greater,
        _ => o != Less,
    }
}
