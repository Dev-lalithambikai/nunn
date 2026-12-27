//! Runs Nunn IR directly. This is the reference for the native code generators:
//! whatever machine code is produced must print exactly what this prints, and this
//! must print exactly what the interpreter prints (tests/compare_run.py).

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::{self, err, RtResult, Value};
use std::cell::RefCell;
use std::rc::Rc;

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
    imported: Vec<bool>,
    pub out: String,
    /// Each line goes out when it is printed (`nunnc run`), not when the program ends.
    pub live: bool,
    depth: usize,
    /// the modules' files by their number, and the module being started
    files: std::collections::HashMap<usize, (String, String)>,
    starting: usize,
}

/// Python stops at about 1000 frames; a Nunn call takes several of them.
const MAX_DEPTH: usize = 900;

impl<'a> Vm<'a> {
    fn put_live(&mut self) {
        if self.live && !self.out.is_empty() {
            runtime::put_out(&self.out);
            self.out.clear();
        }
    }

    pub fn new(m: &'a Module) -> Self {
        runtime::set_fn_names(m.funcs.iter().map(|f| (f.name.clone(), f.task)).collect());
        Vm { m, globals: vec![None; m.globals.len()], imported: vec![false; m.funcs.len()], out: String::new(), live: false, depth: 0,
             files: Default::default(), starting: 0 }
    }

    /// Runs the program. A run-time mistake is returned as the error the interpreter
    /// would print; None as the line means "a function called itself too many times".
    pub fn run(&mut self) -> RtResult<()> {
        self.call(0, vec![], 0).map(|_| ()).map_err(|e| e.in_file(|m| self.files.get(&m).cloned()))
    }

    fn call(&mut self, f: usize, args: Vec<R>, line: usize) -> RtResult<R> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(NunnError::new("a function called itself too many times", 0)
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
                self.step(inst, regs, &func.regs, call_line)?;
            }
            match &block.term {
                Term::Jmp(t) => b = *t,
                Term::Br(c, t, e) => b = if Self::boolean(regs, *c) { *t } else { *e },
                Term::Ret(Some(r)) => return Ok(regs[*r].clone()),
                Term::Ret(None) => return Ok(R::V(Value::None)),
            }
        }
    }

    fn step(&mut self, inst: &Inst, regs: &mut [R], types: &[IrTy], call_line: usize) -> RtResult<()> {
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
            Items(d, s, line) => regs[*d] = R::V(runtime::items_value(&Self::val(regs, *s), *line)?),
            Len(d, s) => {
                regs[*d] = R::I(match Self::val(regs, *s) {
                    Value::List(l) => l.borrow().len() as i64,
                    _ => 0,
                })
            }
            Index(d, a, i, line) => {
                let v = runtime::index(&Self::val(regs, *a), &Self::val(regs, *i), *line)?;
                regs[*d] = if types[*d] == IrTy::Val { R::V(v) } else { Self::unbox(&v, &None, *line)? };
            }
            SetIndex(a, i, v, item, line) => {
                let (obj, idx, value) = (Self::val(regs, *a), Self::val(regs, *i), Self::val(regs, *v));
                let decl = self.container(item, regs);
                match &obj {
                    Value::List(l) => {
                        let n = l.borrow().len();
                        runtime::check_index(n, &idx, *line)?;
                        if let (Some((typ, place)), _) = (&decl, ()) {
                            if let ("list", [t]) = split(typ).as_slice_pair() {
                                let shown = runtime::show(&idx);
                                runtime::check_type(&value, t, "", *line, Some(format!("item {} of {}", shown, place)))?;
                            }
                        }
                    }
                    Value::Map(_) => {
                        runtime::check_key(&idx, *line)?;
                        if let Some((typ, place)) = &decl {
                            if let ("map", [kt, vt]) = split(typ).as_slice_pair() {
                                let shown = runtime::show_inner(&idx);
                                runtime::check_type(&idx, kt, "", *line, Some(format!("the key {} in {}", shown, place)))?;
                                runtime::check_type(&value, vt, "", *line,
                                                    Some(format!("the value for {} in {}", shown, place)))?;
                            }
                        }
                    }
                    _ => {}
                }
                runtime::set_index(&obj, &idx, value, *line)?;
            }
            Push(l, v, item, line) => {
                let (list, value) = (Self::val(regs, *l), Self::val(regs, *v));
                let Value::List(items) = &list else {
                    return Err(err(format!("push() needs a list, not a {}", list.type_name()), *line));
                };
                if let Some((typ, place)) = self.container(item, regs) {
                    if let ("list", [t]) = split(&typ).as_slice_pair() {
                        runtime::check_type(&value, t, "", *line, Some(format!("the item pushed onto {}", place)))?;
                    }
                }
                runtime::list_mut(items).push(value);
            }
            NewMap(d) => regs[*d] = R::V(Value::map(vec![])),
            CheckKey(k, line) => runtime::check_key(&Self::val(regs, *k), *line)?,
            Remove(m, k, line) => {
                let (map, key) = (Self::val(regs, *m), Self::val(regs, *k));
                let Value::Map(entries) = &map else {
                    return Err(err(format!("remove() needs a map, not a {}", map.type_name()), *line));
                };
                let pos = entries.borrow().pos(&key);
                match pos {
                    Some(p) => {
                        runtime::map_mut(entries).remove_at(p);
                    }
                    None => return Err(err(format!("{} is not in the map", runtime::show_inner(&key)), *line)),
                }
            }
            MakeRec(d, t, xs) => {
                let rec = &self.m.records[*t];
                let fields = rec.fields.iter().zip(xs).map(|((n, _, _), x)| (Rc::from(n.as_str()), Self::val(regs, *x)));
                regs[*d] = R::V(Value::Rec(Rc::new(runtime::RecVal {
                    rtype: *t,
                    name: Rc::from(rec.name.as_str()),
                    fields: RefCell::new(Rc::new(fields.collect())),
                })));
            }
            GetField(d, o, name, line) => regs[*d] = R::V(runtime::field(&Self::val(regs, *o), name, *line)?),
            SetField(o, name, v, line) => {
                let (obj, value) = (Self::val(regs, *o), Self::val(regs, *v));
                runtime::field(&obj, name, *line)?;
                if let Value::Rec(r) = &obj {
                    let rec = &self.m.records[r.rtype];
                    if let Some((_, typ, _)) = rec.fields.iter().find(|(n, _, _)| n == name) {
                        runtime::check_type(&value, typ, &format!("{}.{}", rec.name, name), *line, None)?;
                    }
                }
                runtime::set_field(&obj, name, value, *line)?;
            }
            Import(init) => {
                if !self.imported[*init] {
                    self.imported[*init] = true;
                    self.starting = *init;
                    self.call(*init, vec![], 0)?;
                }
            }
            CheckConv(d, s, c, line) => {
                let v = Self::val(regs, *s);
                let conv = runtime::check_conv(&v, &c.typ, &c.name, *line, c.who.clone())?;
                regs[*d] = R::V(conv.unwrap_or(v));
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
            CallBuiltin(d, "module_file", args, _) => {
                if let (Value::Int(m), Some(file)) = (Self::val(regs, args[0]), &self.m.funcs[self.starting].file) {
                    self.files.insert(m as usize, file.clone());
                }
                regs[*d] = R::V(Value::None);
            }
            CallBuiltin(d, name, args, line) => {
                let a: Vec<Value> = args.iter().map(|x| Self::val(regs, *x)).collect();
                regs[*d] = R::V(runtime::call_builtin(name, &a, *line, &mut self.out)?);
                self.put_live();
            }
            CallVal(d, f, args, line) => {
                let a: Vec<Value> = args.iter().map(|x| Self::val(regs, *x)).collect();
                regs[*d] = R::V(match Self::val(regs, *f) {
                    Value::Builtin(name) => {
                        let v = runtime::call_builtin(name, &a, *line, &mut self.out)?;
                        self.put_live();
                        v
                    }
                    f @ (Value::Fn(_) | Value::Closure(..)) => {
                        let (fi, cells) = match f {
                            Value::Closure(fi, cells) => (fi, cells.to_vec()),
                            Value::Fn(fi) => (fi, vec![]),
                            _ => unreachable!(),
                        };
                        let func = &self.m.funcs[fi];
                        if a.len() + func.captures != func.params.len() {
                            return Err(err(format!("{}() takes {} value(s) but got {}", func.name,
                                                   func.params.len() - func.captures, a.len()), *line));
                        }
                        let a: Vec<Value> = cells.into_iter().chain(a).collect();
                        for ((p, decl), v) in func.param_decls.iter().zip(&a) {
                            if let Some(t) = decl {
                                runtime::check_type(v, t, p, *line, Some(format!("'{}' in {}()", p, func.name)))?;
                            }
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
            Charge(kind, cond, line) => {
                if cond.is_some_and(|c| !Self::boolean(regs, c)) {
                    return Ok(());
                }
                let n = match kind {
                    ChargeKind::Fixed(n) => *n,
                    ChargeKind::Owned(x) => runtime::charge_size(runtime::CHARGE_OWNED, &Self::val(regs, *x)),
                    ChargeKind::List(x) => runtime::charge_size(runtime::CHARGE_LIST, &Self::val(regs, *x)),
                    ChargeKind::Result(x) => runtime::charge_size(runtime::CHARGE_RESULT, &Self::val(regs, *x)),
                    ChargeKind::Made(x) => runtime::charge_size(runtime::CHARGE_MADE, &Self::val(regs, *x)),
                    ChargeKind::Span(a, b) => runtime::span_size(Self::int(regs, *a), Self::int(regs, *b)),
                };
                runtime::charge(n, *line)?;
            }
            NewKey(d, m, k) => {
                let key = Self::val(regs, *k);
                regs[*d] = R::B(match Self::val(regs, *m) {
                    Value::Map(e) => !e.borrow().contains(&key),
                    _ => false,
                });
            }
            TaskEnter(name, budget, latency, power) => {
                let b = budget.map(|(r, l)| (Self::val(regs, r), l));
                let l = latency.map(|(r, l)| (Self::val(regs, r), l));
                runtime::task_enter(name, b.as_ref().map(|(v, l)| (v, *l)), l.as_ref().map(|(v, l)| (v, *l)), *power)?;
            }
            TaskLeave => runtime::task_leave(call_line)?,
            NewCell(d, v) => regs[*d] = R::V(Value::Cell(Rc::new(RefCell::new(Self::val(regs, *v))))),
            CellGet(d, c) => {
                regs[*d] = R::V(match Self::val(regs, *c) {
                    Value::Cell(x) => x.borrow().clone(),
                    other => other,
                })
            }
            CellSet(c, v) => {
                if let Value::Cell(x) = Self::val(regs, *c) {
                    *x.borrow_mut() = Self::val(regs, *v);
                }
            }
            Closure(d, f, cells) => {
                regs[*d] = R::V(Value::Closure(*f, Rc::new(cells.iter().map(|c| Self::val(regs, *c)).collect())))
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

    /// The declared type of the list or map being changed, and the place's name.
    fn container(&self, c: &Option<Container>, regs: &[R]) -> Option<(String, String)> {
        let c = c.as_ref()?;
        if let Some(t) = &c.typ {
            return Some((t.clone(), c.place.clone()));
        }
        let (o, f) = c.field_of.as_ref()?;
        let Value::Rec(r) = Self::val(regs, *o) else { return None };
        let rec = &self.m.records[r.rtype];
        let (_, t, _) = rec.fields.iter().find(|(n, _, _)| n == f.trim_end_matches("[]"))?;
        Some((crate::types::type_inside(t, f)?, c.place.clone()))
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

/// 'map<text,int>' -> ("map", ["text", "int"])
fn split(t: &str) -> (String, Vec<String>) {
    let (b, a) = crate::types::split_type(t);
    (b.to_string(), a)
}

trait PairSlice {
    fn as_slice_pair(&self) -> (&str, &[String]);
}
impl PairSlice for (String, Vec<String>) {
    fn as_slice_pair(&self) -> (&str, &[String]) {
        (self.0.as_str(), self.1.as_slice())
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
