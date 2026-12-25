//! Nunn IR: the chip-independent intermediate code between the syntax tree and
//! machine code.
//!
//! A program is a list of functions (function 0 runs the top level). A function is
//! a list of basic blocks; each block is a list of instructions on numbered virtual
//! registers and ends with one jump, branch or return. Every register has one IR
//! type: `i64`, `f64` and `bool` are plain machine values that native code keeps in
//! CPU registers; `val` is a value whose type is only known while the program runs
//! (text, lists, or a number of either kind), handled by the runtime library.
//! Typed instructions (add.i64, lt.f64) become single machine instructions;
//! `val` instructions become runtime calls.
//!
//! Registers may be written more than once (a variable is a register); the optimiser
//! builds SSA form from this for its analyses (ssa.rs, `nunnc ir --ssa`).

use crate::runtime::Value;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrTy {
    I64,
    F64,
    Bool,
    Val,
}

impl fmt::Display for IrTy {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            IrTy::I64 => "i64",
            IrTy::F64 => "f64",
            IrTy::Bool => "bool",
            IrTy::Val => "val",
        })
    }
}

pub type Reg = usize;
pub type BlockId = usize;

/// How a value is checked when it arrives at a declared type, and how the
/// mistake is described: who = "'x'", "'r' in area()", "the result of f()".
#[derive(Debug, Clone)]
pub struct TypeCheck {
    pub typ: String,
    pub name: String,
    pub who: Option<String>,
}

/// A list or map changed in place, whose declared type checks what goes in:
/// either known when compiling, or the declared type of a record's field.
#[derive(Debug, Clone)]
pub struct Container {
    pub typ: Option<String>,
    pub field_of: Option<(Reg, String)>,
    pub place: String,
}

/// A record type: its name and fields (name, declared type, function giving the default).
#[derive(Debug, Clone)]
pub struct RecordType {
    pub name: String,
    pub fields: Vec<(String, String, Option<usize>)>,
}

#[derive(Debug, Clone)]
pub enum Inst {
    ConstI(Reg, i64),
    ConstF(Reg, f64),
    ConstB(Reg, bool),
    ConstV(Reg, Value),
    /// dst = src, same type
    Copy(Reg, Reg),
    /// dst = a copy of src that shares nothing (value semantics for lists)
    Own(Reg, Reg),
    /// typed -> val
    Box(Reg, Reg),
    /// val -> typed; the runtime checks the value really has that type
    Unbox(Reg, Reg, Option<TypeCheck>, usize),
    IntToF64(Reg, Reg),
    /// + - * % on i64, overflow and division by zero checked; also the built-ins that take
    /// two whole numbers (bit_and, shift_left, wrap_add, ...) and floor_div, int_div:
    /// floor(a / b), int(a / b)
    BinI(Reg, &'static str, Reg, Reg, usize),
    /// + - * / % ^ on f64
    BinF(Reg, &'static str, Reg, Reg, usize),
    /// == != < <= > >= on i64 / f64 / bool
    CmpI(Reg, &'static str, Reg, Reg),
    CmpF(Reg, &'static str, Reg, Reg),
    CmpB(Reg, &'static str, Reg, Reg),
    Not(Reg, Reg),
    NegI(Reg, Reg, usize),
    NegF(Reg, Reg),
    /// any operator on runtime values
    BinV(Reg, String, Reg, Reg, usize),
    NegV(Reg, Reg, usize),
    /// val -> bool, which must be true or false
    Truthy(Reg, Reg, usize),
    MakeList(Reg, Vec<Reg>),
    Range(Reg, Reg, Reg, usize),
    /// dst = the items a for loop goes through (a list)
    Items(Reg, Reg, usize),
    /// dst = len of a list known to be a list
    Len(Reg, Reg),
    Index(Reg, Reg, Reg, usize),
    /// obj[idx] = value, for lists and maps
    SetIndex(Reg, Reg, Reg, Option<Container>, usize),
    /// push(list, value)
    Push(Reg, Reg, Option<Container>, usize),
    /// dst = an empty map
    NewMap(Reg),
    /// a map key must be text or a number
    CheckKey(Reg, usize),
    /// remove(map, key)
    Remove(Reg, Reg, usize),
    MakeRec(Reg, usize, Vec<Reg>),
    GetField(Reg, Reg, String, usize),
    SetField(Reg, String, Reg, usize),
    /// runs a module's top level, the first time it is imported
    Import(usize),
    /// value must match a declared type (for values kept as `val`)
    CheckType(Reg, TypeCheck, usize),
    /// dst = src checked against a declared tensor type, stored as its number type
    CheckConv(Reg, Reg, TypeCheck, usize),
    GlobalGet(Reg, usize, usize),
    GlobalSet(usize, Reg),
    Call(Reg, usize, Vec<Reg>, usize),
    CallBuiltin(Reg, &'static str, Vec<Reg>, usize),
    /// call a function value (fn or built-in held in a val)
    CallVal(Reg, Reg, Vec<Reg>, usize),
    FnRef(Reg, usize),
    /// a function with a declared result reached its end without return
    NoResult(String, String),
    /// counts the passes of a while loop and stops it after 10 million
    LoopGuard(Reg, usize),
    /// dst = src to a unit (dimensions, label, scale)
    Convert(Reg, Reg, crate::types::Dims, String, f64, usize),
    /// counts an allocation against the running tasks' memory budgets; only emitted
    /// when the program has tasks. With a condition, only when that bool is true.
    Charge(ChargeKind, Option<Reg>, usize),
    /// dst = obj is a map that does not have key yet (setting it will grow the map)
    NewKey(Reg, Reg, Reg),
    /// opens a task's memory region: name, memory budget and latency limit (each a
    /// val with its contract's line), power mode
    TaskEnter(String, Option<(Reg, usize)>, Option<(Reg, usize)>, Option<&'static str>),
    /// closes the innermost region; checks the latency limit against the call line
    TaskLeave,
    /// dst = a new cell holding src (a variable a nested function shares)
    NewCell(Reg, Reg),
    /// dst = what the cell holds
    CellGet(Reg, Reg),
    /// the cell now holds the value
    CellSet(Reg, Reg),
    /// dst = function #n as a value, with the cells it shares
    Closure(Reg, usize, Vec<Reg>),
}

/// What an allocation costs, in the interpreter's memory model.
#[derive(Debug, Clone, Copy)]
pub enum ChargeKind {
    /// a fixed number of bytes (a list or map literal, a record, a push)
    Fixed(usize),
    /// a copy made by `own`: the size of the list, map or record
    Owned(Reg),
    /// a new list (range)
    List(Reg),
    /// the result of an operator, when it is a list, text or tensor
    Result(Reg),
    /// a new tensor made by a built-in
    Made(Reg),
    /// the list a..b would be (two i64 registers), for loops that never build it
    Span(Reg, Reg),
}

impl ChargeKind {
    pub fn reg(&self) -> Option<Reg> {
        match self {
            ChargeKind::Fixed(_) => None,
            ChargeKind::Owned(r) | ChargeKind::List(r) | ChargeKind::Result(r) | ChargeKind::Made(r) => Some(*r),
            ChargeKind::Span(..) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Term {
    Jmp(BlockId),
    Br(Reg, BlockId, BlockId),
    Ret(Option<Reg>),
}

#[derive(Debug, Clone)]
pub struct Block {
    pub insts: Vec<Inst>,
    pub term: Term,
}

#[derive(Debug, Clone)]
pub struct Func {
    pub name: String,
    /// the module file it comes from (name, source), for error messages
    pub file: Option<(String, String)>,
    pub params: Vec<Reg>,
    /// each parameter's name and declared type, for calls through a function value
    pub param_decls: Vec<(String, Option<String>)>,
    /// a nested function's first parameters are the cells it shares with the code
    /// around it (given by its closure value, not by the caller)
    pub captures: usize,
    /// a task (prints as <task name>)
    pub task: bool,
    pub ret: IrTy,
    pub regs: Vec<IrTy>,
    pub blocks: Vec<Block>,
}

#[derive(Debug, Clone)]
pub struct Global {
    pub name: String,
    pub ty: IrTy,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub funcs: Vec<Func>,
    pub globals: Vec<Global>,
    pub records: Vec<RecordType>,
}

impl Inst {
    /// Calls `f` on every register the instruction names: first the ones it reads
    /// (`false`), then the one it writes (`true`). A loop guard reads and writes its
    /// counter, so it is visited twice. Used to rename registers (SSA form).
    pub fn visit_regs(&mut self, f: &mut dyn FnMut(&mut Reg, bool)) {
        use Inst::*;
        let field = |k: &mut Option<Container>, f: &mut dyn FnMut(&mut Reg, bool)| {
            if let Some(Container { field_of: Some((o, _)), .. }) = k {
                f(o, false);
            }
        };
        match self {
            ConstI(d, _) | ConstF(d, _) | ConstB(d, _) | ConstV(d, _) | NewMap(d) | FnRef(d, _) => f(d, true),
            Copy(d, s) | Own(d, s) | Box(d, s) | Unbox(d, s, _, _) | IntToF64(d, s) | Not(d, s) | NegI(d, s, _)
            | NegF(d, s) | NegV(d, s, _) | Truthy(d, s, _) | Items(d, s, _) | Len(d, s) | Convert(d, s, _, _, _, _)
            | GetField(d, s, _, _) | CheckConv(d, s, _, _) | NewCell(d, s) | CellGet(d, s) => {
                f(s, false);
                f(d, true);
            }
            BinI(d, _, a, b, _) | BinF(d, _, a, b, _) | CmpI(d, _, a, b) | CmpF(d, _, a, b) | CmpB(d, _, a, b)
            | BinV(d, _, a, b, _) | Range(d, a, b, _) | Index(d, a, b, _) | NewKey(d, a, b) => {
                f(a, false);
                f(b, false);
                f(d, true);
            }
            MakeList(d, xs) | MakeRec(d, _, xs) | Call(d, _, xs, _) | CallBuiltin(d, _, xs, _) | Closure(d, _, xs) => {
                for x in xs.iter_mut() {
                    f(x, false);
                }
                f(d, true);
            }
            CallVal(d, fv, xs, _) => {
                for x in xs.iter_mut() {
                    f(x, false);
                }
                f(fv, false);
                f(d, true);
            }
            GlobalGet(d, _, _) => f(d, true),
            CheckType(s, _, _) | GlobalSet(_, s) | CheckKey(s, _) => f(s, false),
            Remove(a, b, _) | SetField(a, _, b, _) | CellSet(a, b) => {
                f(a, false);
                f(b, false);
            }
            SetIndex(a, b, c, k, _) => {
                f(a, false);
                f(b, false);
                f(c, false);
                field(k, f);
            }
            Push(a, b, k, _) => {
                f(a, false);
                f(b, false);
                field(k, f);
            }
            LoopGuard(g, _) => {
                f(g, false);
                f(g, true);
            }
            Charge(k, c, _) => {
                match k {
                    ChargeKind::Owned(r) | ChargeKind::List(r) | ChargeKind::Result(r) | ChargeKind::Made(r) => f(r, false),
                    ChargeKind::Span(a, b) => {
                        f(a, false);
                        f(b, false);
                    }
                    ChargeKind::Fixed(_) => {}
                }
                if let Some(c) = c {
                    f(c, false);
                }
            }
            TaskEnter(_, b, l, _) => {
                if let Some((r, _)) = b {
                    f(r, false);
                }
                if let Some((r, _)) = l {
                    f(r, false);
                }
            }
            Import(_) | NoResult(..) | TaskLeave => {}
        }
    }
}

// ------------------------------------------------------------------ text form

fn r(x: &Reg) -> String {
    format!("%{}", x)
}

fn regs(xs: &[Reg]) -> String {
    xs.iter().map(r).collect::<Vec<_>>().join(", ")
}

impl fmt::Display for Inst {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        use Inst::*;
        match self {
            ConstI(d, v) => write!(f, "{} = const.i64 {}", r(d), v),
            ConstF(d, v) => write!(f, "{} = const.f64 {:?}", r(d), v),
            ConstB(d, v) => write!(f, "{} = const.bool {}", r(d), v),
            ConstV(d, v) => write!(f, "{} = const.val {}", r(d), crate::runtime::show_inner(v)),
            Copy(d, s) => write!(f, "{} = {}", r(d), r(s)),
            Own(d, s) => write!(f, "{} = own {}", r(d), r(s)),
            Box(d, s) => write!(f, "{} = box {}", r(d), r(s)),
            Unbox(d, s, c, _) => write!(f, "{} = unbox {}{}", r(d), r(s),
                                        c.as_ref().map(|c| format!(" as {}", c.typ)).unwrap_or_default()),
            IntToF64(d, s) => write!(f, "{} = i64.to.f64 {}", r(d), r(s)),
            BinI(d, op, a, b, _) => write!(f, "{} = {}.i64 {}, {}", r(d), opname(op), r(a), r(b)),
            BinF(d, op, a, b, _) => write!(f, "{} = {}.f64 {}, {}", r(d), opname(op), r(a), r(b)),
            CmpI(d, op, a, b) => write!(f, "{} = {}.i64 {}, {}", r(d), opname(op), r(a), r(b)),
            CmpF(d, op, a, b) => write!(f, "{} = {}.f64 {}, {}", r(d), opname(op), r(a), r(b)),
            CmpB(d, op, a, b) => write!(f, "{} = {}.bool {}, {}", r(d), opname(op), r(a), r(b)),
            Not(d, s) => write!(f, "{} = not {}", r(d), r(s)),
            NegI(d, s, _) => write!(f, "{} = neg.i64 {}", r(d), r(s)),
            NegF(d, s) => write!(f, "{} = neg.f64 {}", r(d), r(s)),
            BinV(d, op, a, b, _) => write!(f, "{} = {}.val {}, {}", r(d), opname(op), r(a), r(b)),
            NegV(d, s, _) => write!(f, "{} = neg.val {}", r(d), r(s)),
            Truthy(d, s, _) => write!(f, "{} = truthy {}", r(d), r(s)),
            MakeList(d, xs) => write!(f, "{} = list [{}]", r(d), regs(xs)),
            Range(d, a, b, _) => write!(f, "{} = range {}, {}", r(d), r(a), r(b)),
            Items(d, s, _) => write!(f, "{} = items {}", r(d), r(s)),
            Len(d, s) => write!(f, "{} = len {}", r(d), r(s)),
            Index(d, a, i, _) => write!(f, "{} = index {}, {}", r(d), r(a), r(i)),
            SetIndex(a, i, v, _, _) => write!(f, "setindex {}, {}, {}", r(a), r(i), r(v)),
            Push(a, v, _, _) => write!(f, "push {}, {}", r(a), r(v)),
            CheckType(s, c, _) => write!(f, "check {} as {}", r(s), c.typ),
            CheckConv(d, s, c, _) => write!(f, "{} = check {} as {}", r(d), r(s), c.typ),
            GlobalGet(d, g, _) => write!(f, "{} = global @{}", r(d), g),
            GlobalSet(g, s) => write!(f, "global @{} = {}", g, r(s)),
            Call(d, func, args, _) => write!(f, "{} = call #{}({})", r(d), func, regs(args)),
            CallBuiltin(d, name, args, _) => write!(f, "{} = call {}({})", r(d), name, regs(args)),
            CallVal(d, fv, args, _) => write!(f, "{} = call {}({})", r(d), r(fv), regs(args)),
            FnRef(d, func) => write!(f, "{} = fn #{}", r(d), func),
            NoResult(name, _) => write!(f, "fail {}() ended without a result", name),
            LoopGuard(g, _) => write!(f, "loopguard {}", r(g)),
            NewMap(d) => write!(f, "{} = map {{}}", r(d)),
            CheckKey(k, _) => write!(f, "checkkey {}", r(k)),
            Remove(m, k, _) => write!(f, "remove {}, {}", r(m), r(k)),
            MakeRec(d, t, xs) => write!(f, "{} = record #{}({})", r(d), t, regs(xs)),
            GetField(d, o, name, _) => write!(f, "{} = field {}.{}", r(d), r(o), name),
            SetField(o, name, v, _) => write!(f, "setfield {}.{} = {}", r(o), name, r(v)),
            Import(init) => write!(f, "import #{}", init),
            Convert(d, s, _, label, _, _) => write!(f, "{} = to {} {}", r(d), r(s), label),
            Charge(k, c, _) => {
                let what = match k {
                    ChargeKind::Fixed(n) => format!("{}", n),
                    ChargeKind::Owned(x) => format!("owned {}", r(x)),
                    ChargeKind::List(x) => format!("list {}", r(x)),
                    ChargeKind::Result(x) => format!("result {}", r(x)),
                    ChargeKind::Made(x) => format!("made {}", r(x)),
                    ChargeKind::Span(a, b) => format!("range {}, {}", r(a), r(b)),
                };
                write!(f, "charge {}{}", what, c.map(|c| format!(" if {}", r(&c))).unwrap_or_default())
            }
            NewKey(d, m, k) => write!(f, "{} = newkey {}, {}", r(d), r(m), r(k)),
            TaskEnter(name, b, l, p) => {
                let mut parts = vec![];
                if let Some((x, _)) = b {
                    parts.push(format!("memory {}", r(x)));
                }
                if let Some((x, _)) = l {
                    parts.push(format!("latency {}", r(x)));
                }
                if let Some(p) = p {
                    parts.push(format!("power {}", p));
                }
                write!(f, "task.enter {}{}{}", name, if parts.is_empty() { "" } else { " " }, parts.join(", "))
            }
            TaskLeave => write!(f, "task.leave"),
            NewCell(d, v) => write!(f, "{} = cell {}", r(d), r(v)),
            CellGet(d, c) => write!(f, "{} = cell.get {}", r(d), r(c)),
            CellSet(c, v) => write!(f, "cell.set {}, {}", r(c), r(v)),
            Closure(d, func, cells) => write!(f, "{} = closure #{}({})", r(d), func, regs(cells)),
        }
    }
}

fn opname(op: &str) -> &str {
    match op {
        "+" => "add",
        "-" => "sub",
        "*" => "mul",
        "/" => "div",
        "%" => "mod",
        "^" => "pow",
        "==" => "eq",
        "!=" => "ne",
        "<" => "lt",
        "<=" => "le",
        ">" => "gt",
        ">=" => "ge",
        "·" => "dot",
        other => other,
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for (i, g) in self.globals.iter().enumerate() {
            writeln!(f, "global @{} {}: {}", i, g.name, g.ty)?;
        }
        for (i, rec) in self.records.iter().enumerate() {
            let fields: Vec<String> = rec.fields.iter().map(|(n, t, _)| format!("{}: {}", n, t)).collect();
            writeln!(f, "record #{} {} {{ {} }}", i, rec.name, fields.join(", "))?;
        }
        for (i, func) in self.funcs.iter().enumerate() {
            let params: Vec<String> = func.params.iter().map(|p| format!("%{}: {}", p, func.regs[*p])).collect();
            writeln!(f, "\nfn #{} {}({}) -> {} {{", i, func.name, params.join(", "), func.ret)?;
            for (b, block) in func.blocks.iter().enumerate() {
                writeln!(f, "b{}:", b)?;
                for inst in &block.insts {
                    writeln!(f, "    {}", inst)?;
                }
                match &block.term {
                    Term::Jmp(t) => writeln!(f, "    jmp b{}", t)?,
                    Term::Br(c, a, b) => writeln!(f, "    br %{}, b{}, b{}", c, a, b)?,
                    Term::Ret(Some(v)) => writeln!(f, "    ret %{}", v)?,
                    Term::Ret(None) => writeln!(f, "    ret")?,
                }
            }
            writeln!(f, "}}")?;
        }
        Ok(())
    }
}
