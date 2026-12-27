//! x86-64 code generation (System V: Linux and BSD).
//!
//! Whole numbers, decimals and true/false (`i64`, `f64`, `bool` registers) become
//! plain machine instructions. Values whose type is only known while running (`val`
//! registers: text, lists, maps, records, quantities) are pointers handled by the
//! runtime library (libnunn_rt, the same runtime.rs the IR machine uses, through
//! capi.rs). Printing and errors go through runtime/nunn_rt.c, so a native program
//! prints exactly what the interpreter prints.
//!
//! Every virtual register lives in a stack slot; each instruction loads its operands
//! into rax/rcx or xmm0/xmm1 and stores the result. A `val` slot owns its value: it is
//! dropped when overwritten and when the function returns.
//!
//! Values that are only printed or passed to a maths built-in are never boxed
//! ("lazy"): `print("x =", x)` with an i64 x prints straight from the register.

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::Value;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// What a lazy `val` register stands for.
#[derive(Clone, Debug)]
pub(crate) enum Origin {
    Text(String),
    None,
    /// a typed register that would be boxed
    Boxed(Reg, IrTy),
    /// the result of a maths built-in, kept as a machine number in this register's slot
    Native,
    /// a / b on two whole numbers: whole when exact, else a decimal
    IntDiv(Reg, Reg, usize),
}

pub(crate) const MATH: [&str; 8] = ["sqrt", "sin", "cos", "tan", "exp", "log", "floor", "ceil"];

struct Gen<'a> {
    m: &'a Module,
    /// the program's folder: file paths start here
    root: String,
    out: String,
    strings: Vec<String>,
    label: usize,
}

struct Ctx {
    saved_line: String,
    retval: String,
    scratch: usize,
    dims: usize,
}

pub(crate) fn unsupported(what: String) -> NunnError {
    NunnError::new(format!("the native code generator cannot build {} yet", what), 0)
        .hint("run the program with: nunnc run")
}

const INT_ARGS: [&str; 6] = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

thread_local! {
    /// The function being generated: which IR registers live in machine registers.
    static IN_REG: std::cell::RefCell<HashMap<Reg, String>> = std::cell::RefCell::new(HashMap::new());
    /// Comparisons whose result only decides the branch right after them: no setcc.
    static FUSED: std::cell::RefCell<HashSet<Reg>> = std::cell::RefCell::new(HashSet::new());
}

/// Where an IR register lives: a callee-saved machine register, or its stack slot.
fn slot(r: Reg) -> String {
    if let Some(m) = IN_REG.with(|m| m.borrow().get(&r).cloned()) {
        return m;
    }
    format!("-{}(%rbp)", (r + 1) * 8)
}

/// Callee-saved registers, which calls (to the runtime or to Nunn functions) keep.
const SAVED: [&str; 5] = ["%rbx", "%r12", "%r13", "%r14", "%r15"];

/// Whole-number constants that need no register: every use reads them with an
/// instruction that takes an immediate (mov, add, sub, imul, cmp).
pub(crate) fn constants(f: &Func, live: &[bool], lazy: &HashMap<Reg, Origin>) -> HashMap<Reg, i64> {
    let mut defs: HashMap<Reg, usize> = HashMap::new();
    let mut value: HashMap<Reg, i64> = HashMap::new();
    let mut bad: HashSet<Reg> = f.params.iter().copied().collect();
    for (b, block) in f.blocks.iter().enumerate() {
        if !live[b] {
            continue;
        }
        for inst in &block.insts {
            for w in writes(inst) {
                *defs.entry(w).or_default() += 1;
            }
            if let Inst::ConstI(d, v) = inst {
                if i32::try_from(*v).is_ok() {
                    value.insert(*d, *v);
                }
            }
            let fine = match inst {
                Inst::BinI(..) | Inst::CmpI(..) | Inst::Copy(..) | Inst::Call(..) => true,
                Inst::Box(d, _) => !lazy.contains_key(d),
                Inst::Charge(ChargeKind::Span(..), ..) => true,
                _ => false,
            };
            if !fine {
                bad.extend(reads(inst));
            }
        }
        if let Term::Br(r, _, _) = &block.term {
            bad.insert(*r);
        }
    }
    value.retain(|r, _| defs.get(r) == Some(&1) && !bad.contains(r) && f.regs[*r] == IrTy::I64);
    value
}

/// Comparisons used only by the branch that ends their block.
pub(crate) fn fusable(f: &Func, live: &[bool]) -> HashSet<Reg> {
    let mut uses: HashMap<Reg, usize> = HashMap::new();
    for (b, block) in f.blocks.iter().enumerate() {
        if !live[b] {
            continue;
        }
        for inst in &block.insts {
            for r in reads(inst).into_iter().chain(writes(inst)) {
                *uses.entry(r).or_default() += 1;
            }
        }
        if let Term::Br(r, _, _) | Term::Ret(Some(r)) = &block.term {
            *uses.entry(*r).or_default() += 1;
        }
    }
    let mut out = HashSet::new();
    for (b, block) in f.blocks.iter().enumerate() {
        if !live[b] {
            continue;
        }
        if let (Some(Inst::CmpI(d, ..)), Term::Br(c, _, _)) = (block.insts.last(), &block.term) {
            if d == c && uses.get(d) == Some(&2) {
                out.insert(*d);
            }
        }
    }
    out
}

/// Register allocation, simplest useful form: the whole-number and true/false IR
/// registers used most (inside loops counting more) get a callee-saved machine
/// register for the whole function; the rest stay in stack slots.
pub(crate) fn allocate(f: &Func, live: &[bool], skip: &HashSet<Reg>, saved: &[&str]) -> HashMap<Reg, String> {
    // loop depth of each block, from the jumps that go back
    let mut depth = vec![0u32; f.blocks.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        if !live[b] {
            continue;
        }
        let targets = match &block.term {
            Term::Jmp(t) => vec![*t],
            Term::Br(_, t, e) => vec![*t, *e],
            Term::Ret(_) => vec![],
        };
        for t in targets {
            if t <= b {
                for d in depth.iter_mut().take(b + 1).skip(t) {
                    *d += 1;
                }
            }
        }
    }
    let mut weight: HashMap<Reg, u64> = HashMap::new();
    for (b, block) in f.blocks.iter().enumerate() {
        if !live[b] {
            continue;
        }
        let w = 8u64.pow(depth[b].min(6));
        let mut touch = |r: Reg| {
            if matches!(f.regs[r], IrTy::I64 | IrTy::Bool) && !skip.contains(&r) {
                *weight.entry(r).or_default() += w;
            }
        };
        for inst in &block.insts {
            for r in reads(inst).into_iter().chain(writes(inst)) {
                touch(r);
            }
        }
        if let Term::Br(r, _, _) | Term::Ret(Some(r)) = &block.term {
            touch(*r);
        }
    }
    for p in &f.params {
        if matches!(f.regs[*p], IrTy::I64 | IrTy::Bool) {
            *weight.entry(*p).or_default() += 1;
        }
    }
    let mut ranked: Vec<(Reg, u64)> = weight.into_iter().filter(|(_, w)| *w > 1).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.into_iter().take(saved.len()).enumerate().map(|(i, (r, _))| (r, saved[i].to_string())).collect()
}

pub fn generate(m: &Module, src: &str, root: &str) -> Result<String, NunnError> {
    let mut g = Gen { m, out: String::new(), strings: vec![], label: 0, root: root.to_string() };
    g.out.push_str("    .text\n");
    for (i, f) in m.funcs.iter().enumerate() {
        g.function(i, f)?;
    }
    // functions used as values get a boxed entry, called by gn_v_callval
    let referenced: Vec<usize> = (0..m.funcs.len())
        .filter(|&i| m.funcs.iter().any(|f| f.blocks.iter().any(|b| b.insts.iter().any(|x| {
            matches!(x, Inst::FnRef(_, k) | Inst::Closure(_, k, _) if *k == i)
        }))))
        .collect();
    for &i in &referenced {
        g.boxed_entry(i, &m.funcs[i])?;
    }
    data_section(&mut g.out, &mut g.strings, m, &referenced, src, ".quad");
    g.out.push_str("    .section .note.GNU-stack,\"\",@progbits\n");
    Ok(g.out)
}

/// Interns a string constant; gives its label.
pub(crate) fn intern(strings: &mut Vec<String>, s: &str) -> String {
    if let Some(i) = strings.iter().position(|x| x == s) {
        return format!("gn_str{}", i);
    }
    strings.push(s.to_string());
    format!("gn_str{}", strings.len() - 1)
}

/// The data every native program carries, the same on every machine: globals, function
/// signatures, record types, the source lines (for error messages) and the strings.
pub(crate) fn data_section(out: &mut String, strings: &mut Vec<String>, m: &Module, referenced: &[usize], src: &str, ptr: &str) {
    data_section_for(out, strings, m, referenced, src, ptr, false)
}

/// The data section for 32-bit ARM (EABI), where a 64-bit number inside a structure is
/// 8-byte aligned (on 32-bit x86 it is 4-byte aligned).
pub(crate) fn data_section_eabi(out: &mut String, strings: &mut Vec<String>, m: &Module, referenced: &[usize], src: &str) {
    data_section_for(out, strings, m, referenced, src, ".long", true)
}

fn data_section_for(out: &mut String, strings: &mut Vec<String>, m: &Module, referenced: &[usize], src: &str, ptr: &str,
                    eabi: bool) {
    // the padding EABI wants before a 64-bit field that follows an address
    let pad = if eabi { "\n    .p2align 3" } else { "" };
    // `ptr` is the directive for an address: .quad on 64-bit machines, .long on 32-bit
    // data: globals and their "has a value" flags, record types, strings, the source
    out.push_str("\n    .data\n    .p2align 3\n");
    for i in 0..m.globals.len() {
        let _ = writeln!(out, "gn_g{}: .quad 0\ngn_ginit{}: .quad 0", i, i);
    }
    for (i, f) in m.funcs.iter().enumerate() {
        if f.file.is_some() {
            let _ = writeln!(out, "gn_imported{}: .quad 0", i);
        }
    }
    // signatures of functions used as values: name, parameter count and types, entry
    for &i in referenced {
        let f = &m.funcs[i];
        let code = |t: IrTy| match t {
            IrTy::Val => 0,
            IrTy::I64 => 1,
            IrTy::F64 => 2,
            IrTy::Bool => 3,
        };
        let types: Vec<String> = f.params.iter().map(|p| code(f.regs[*p]).to_string()).collect();
        let nm = intern(strings, &f.name);
        let names: Vec<String> = f.param_decls.iter().map(|(p, _)| intern(strings, p)).collect();
        let decls: Vec<String> = f.param_decls.iter().map(|(_, d)| match d {
            Some(t) => intern(strings, t),
            None => "0".to_string(),
        }).collect();
        let list = |v: Vec<String>| if v.is_empty() { "0".to_string() } else { v.join(", ") };
        let _ = writeln!(out, "    .p2align 3\ngn_ptypes{}: .quad {}", i, list(types));
        let _ = writeln!(out, "gn_pnames{}: {} {}", i, ptr, list(names));
        let _ = writeln!(out, "gn_pdecls{}: {} {}", i, ptr, list(decls));
        let _ = writeln!(out, "    .p2align 3\ngn_sig{}: {p} {}{pad}\n    .quad {}\n    {p} gn_ptypes{}, gn_b{}, gn_pnames{}, gn_pdecls{}{pad}\n    .quad {}", i, nm,
                         f.params.len(), i, i, i, i, f.captures, p = ptr, pad = pad);
    }
    let names: Vec<String> = m.funcs.iter().map(|f| intern(strings, &f.name)).collect();
    let _ = writeln!(out, "gn_fn_names: {} {}", ptr, names.join(", "));
    let _ = writeln!(out, "    .p2align 3\ngn_fn_tasks: .quad {}",
                     m.funcs.iter().map(|f| (f.task as i64).to_string()).collect::<Vec<_>>().join(", "));
    out.push_str("    .p2align 3\n    .globl gn_fn_sigs\ngn_fn_sigs:\n");
    for i in 0..m.funcs.len() {
        if referenced.contains(&i) {
            let _ = writeln!(out, "    {} gn_sig{}", ptr, i);
        } else {
            let _ = writeln!(out, "    {} 0", ptr);
        }
    }
    for (i, rec) in m.records.iter().enumerate() {
        let names: Vec<String> = rec.fields.iter().map(|(n, _, _)| intern(strings, n)).collect();
        let types: Vec<String> = rec.fields.iter().map(|(_, t, _)| intern(strings, t)).collect();
        let join = |v: Vec<String>| if v.is_empty() { "0".to_string() } else { v.join(", ") };
        let _ = writeln!(out, "gn_recnames{}: {} {}", i, ptr, join(names));
        let _ = writeln!(out, "gn_rectypes{}: {} {}", i, ptr, join(types));
    }
    let lines: Vec<&str> = src.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        let _ = writeln!(out, "gn_line{}: .asciz \"{}\"", i, escape(l));
    }
    out.push_str("    .p2align 3\n    .globl gn_src_lines\ngn_src_lines:\n");
    for i in 0..lines.len() {
        let _ = writeln!(out, "    {} gn_line{}", ptr, i);
    }
    let _ = writeln!(out, "    .p2align 3\n    .globl gn_src_count\ngn_src_count: .quad {}", lines.len());
    // each imported module's name and lines, for its mistakes
    for (i, f) in m.funcs.iter().enumerate() {
        let Some((name, text)) = &f.file else { continue };
        if !m.funcs.iter().any(|g| g.blocks.iter().any(|b| b.insts.iter().any(|x| matches!(x, Inst::Import(k) if *k == i)))) {
            continue;
        }
        let mlines: Vec<&str> = text.lines().collect();
        for (j, l) in mlines.iter().enumerate() {
            let _ = writeln!(out, "gn_m{}_line{}: .asciz \"{}\"", i, j, escape(l));
        }
        let _ = writeln!(out, "    .p2align 3\ngn_m{}_lines:", i);
        for j in 0..mlines.len() {
            let _ = writeln!(out, "    {} gn_m{}_line{}", ptr, i, j);
        }
        let nm = intern(strings, name);
        let _ = writeln!(out, "    .p2align 3\ngn_file{}: {p} {}, gn_m{}_lines\n    .quad {}", i, nm, i, mlines.len(), p = ptr);
    }
    for i in 0..strings.len() {
        let s = escape(&strings[i]);
        let _ = writeln!(out, "gn_str{}: .asciz \"{}\"", i, s);
    }
}

pub(crate) fn escape(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            32..=126 => out.push(b as char),
            _ => {
                let _ = write!(out, "\\{:03o}", b);
            }
        }
    }
    out
}

pub(crate) fn reachable(f: &Func) -> Vec<bool> {
    let mut seen = vec![false; f.blocks.len()];
    let mut todo = vec![0];
    while let Some(b) = todo.pop() {
        if seen[b] {
            continue;
        }
        seen[b] = true;
        match &f.blocks[b].term {
            Term::Jmp(t) => todo.push(*t),
            Term::Br(_, a, c) => {
                todo.push(*a);
                todo.push(*c);
            }
            Term::Ret(_) => {}
        }
    }
    seen
}

/// The registers an instruction reads.
pub(crate) fn reads(i: &Inst) -> Vec<Reg> {
    use Inst::*;
    let field = |k: &Option<Container>| match k {
        Some(Container { field_of: Some((o, _)), .. }) => vec![*o],
        _ => vec![],
    };
    match i {
        Copy(_, s) | Own(_, s) | Box(_, s) | Unbox(_, s, _, _) | IntToF64(_, s) | Not(_, s) | NegI(_, s, _)
        | NegF(_, s) | NegV(_, s, _) | Truthy(_, s, _) | Items(_, s, _) | Len(_, s) | CheckType(s, _, _)
        | GlobalSet(_, s) | CheckKey(s, _) | Convert(_, s, _, _, _, _) | GetField(_, s, _, _)
        | CheckConv(_, s, _, _) => vec![*s],
        BinI(_, _, a, b, _) | BinF(_, _, a, b, _) | CmpI(_, _, a, b) | CmpF(_, _, a, b) | CmpB(_, _, a, b)
        | BinV(_, _, a, b, _) | Range(_, a, b, _) | Index(_, a, b, _) | Remove(a, b, _) | SetField(a, _, b, _) => {
            vec![*a, *b]
        }
        SetIndex(a, b, c, k, _) => [vec![*a, *b, *c], field(k)].concat(),
        Push(a, b, k, _) => [vec![*a, *b], field(k)].concat(),
        MakeList(_, xs) | MakeRec(_, _, xs) | Call(_, _, xs, _) | CallBuiltin(_, _, xs, _) => xs.clone(),
        CallVal(_, f, xs, _) => [xs.clone(), vec![*f]].concat(),
        LoopGuard(g, _) => vec![*g],
        Charge(k, c, _) => {
            let mut v: Vec<Reg> = k.reg().into_iter().chain(*c).collect();
            if let ChargeKind::Span(a, b) = k {
                v.extend([*a, *b]);
            }
            v
        }
        NewKey(_, m, k) => vec![*m, *k],
        NewCell(_, v) | CellGet(_, v) => vec![*v],
        CellSet(c, v) => vec![*c, *v],
        Closure(_, _, cells) => cells.clone(),
        TaskEnter(_, b, l, _) => b.iter().chain(l.iter()).map(|(r, _)| *r).collect(),
        _ => vec![],
    }
}

/// The registers an instruction writes.
pub(crate) fn writes(i: &Inst) -> Vec<Reg> {
    use Inst::*;
    match i {
        ConstI(d, _) | ConstF(d, _) | ConstB(d, _) | ConstV(d, _) | Copy(d, _) | Own(d, _) | Box(d, _)
        | Unbox(d, _, _, _) | IntToF64(d, _) | BinI(d, ..) | BinF(d, ..) | CmpI(d, ..) | CmpF(d, ..) | CmpB(d, ..)
        | Not(d, _) | NegI(d, ..) | NegF(d, _) | BinV(d, ..) | NegV(d, ..) | Truthy(d, ..) | MakeList(d, _)
        | Range(d, ..) | Items(d, ..) | Len(d, _) | Index(d, ..) | GlobalGet(d, ..) | Call(d, ..)
        | CallBuiltin(d, ..) | CallVal(d, ..) | FnRef(d, _) | NewMap(d) | MakeRec(d, ..) | GetField(d, ..)
        | Convert(d, ..) | NewKey(d, ..) | CheckConv(d, ..) | NewCell(d, _) | CellGet(d, _) | Closure(d, ..) => vec![*d],
        LoopGuard(g, _) => vec![*g],
        _ => vec![],
    }
}

/// The runtime's function for items that are machine numbers: gn_v_at, gn_v_at_i64, gn_v_at_f64.
pub(crate) fn typed(func: &str, t: IrTy) -> String {
    match t {
        IrTy::Val => func.to_string(),
        IrTy::F64 => format!("{}_f64", func),
        _ => format!("{}_i64", func),
    }
}

/// Which `val` registers never need to exist as boxed values: written once, and only
/// printed, passed to a maths built-in, divided as whole numbers or unboxed again.
pub(crate) fn lazy_regs(f: &Func, live: &[bool]) -> HashMap<Reg, Origin> {
    let mut lazy: HashMap<Reg, Origin> = HashMap::new();
    let mut def_count: HashMap<Reg, usize> = HashMap::new();
    let insts: Vec<&Inst> = f.blocks.iter().enumerate().filter(|(b, _)| live[*b]).flat_map(|(_, bl)| &bl.insts).collect();
    for w in insts.iter().flat_map(|i| writes(i)) {
        *def_count.entry(w).or_default() += 1;
    }
    for inst in &insts {
        let d = match inst {
            Inst::ConstV(d, Value::Text(s)) => Some((*d, Origin::Text(s.to_string()))),
            Inst::ConstV(d, Value::None) => Some((*d, Origin::None)),
            Inst::Box(d, s) if f.regs[*s] != IrTy::Val => Some((*d, Origin::Boxed(*s, f.regs[*s]))),
            Inst::BinV(d, op, a, b, line) if op == "/" => match (lazy.get(a), lazy.get(b)) {
                (Some(Origin::Boxed(x, IrTy::I64)), Some(Origin::Boxed(y, IrTy::I64))) => {
                    Some((*d, Origin::IntDiv(*x, *y, *line)))
                }
                _ => None,
            },
            Inst::CallBuiltin(d, name, args, _) if MATH.contains(name) && args.len() == 1 => match lazy.get(&args[0]) {
                Some(Origin::Boxed(_, IrTy::I64 | IrTy::F64)) => Some((*d, Origin::Native)),
                _ => None,
            },
            _ => None,
        };
        if let Some((d, o)) = d {
            // a register written more than once is a variable: keep it real (and so what is
            // worked out from it)
            if def_count[&d] == 1 && !f.params.contains(&d) {
                lazy.insert(d, o);
            }
        }
    }
    loop {
        let before = lazy.len();
        let mut drop: HashSet<Reg> = HashSet::new();
        for inst in &insts {
            for r in reads(inst) {
                let Some(o) = lazy.get(&r) else { continue };
                let ok = match inst {
                    Inst::CallBuiltin(_, "print", _, _) => true,
                    Inst::CallBuiltin(d, name, _, _) if MATH.contains(name) => {
                        matches!(o, Origin::Boxed(..)) && lazy.contains_key(d)
                    }
                    Inst::BinV(d, op, _, _, _) if op == "/" => {
                        matches!(o, Origin::Boxed(_, IrTy::I64)) && lazy.contains_key(d)
                    }
                    Inst::Unbox(_, _, None, _) => matches!(o, Origin::Native | Origin::Boxed(..)),
                    Inst::Unbox(_, _, Some(c), _) => {
                        matches!(o, Origin::IntDiv(..))
                            && ["int", "f64", "f32"].contains(&crate::types::split_type(&c.typ).0)
                    }
                    _ => false,
                };
                if !ok {
                    drop.insert(r);
                }
            }
        }
        for (b, block) in f.blocks.iter().enumerate() {
            if !live[b] {
                continue;
            }
            if let Term::Br(r, _, _) | Term::Ret(Some(r)) = &block.term {
                drop.insert(*r);
            }
        }
        for r in drop {
            lazy.remove(&r);
        }
        // an instruction that is no longer lazy needs its inputs to exist
        for inst in &insts {
            match inst {
                Inst::BinV(d, op, a, b, _) if op == "/" && !lazy.contains_key(d) => {
                    lazy.remove(a);
                    lazy.remove(b);
                }
                Inst::CallBuiltin(d, name, args, _) if MATH.contains(name) && !lazy.contains_key(d) => {
                    for a in args {
                        lazy.remove(a);
                    }
                }
                _ => {}
            }
        }
        if lazy.len() == before {
            return lazy;
        }
    }
}

impl<'a> Gen<'a> {
    fn string(&mut self, s: &str) -> String {
        if let Some(i) = self.strings.iter().position(|x| x == s) {
            return format!("gn_str{}", i);
        }
        self.strings.push(s.to_string());
        format!("gn_str{}", self.strings.len() - 1)
    }

    fn next_label(&mut self) -> String {
        self.label += 1;
        format!(".Lk{}", self.label)
    }

    fn emit(&mut self, s: &str) {
        self.out.push_str("    ");
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn here(&mut self, label: &str) {
        self.out.push_str(label);
        self.out.push_str(":\n");
    }

    /// reg = a static string's address
    fn lea_str(&mut self, s: &str, reg: &str) {
        let l = self.string(s);
        self.emit(&format!("leaq {}(%rip), {}", l, reg));
    }

    /// Code that stops the program with the interpreter's message.
    fn fail(&mut self, line: &str, msg: &str, hint: &str) {
        self.emit(&format!("movq {}, %rdi", line));
        self.lea_str(msg, "%rsi");
        self.lea_str(hint, "%rdx");
        self.emit("call gn_fail");
    }

    /// Jumps over a failure when `cond_ok` (a jcc mnemonic) holds.
    fn guard(&mut self, cond_ok: &str, line: usize, msg: &str, hint: &str) {
        let ok = self.next_label();
        self.emit(&format!("{} {}", cond_ok, ok));
        self.fail(&format!("${}", line), msg, hint);
        self.here(&ok);
    }

    fn function(&mut self, id: usize, f: &Func) -> Result<(), NunnError> {
        let live = reachable(f);
        let lazy = lazy_regs(f, &live);
        // scratch room for argument arrays
        let mut scratch = 1;
        for (b, block) in f.blocks.iter().enumerate() {
            if live[b] {
                for inst in &block.insts {
                    if let Inst::MakeList(_, xs) | Inst::MakeRec(_, _, xs) | Inst::CallBuiltin(_, _, xs, _)
                    | Inst::Call(_, _, xs, _) | Inst::CallVal(_, _, xs, _) | Inst::Closure(_, _, xs) = inst
                    {
                        scratch = scratch.max(xs.len());
                    }
                }
            }
        }
        let n = f.regs.len();
        // slots: registers, saved call line, return value, scratch array, dims array
        let scratch_off = (n + 2) * 8 + scratch * 8;
        let dims_off = scratch_off + 8 * 8;
        let save_off = dims_off + 8; // the callee-saved registers this function uses
        let frame = (save_off + 8 * SAVED.len() + 15) / 16 * 16;
        let consts = constants(f, &live, &lazy);
        let fused = fusable(f, &live);
        let skip: HashSet<Reg> = consts.keys().chain(fused.iter()).copied().collect();
        let mut regs = allocate(f, &live, &skip, &SAVED);
        let mut used: Vec<String> = regs.values().cloned().collect();
        used.sort();
        IN_REG.with(|m| *m.borrow_mut() = HashMap::new());
        for (r, v) in &consts {
            regs.insert(*r, format!("${}", v));
        }
        FUSED.with(|x| *x.borrow_mut() = fused.clone());
        let ctx = Ctx {
            saved_line: format!("-{}(%rbp)", (n + 1) * 8),
            retval: format!("-{}(%rbp)", (n + 2) * 8),
            scratch: scratch_off,
            dims: dims_off,
        };
        let name = format!("gn_f{}", id);
        let _ = writeln!(self.out, "\n    .globl {}\n{}:  # {}", name, name, f.name);
        self.emit("pushq %rbp");
        self.emit("movq %rsp, %rbp");
        self.emit(&format!("subq ${}, %rsp", frame));
        for (k, m) in used.iter().enumerate() {
            self.emit(&format!("movq {}, -{}(%rbp)", m, save_off + 8 * k));
        }
        IN_REG.with(|m| *m.borrow_mut() = regs.clone());
        for r in 0..n {
            if f.regs[r] == IrTy::Val {
                self.emit(&format!("movq $0, {}", slot(r)));
            }
        }
        self.emit("movq gn_call_line(%rip), %rax");
        self.emit(&format!("movq %rax, {}", ctx.saved_line));
        self.emit("incq gn_depth(%rip)");
        self.emit("cmpq $900, gn_depth(%rip)");
        let ok = self.next_label();
        self.emit(&format!("jle {}", ok));
        self.fail("$0", "a function called itself too many times", "check that the recursion has a stopping case");
        self.here(&ok);
        let (mut ni, mut nf) = (0, 0);
        for r in &f.params {
            if f.regs[*r] == IrTy::F64 {
                if nf >= 8 {
                    return Err(unsupported(format!("{}() with more than 8 decimal parameters", f.name)));
                }
                self.emit(&format!("movsd %xmm{}, {}", nf, slot(*r)));
                nf += 1;
            } else {
                if ni >= 6 {
                    // the 7th value on is on the stack, above the return address
                    self.emit(&format!("movq {}(%rbp), %rax", 16 + 8 * (ni - 6)));
                    self.emit(&format!("movq %rax, {}", slot(*r)));
                } else {
                    self.emit(&format!("movq {}, {}", INT_ARGS[ni], slot(*r)));
                }
                ni += 1;
            }
        }
        if id == 0 {
            let root = self.root.clone();
            self.lea_str(&root, "%rdi");
            self.emit("call gn_v_set_root");
            self.emit(&format!("movq ${}, %rdi", self.m.funcs.len()));
            self.emit("leaq gn_fn_names(%rip), %rsi");
            self.emit("leaq gn_fn_tasks(%rip), %rdx");
            self.emit("call gn_set_fn_names");
            // tell the runtime about the record types
            for (i, rec) in self.m.records.iter().enumerate() {
                self.lea_str(&rec.name.clone(), "%rdi");
                self.emit(&format!("movq ${}, %rsi", rec.fields.len()));
                self.emit(&format!("leaq gn_recnames{}(%rip), %rdx", i));
                self.emit(&format!("leaq gn_rectypes{}(%rip), %rcx", i));
                self.emit("call gn_v_record_type");
            }
        }
        for (b, block) in f.blocks.iter().enumerate() {
            if !live[b] {
                continue;
            }
            let _ = writeln!(self.out, ".L{}_{}:", id, b);
            for inst in &block.insts {
                self.inst(inst, f, &lazy, &ctx)?;
            }
            match &block.term {
                Term::Jmp(t) => self.emit(&format!("jmp .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    match block.insts.last() {
                        Some(Inst::CmpI(d, op, ..)) if d == c && fused.contains(c) => {
                            let j = match *op {
                                "==" => "je", "!=" => "jne", "<" => "jl", "<=" => "jle", ">" => "jg", _ => "jge",
                            };
                            self.emit(&format!("{} .L{}_{}", j, id, t));
                        }
                        _ => {
                            self.emit(&format!("cmpq $0, {}", slot(*c)));
                            self.emit(&format!("jne .L{}_{}", id, t));
                        }
                    }
                    self.emit(&format!("jmp .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match r {
                        Some(r) if id != 0 => {
                            self.emit(&format!("movq {}, %rax", slot(*r)));
                            self.emit(&format!("movq %rax, {}", ctx.retval));
                            if f.regs[*r] == IrTy::Val {
                                self.emit(&format!("movq $0, {}", slot(*r))); // handed to the caller
                            }
                        }
                        _ if f.ret == IrTy::Val && id != 0 => {
                            self.emit("call gn_v_none");
                            self.emit(&format!("movq %rax, {}", ctx.retval));
                        }
                        _ => self.emit(&format!("movq $0, {}", ctx.retval)),
                    }
                    self.emit(&format!("jmp .Lret{}", id));
                }
            }
        }
        // one way out: drop every value this call still owns
        self.here(&format!(".Lret{}", id));
        for r in 0..n {
            if f.regs[r] == IrTy::Val && !lazy.contains_key(&r) {
                self.emit(&format!("movq {}, %rdi", slot(r)));
                self.emit("call gn_v_drop");
            }
        }
        self.emit(&format!("movq {}, %rax", ctx.retval));
        self.emit("movq %rax, %xmm0");
        self.emit("decq gn_depth(%rip)");
        for (k, m) in used.iter().enumerate() {
            self.emit(&format!("movq -{}(%rbp), {}", save_off + 8 * k, m));
        }
        IN_REG.with(|m| m.borrow_mut().clear());
        FUSED.with(|x| x.borrow_mut().clear());
        self.emit("leave");
        self.emit("ret");
        Ok(())
    }

    /// Stores a new value (in rax) into a val register, dropping the old one.
    fn set_val(&mut self, d: Reg) {
        self.emit(&format!("movq {}, %rdi", slot(d)));
        self.emit(&format!("movq %rax, {}", slot(d)));
        self.emit("call gn_v_drop");
    }

    /// Puts the given val registers into the scratch array; rsi = its address.
    fn scratch_array(&mut self, regs: &[Reg], ctx: &Ctx, f: &Func, lazy: &HashMap<Reg, Origin>)
                     -> Result<(), NunnError> {
        for (i, r) in regs.iter().enumerate() {
            if f.regs[*r] != IrTy::Val || lazy.contains_key(r) {
                return Err(unsupported(format!("this call in {}()", f.name)));
            }
            self.emit(&format!("movq {}, %rax", slot(*r)));
            self.emit(&format!("movq %rax, -{}(%rbp)", ctx.scratch - i * 8));
        }
        self.emit(&format!("leaq -{}(%rbp), %rsi", ctx.scratch));
        Ok(())
    }

    /// Loads a container's declared type into `reg` (a string, or null).
    fn container_type(&mut self, c: &Option<Container>, reg: &str) {
        match c {
            Some(Container { typ: Some(t), .. }) => self.lea_str(&t.clone(), reg),
            Some(Container { field_of: Some((o, name)), .. }) => {
                self.emit(&format!("movq {}, %rdi", slot(*o)));
                self.lea_str(&name.clone(), "%rsi");
                self.emit("call gn_v_field_type");
                self.emit(&format!("movq %rax, {}", reg));
            }
            _ => self.emit(&format!("movq $0, {}", reg)),
        }
    }

    fn place(c: &Option<Container>) -> String {
        c.as_ref().map(|c| c.place.clone()).unwrap_or_default()
    }

    fn inst(&mut self, inst: &Inst, f: &Func, lazy: &HashMap<Reg, Origin>, ctx: &Ctx) -> Result<(), NunnError> {
        use Inst::*;
        let ty = |r: Reg| f.regs[r];
        if let Some(d) = writes(inst).first() {
            if lazy.contains_key(d) {
                // a lazy register: only maths built-ins produce code
                if let CallBuiltin(d, name, args, line) = inst {
                    return self.math(*d, name, args, *line, lazy);
                }
                return Ok(());
            }
        }
        match inst {
            ConstI(d, _) if slot(*d).starts_with('$') => {} // used as an immediate
            ConstI(d, v) => {
                self.emit(&format!("movabsq ${}, %rax", v));
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            ConstF(d, v) => {
                self.emit(&format!("movabsq ${}, %rax", v.to_bits() as i64));
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            ConstB(d, v) => self.emit(&format!("movq ${}, {}", *v as i64, slot(*d))),
            ConstV(d, v) => {
                match v {
                    Value::Text(s) => {
                        self.lea_str(&s.to_string(), "%rdi");
                        self.emit("call gn_v_text");
                    }
                    Value::None => self.emit("call gn_v_none"),
                    Value::Int(i) => {
                        self.emit(&format!("movabsq ${}, %rdi", i));
                        self.emit("call gn_v_int");
                    }
                    Value::Float(x) => {
                        self.emit(&format!("movabsq ${}, %rax", x.to_bits() as i64));
                        self.emit("movq %rax, %xmm0");
                        self.emit("call gn_v_float");
                    }
                    Value::Bool(b) => {
                        self.emit(&format!("movq ${}, %rdi", *b as i64));
                        self.emit("call gn_v_bool");
                    }
                    Value::Builtin(name) => {
                        self.lea_str(name, "%rdi");
                        self.emit("call gn_v_builtin");
                    }
                    Value::Qty(q) => {
                        for (i, p) in q.dims.iter().enumerate() {
                            self.emit(&format!("movq ${}, -{}(%rbp)", p, ctx.dims - i * 8));
                        }
                        self.emit(&format!("movabsq ${}, %rax", q.value.to_bits() as i64));
                        self.emit("movq %rax, %xmm0");
                        self.emit(&format!("leaq -{}(%rbp), %rdi", ctx.dims));
                        match &q.label {
                            Some(l) => self.lea_str(&l.to_string(), "%rsi"),
                            None => self.emit("movq $0, %rsi"),
                        }
                        self.emit(&format!("movabsq ${}, %rax", q.scale.to_bits() as i64));
                        self.emit("movq %rax, %xmm1");
                        self.emit("call gn_v_qty");
                    }
                    other => return Err(unsupported(format!("the constant {}", crate::runtime::show(other)))),
                }
                self.set_val(*d);
            }
            Copy(d, s) => {
                if ty(*s) == IrTy::Val {
                    self.emit(&format!("movq {}, %rdi", slot(*s)));
                    self.emit("call gn_v_clone");
                    self.set_val(*d);
                } else {
                    self.emit(&format!("movq {}, %rax", slot(*s)));
                    self.emit(&format!("movq %rax, {}", slot(*d)));
                }
            }
            Own(d, s) => {
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                self.emit("call gn_v_own");
                self.set_val(*d);
            }
            Box(d, s) => {
                match ty(*s) {
                    IrTy::I64 => {
                        self.emit(&format!("movq {}, %rdi", slot(*s)));
                        self.emit("call gn_v_int");
                    }
                    IrTy::Bool => {
                        self.emit(&format!("movq {}, %rdi", slot(*s)));
                        self.emit("call gn_v_bool");
                    }
                    IrTy::F64 => {
                        self.emit(&format!("movsd {}, %xmm0", slot(*s)));
                        self.emit("call gn_v_float");
                    }
                    IrTy::Val => {
                        self.emit(&format!("movq {}, %rdi", slot(*s)));
                        self.emit("call gn_v_clone");
                    }
                }
                self.set_val(*d);
            }
            Unbox(d, s, check, line) => {
                if let Some(o) = lazy.get(s).cloned() {
                    return self.unbox_lazy(*d, *s, &o, check, *line, f);
                }
                if let Some(c) = check {
                    self.check(*s, c, *line);
                }
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                if ty(*d) == IrTy::F64 {
                    self.emit("call gn_v_to_f64");
                    self.emit(&format!("movsd %xmm0, {}", slot(*d)));
                } else {
                    self.emit("call gn_v_to_i64");
                    self.emit(&format!("movq %rax, {}", slot(*d)));
                }
            }
            IntToF64(d, s) => {
                self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(*s)));
                self.emit(&format!("movsd %xmm0, {}", slot(*d)));
            }
            BinI(d, op, a, b, line) => {
                let big = "this whole number is too big for 64 bits";
                let big_hint = "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values";
                self.emit(&format!("movq {}, %rax", slot(*a)));
                match *op {
                    "+" | "-" | "*" => {
                        let ins = match *op { "+" => "addq", "-" => "subq", _ => "imulq" };
                        self.emit(&format!("{} {}, %rax", ins, slot(*b)));
                        self.guard("jno", *line, big, big_hint);
                    }
                    "%" => {
                        self.emit(&format!("movq {}, %rcx", slot(*b)));
                        self.emit("testq %rcx, %rcx");
                        self.guard("jne", *line, "division by zero", "check the divisor is not 0 before dividing");
                        // x % -1 is 0 (and idiv would trap on the smallest number)
                        let (general, done) = (self.next_label(), self.next_label());
                        self.emit("cmpq $-1, %rcx");
                        self.emit(&format!("jne {}", general));
                        self.emit("xorl %edx, %edx");
                        self.emit(&format!("jmp {}", done));
                        self.here(&general);
                        self.emit("cqto");
                        self.emit("idivq %rcx");
                        // Python: the remainder takes the divisor's sign
                        self.emit("testq %rdx, %rdx");
                        self.emit(&format!("je {}", done));
                        self.emit("movq %rdx, %rax");
                        self.emit("xorq %rcx, %rax");
                        self.emit(&format!("jns {}", done));
                        self.emit("addq %rcx, %rdx");
                        self.here(&done);
                        self.emit("movq %rdx, %rax");
                    }
                    "bit_and" | "bit_or" | "bit_xor" | "wrap_add" | "wrap_mul" => {
                        let ins = match *op {
                            "bit_and" => "andq", "bit_or" => "orq", "bit_xor" => "xorq", "wrap_add" => "addq", _ => "imulq",
                        };
                        self.emit(&format!("{} {}, %rax", ins, slot(*b)));
                    }
                    func => {
                        self.emit("movq %rax, %rdi");
                        self.emit(&format!("movq {}, %rsi", slot(*b)));
                        self.emit(&format!("movq ${}, %rdx", line));
                        self.emit(&format!("call gn_{}", func));
                    }
                }
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            BinF(d, op, a, b, line) => {
                match *op {
                    "+" | "-" | "*" | "/" => {
                        if *op == "/" {
                            self.zero_check(slot(*b), *line);
                        }
                        let ins = match *op { "+" => "addsd", "-" => "subsd", "*" => "mulsd", _ => "divsd" };
                        self.emit(&format!("movsd {}, %xmm0", slot(*a)));
                        self.emit(&format!("{} {}, %xmm0", ins, slot(*b)));
                    }
                    "%" => {
                        self.zero_check(slot(*b), *line);
                        self.emit(&format!("movsd {}, %xmm0", slot(*a)));
                        self.emit(&format!("movsd {}, %xmm1", slot(*b)));
                        self.emit("call gn_fmod");
                    }
                    "^" => {
                        self.emit(&format!("movsd {}, %xmm0", slot(*a)));
                        self.emit(&format!("movsd {}, %xmm1", slot(*b)));
                        self.emit(&format!("movq ${}, %rdi", line));
                        self.emit("call gn_pow");
                    }
                    other => return Err(unsupported(format!("the decimal operator {}", other))),
                }
                self.emit(&format!("movsd %xmm0, {}", slot(*d)));
            }
            CmpI(d, op, a, b) | CmpB(d, op, a, b) => {
                let set = match *op {
                    "==" => "sete", "!=" => "setne", "<" => "setl", "<=" => "setle", ">" => "setg", _ => "setge",
                };
                self.emit(&format!("movq {}, %rax", slot(*a)));
                self.emit(&format!("cmpq {}, %rax", slot(*b)));
                if FUSED.with(|x| x.borrow().contains(d)) {
                    return Ok(()); // the branch after it jumps on the flags
                }
                self.emit(&format!("{} %al", set));
                self.emit("movzbq %al, %rax");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            CmpF(d, op, a, b) => {
                // ucomisd: NaN compares false, except !=
                let (x, y, set) = match *op {
                    "<" => (b, a, "seta"),
                    "<=" => (b, a, "setae"),
                    ">" => (a, b, "seta"),
                    ">=" => (a, b, "setae"),
                    _ => (a, b, ""),
                };
                self.emit(&format!("movsd {}, %xmm0", slot(*x)));
                self.emit(&format!("ucomisd {}, %xmm0", slot(*y)));
                match *op {
                    "==" => {
                        self.emit("sete %al");
                        self.emit("setnp %cl");
                        self.emit("andb %cl, %al");
                    }
                    "!=" => {
                        self.emit("setne %al");
                        self.emit("setp %cl");
                        self.emit("orb %cl, %al");
                    }
                    _ => self.emit(&format!("{} %al", set)),
                }
                self.emit("movzbq %al, %rax");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            Not(d, s) => {
                self.emit(&format!("movq {}, %rax", slot(*s)));
                self.emit("xorq $1, %rax");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            NegI(d, s, line) => {
                self.emit(&format!("movq {}, %rax", slot(*s)));
                self.emit("negq %rax");
                self.guard("jno", *line, "this whole number is too big for 64 bits",
                           "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            NegF(d, s) => {
                self.emit(&format!("movq {}, %rax", slot(*s)));
                self.emit("btcq $63, %rax");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            BinV(d, op, a, b, line) => {
                self.lea_str(op, "%rdi");
                self.emit(&format!("movq {}, %rsi", slot(*a)));
                self.emit(&format!("movq {}, %rdx", slot(*b)));
                self.emit(&format!("movq ${}, %rcx", line));
                self.emit("call gn_v_binop");
                self.set_val(*d);
            }
            NegV(d, s, line) => self.call_val(*d, "gn_v_neg", &[*s], Some(*line)),
            Truthy(d, s, line) => {
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                self.emit(&format!("movq ${}, %rsi", line));
                self.emit("call gn_v_truthy");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            MakeList(d, xs) => {
                self.scratch_array(xs, ctx, f, lazy)?;
                self.emit(&format!("movq ${}, %rdi", xs.len()));
                self.emit("call gn_v_list");
                self.set_val(*d);
            }
            Range(d, a, b, line) => self.call_val(*d, "gn_v_range", &[*a, *b], Some(*line)),
            Items(d, s, line) => self.call_val(*d, "gn_v_items", &[*s], Some(*line)),
            Len(d, s) => {
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                self.emit("call gn_v_len");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            Index(d, a, i, line) if ty(*i) == IrTy::I64 => {
                let func = typed("gn_v_at", ty(*d));
                if ty(*d) == IrTy::Val {
                    self.call_val(*d, &func, &[*a, *i], Some(*line));
                } else {
                    self.call_words(&func, &[*a, *i], *line);
                    self.emit(&format!("movq %rax, {}", slot(*d)));
                }
            }
            SetIndex(a, i, v, _, line) if ty(*v) != IrTy::Val => {
                self.call_words(&typed("gn_v_set", ty(*v)), &[*a, *i, *v], *line);
            }
            Push(l, v, _, line) if ty(*v) != IrTy::Val => {
                self.call_words(&typed("gn_v_push", ty(*v)), &[*l, *v], *line);
            }
            Index(d, a, i, line) => self.call_val(*d, "gn_v_index", &[*a, *i], Some(*line)),
            SetIndex(a, i, v, c, line) => {
                self.container_type(c, "%rcx");
                self.lea_str(&Self::place(c), "%r8");
                self.emit(&format!("movq {}, %rdi", slot(*a)));
                self.emit(&format!("movq {}, %rsi", slot(*i)));
                self.emit(&format!("movq {}, %rdx", slot(*v)));
                self.emit(&format!("movq ${}, %r9", line));
                self.emit("call gn_v_setindex");
            }
            Push(l, v, c, line) => {
                self.container_type(c, "%rdx");
                self.lea_str(&Self::place(c), "%rcx");
                self.emit(&format!("movq {}, %rdi", slot(*l)));
                self.emit(&format!("movq {}, %rsi", slot(*v)));
                self.emit(&format!("movq ${}, %r8", line));
                self.emit("call gn_v_push");
            }
            CheckType(s, c, line) => self.check(*s, c, *line),
            CheckConv(d, s, c, line) => {
                self.check(*s, c, *line);
                // the same call again, now giving back the stored value
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                self.lea_str(&c.typ, "%rsi");
                self.emit("call gn_v_conv");
                self.set_val(*d);
            }
            NewMap(d) => {
                self.emit("call gn_v_map");
                self.set_val(*d);
            }
            CheckKey(k, line) => {
                self.emit(&format!("movq {}, %rdi", slot(*k)));
                self.emit(&format!("movq ${}, %rsi", line));
                self.emit("call gn_v_checkkey");
            }
            Remove(m, k, line) => {
                self.emit(&format!("movq {}, %rdi", slot(*m)));
                self.emit(&format!("movq {}, %rsi", slot(*k)));
                self.emit(&format!("movq ${}, %rdx", line));
                self.emit("call gn_v_remove");
            }
            MakeRec(d, t, xs) => {
                self.scratch_array(xs, ctx, f, lazy)?;
                self.emit(&format!("movq ${}, %rdi", t));
                self.emit("call gn_v_record");
                self.set_val(*d);
            }
            GetField(d, o, name, line) => {
                self.emit(&format!("movq {}, %rdi", slot(*o)));
                self.lea_str(name, "%rsi");
                self.emit(&format!("movq ${}, %rdx", line));
                self.emit("call gn_v_field");
                self.set_val(*d);
            }
            SetField(o, name, v, line) => {
                self.emit(&format!("movq {}, %rdi", slot(*o)));
                self.lea_str(name, "%rsi");
                self.emit(&format!("movq {}, %rdx", slot(*v)));
                self.emit(&format!("movq ${}, %rcx", line));
                self.emit("call gn_v_setfield");
            }
            Convert(d, s, dims, label, scale, line) => {
                for (i, p) in dims.iter().enumerate() {
                    self.emit(&format!("movq ${}, -{}(%rbp)", p, ctx.dims - i * 8));
                }
                self.emit(&format!("movq {}, %rdi", slot(*s)));
                self.emit(&format!("leaq -{}(%rbp), %rsi", ctx.dims));
                self.lea_str(label, "%rdx");
                self.emit(&format!("movabsq ${}, %rax", scale.to_bits() as i64));
                self.emit("movq %rax, %xmm0");
                self.emit(&format!("movq ${}, %rcx", line));
                self.emit("call gn_v_convert");
                self.set_val(*d);
            }
            CallBuiltin(d, name, args, line) => {
                if *name == "print" {
                    return self.print(args, lazy, f);
                }
                self.scratch_array(args, ctx, f, lazy)?;
                self.emit("movq %rsi, %rdx");
                self.emit(&format!("movq ${}, %rsi", args.len()));
                self.lea_str(name, "%rdi");
                self.emit(&format!("movq ${}, %rcx", line));
                self.emit("call gn_v_builtin_call");
                self.set_val(*d);
            }
            Call(d, fi, args, line) => {
                // val arguments are handed over as copies the callee owns
                let mut passed = vec![];
                for (i, a) in args.iter().enumerate() {
                    if ty(*a) == IrTy::Val {
                        self.emit(&format!("movq {}, %rdi", slot(*a)));
                        self.emit("call gn_v_clone");
                        self.emit(&format!("movq %rax, -{}(%rbp)", ctx.scratch - i * 8));
                        passed.push(format!("-{}(%rbp)", ctx.scratch - i * 8));
                    } else {
                        passed.push(slot(*a));
                    }
                }
                self.emit(&format!("movq ${}, gn_call_line(%rip)", line));
                // whole-number and val values after the 6th go on the stack, the last
                // pushed first, keeping the stack 16-byte aligned at the call
                let ints: Vec<&String> = args.iter().zip(&passed).filter(|(a, _)| ty(**a) != IrTy::F64).map(|(_, p)| p).collect();
                let on_stack = ints.len().saturating_sub(6);
                if on_stack % 2 == 1 {
                    self.emit("subq $8, %rsp");
                }
                for p in ints[6.min(ints.len())..].iter().rev() {
                    self.emit(&format!("movq {}, %rax", p));
                    self.emit("pushq %rax");
                }
                let (mut ni, mut nf) = (0, 0);
                for (a, p) in args.iter().zip(&passed) {
                    if ty(*a) == IrTy::F64 {
                        self.emit(&format!("movsd {}, %xmm{}", p, nf));
                        nf += 1;
                    } else {
                        if ni < 6 {
                            self.emit(&format!("movq {}, {}", p, INT_ARGS[ni]));
                        }
                        ni += 1;
                    }
                }
                self.emit(&format!("call gn_f{}", fi));
                if on_stack > 0 {
                    self.emit(&format!("addq ${}, %rsp", 8 * (on_stack + on_stack % 2)));
                }
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.emit(&format!("movsd %xmm0, {}", slot(*d))),
                    IrTy::Val => self.set_val(*d),
                    _ => self.emit(&format!("movq %rax, {}", slot(*d))),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let (msg, hint) = (format!("'{}' has not been declared", gl.name),
                                   format!("declare it first: let {} = ...", gl.name));
                let val = gl.ty == IrTy::Val;
                self.emit(&format!("cmpq $0, gn_ginit{}(%rip)", g));
                self.guard("jne", *line, &msg, &hint);
                if val {
                    self.emit(&format!("movq gn_g{}(%rip), %rdi", g));
                    self.emit("call gn_v_clone");
                    self.set_val(*d);
                } else {
                    self.emit(&format!("movq gn_g{}(%rip), %rax", g));
                    self.emit(&format!("movq %rax, {}", slot(*d)));
                }
            }
            GlobalSet(g, s) => {
                if self.m.globals[*g].ty == IrTy::Val {
                    self.emit(&format!("movq {}, %rdi", slot(*s)));
                    self.emit("call gn_v_clone");
                    self.emit(&format!("movq gn_g{}(%rip), %rdi", g));
                    self.emit(&format!("movq %rax, gn_g{}(%rip)", g));
                    self.emit("call gn_v_drop");
                } else {
                    self.emit(&format!("movq {}, %rax", slot(*s)));
                    self.emit(&format!("movq %rax, gn_g{}(%rip)", g));
                }
                self.emit(&format!("movq $1, gn_ginit{}(%rip)", g));
            }
            Import(init) => {
                // run the module's top level once; its mistakes name its file
                let done = self.next_label();
                self.emit(&format!("cmpq $0, gn_imported{}(%rip)", init));
                self.emit(&format!("jne {}", done));
                self.emit(&format!("movq $1, gn_imported{}(%rip)", init));
                self.emit("pushq gn_cur_file(%rip)");
                self.emit("subq $8, %rsp");
                self.emit(&format!("leaq gn_file{}(%rip), %rax", init));
                self.emit("movq %rax, gn_cur_file(%rip)");
                self.emit(&format!("call gn_f{}", init));
                self.emit("addq $8, %rsp");
                self.emit("popq gn_cur_file(%rip)");
                self.here(&done);
            }
            LoopGuard(g, line) => {
                self.emit(&format!("incq {}", slot(*g)));
                self.emit(&format!("cmpq $10000000, {}", slot(*g)));
                self.guard("jle", *line, "this loop ran 10 million times and was stopped",
                           "check that the loop condition eventually becomes false");
            }
            NewCell(d, v) => self.call_val(*d, "gn_v_cell", &[*v], None),
            CellGet(d, c) => self.call_val(*d, "gn_v_cell_get", &[*c], None),
            CellSet(c, v) => {
                self.emit(&format!("movq {}, %rdi", slot(*c)));
                self.emit(&format!("movq {}, %rsi", slot(*v)));
                self.emit("call gn_v_cell_set");
            }
            Closure(d, fi, cells) => {
                self.scratch_array(cells, ctx, f, lazy)?;
                self.emit("movq %rsi, %rdx");
                self.emit(&format!("movq ${}, %rsi", cells.len()));
                self.emit(&format!("movq ${}, %rdi", fi));
                self.emit("call gn_v_closure");
                self.set_val(*d);
            }
            FnRef(d, fi) => {
                self.emit(&format!("movq ${}, %rdi", fi));
                self.emit("call gn_v_fn");
                self.set_val(*d);
            }
            CallVal(d, fv, args, line) => {
                if lazy.contains_key(fv) {
                    return Err(unsupported(format!("this call in {}()", f.name)));
                }
                self.scratch_array(args, ctx, f, lazy)?;
                self.emit("movq %rsi, %rdx");
                self.emit(&format!("movq ${}, %rsi", args.len()));
                self.emit(&format!("movq {}, %rdi", slot(*fv)));
                self.emit(&format!("movq ${}, %rcx", line));
                self.emit("call gn_v_callval");
                self.set_val(*d);
            }
            Charge(k, cond, line) => {
                let skip = self.next_label();
                if let Some(c) = cond {
                    self.emit(&format!("cmpq $0, {}", slot(*c)));
                    self.emit(&format!("je {}", skip));
                }
                match k {
                    ChargeKind::Span(a, b) => {
                        self.emit(&format!("movq {}, %rdi", slot(*a)));
                        self.emit(&format!("movq {}, %rsi", slot(*b)));
                        self.emit(&format!("movq ${}, %rdx", line));
                        self.emit("call gn_charge_span");
                    }
                    _ => {
                        let (kind, v, n) = match k {
                            ChargeKind::Fixed(n) => (0, None, *n),
                            ChargeKind::Owned(r) => (crate::runtime::CHARGE_OWNED, Some(*r), 0),
                            ChargeKind::List(r) => (crate::runtime::CHARGE_LIST, Some(*r), 0),
                            ChargeKind::Result(r) => (crate::runtime::CHARGE_RESULT, Some(*r), 0),
                            ChargeKind::Made(r) => (crate::runtime::CHARGE_MADE, Some(*r), 0),
                            ChargeKind::Span(..) => unreachable!(),
                        };
                        self.emit(&format!("movq ${}, %rdi", kind));
                        match v {
                            Some(r) => self.emit(&format!("movq {}, %rsi", slot(r))),
                            None => self.emit("movq $0, %rsi"),
                        }
                        self.emit(&format!("movq ${}, %rdx", n));
                        self.emit(&format!("movq ${}, %rcx", line));
                        self.emit("call gn_charge");
                    }
                }
                self.here(&skip);
            }
            NewKey(d, m, k) => {
                self.emit(&format!("movq {}, %rdi", slot(*m)));
                self.emit(&format!("movq {}, %rsi", slot(*k)));
                self.emit("call gn_v_newkey");
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            TaskEnter(name, budget, latency, power) => {
                self.lea_str(name, "%rdi");
                match budget {
                    Some((r, l)) => {
                        self.emit(&format!("movq {}, %rsi", slot(*r)));
                        self.emit(&format!("movq ${}, %rdx", l));
                    }
                    None => {
                        self.emit("movq $0, %rsi");
                        self.emit("movq $0, %rdx");
                    }
                }
                match latency {
                    Some((r, l)) => {
                        self.emit(&format!("movq {}, %rcx", slot(*r)));
                        self.emit(&format!("movq ${}, %r8", l));
                    }
                    None => {
                        self.emit("movq $0, %rcx");
                        self.emit("movq $0, %r8");
                    }
                }
                match power {
                    Some(p) => self.lea_str(p, "%r9"),
                    None => self.emit("movq $0, %r9"),
                }
                self.emit("call gn_task_enter");
            }
            TaskLeave => {
                self.emit(&format!("movq {}, %rdi", ctx.saved_line));
                self.emit("call gn_task_leave");
            }
            NoResult(name, typ) => {
                let msg = format!("{}() should give back {} but ended without a result", name, typ);
                let hint = format!("end every path through {}() with return ...", name);
                let saved = ctx.saved_line.clone();
                self.fail(&saved, &msg, &hint);
            }
        }
        Ok(())
    }

    /// gn_b<id>(args, line): calls function `id` with boxed arguments (already checked
    /// by gn_v_callval against its parameter types) and gives back a boxed result.
    fn boxed_entry(&mut self, id: usize, f: &Func) -> Result<(), NunnError> {
        let n = f.params.len();
        let (ni, nf) = f.params.iter().fold((0, 0), |(i, x), p| if f.regs[*p] == IrTy::F64 { (i, x + 1) } else { (i + 1, x) });
        if ni > 6 || nf > 8 {
            return Err(unsupported(format!("{}() as a value (too many parameters)", f.name)));
        }
        let room = (n * 8 + 15) / 16 * 16;
        let _ = writeln!(self.out, "\ngn_b{}:  # {} as a value", id, f.name);
        self.emit("pushq %rbp");
        self.emit("movq %rsp, %rbp");
        self.emit("pushq %rbx");
        self.emit("pushq %r12");
        if room > 0 {
            self.emit(&format!("subq ${}, %rsp", room));
        }
        self.emit("movq %rdi, %rbx");
        self.emit("movq %rsi, %r12");
        let local = |i: usize| format!("-{}(%rbp)", 24 + i * 8);
        for (i, p) in f.params.iter().enumerate() {
            self.emit(&format!("movq {}(%rbx), %rdi", i * 8));
            match f.regs[*p] {
                IrTy::Val => {
                    self.emit("call gn_v_clone");
                    self.emit(&format!("movq %rax, {}", local(i)));
                }
                IrTy::F64 => {
                    self.emit("call gn_v_to_f64");
                    self.emit(&format!("movsd %xmm0, {}", local(i)));
                }
                _ => {
                    self.emit("call gn_v_to_i64");
                    self.emit(&format!("movq %rax, {}", local(i)));
                }
            }
        }
        self.emit("movq %r12, gn_call_line(%rip)");
        let (mut ii, mut fi) = (0, 0);
        for (i, p) in f.params.iter().enumerate() {
            if f.regs[*p] == IrTy::F64 {
                self.emit(&format!("movsd {}, %xmm{}", local(i), fi));
                fi += 1;
            } else {
                self.emit(&format!("movq {}, {}", local(i), INT_ARGS[ii]));
                ii += 1;
            }
        }
        self.emit(&format!("call gn_f{}", id));
        match f.ret {
            IrTy::Val => {}
            IrTy::I64 => {
                self.emit("movq %rax, %rdi");
                self.emit("call gn_v_int");
            }
            IrTy::F64 => self.emit("call gn_v_float"),
            IrTy::Bool => {
                self.emit("movq %rax, %rdi");
                self.emit("call gn_v_bool");
            }
        }
        self.emit("leaq -16(%rbp), %rsp");
        self.emit("popq %r12");
        self.emit("popq %rbx");
        self.emit("popq %rbp");
        self.emit("ret");
        Ok(())
    }

    /// A runtime call taking val registers (and a line), giving a new value.
    fn call_val(&mut self, d: Reg, func: &str, args: &[Reg], line: Option<usize>) {
        for (i, a) in args.iter().enumerate() {
            self.emit(&format!("movq {}, {}", slot(*a), INT_ARGS[i]));
        }
        if let Some(l) = line {
            self.emit(&format!("movq ${}, {}", l, INT_ARGS[args.len()]));
        }
        self.emit(&format!("call {}", func));
        self.set_val(d);
    }

    /// Calls a runtime function with registers as they are (a decimal as its bits) and the line.
    fn call_words(&mut self, func: &str, args: &[Reg], line: usize) {
        for (i, a) in args.iter().enumerate() {
            self.emit(&format!("movq {}, {}", slot(*a), INT_ARGS[i]));
        }
        self.emit(&format!("movq ${}, {}", line, INT_ARGS[args.len()]));
        self.emit(&format!("call {}", func));
    }

    fn check(&mut self, s: Reg, c: &TypeCheck, line: usize) {
        self.emit(&format!("movq {}, %rdi", slot(s)));
        self.lea_str(&c.typ, "%rsi");
        self.lea_str(&c.name, "%rdx");
        match &c.who {
            Some(w) => self.lea_str(w, "%rcx"),
            None => self.emit("movq $0, %rcx"),
        }
        self.emit(&format!("movq ${}, %r8", line));
        self.emit("call gn_v_check");
    }

    fn unbox_lazy(&mut self, d: Reg, s: Reg, o: &Origin, check: &Option<TypeCheck>, line: usize, f: &Func)
                  -> Result<(), NunnError> {
        match (o, check) {
            (Origin::Native, None) => {
                // the maths built-in left a machine number in its own slot
                self.emit(&format!("movq {}, %rax", slot(s)));
                self.emit(&format!("movq %rax, {}", slot(d)));
            }
            (Origin::Boxed(r, _), None) => {
                self.emit(&format!("movq {}, %rax", slot(*r)));
                self.emit(&format!("movq %rax, {}", slot(d)));
            }
            (Origin::IntDiv(a, b, dl), Some(check)) => {
                self.int_divide(slot(*a), slot(*b), *dl);
                if crate::types::split_type(&check.typ).0 == "int" {
                    // whole when exact; otherwise the declared int refuses the decimal
                    let who = check.who.clone().unwrap_or_else(|| format!("'{}'", check.name));
                    self.emit("testq %rdx, %rdx");
                    self.guard("je", line, &format!("{} should be int but got f64", who), "");
                    self.emit(&format!("movq %rax, {}", slot(d)));
                } else {
                    self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(*a)));
                    self.emit(&format!("cvtsi2sdq {}, %xmm1", slot(*b)));
                    self.emit("divsd %xmm1, %xmm0");
                    self.emit(&format!("movsd %xmm0, {}", slot(d)));
                }
            }
            _ => return Err(unsupported(format!("{}() (a value only known while running)", f.name))),
        }
        Ok(())
    }

    fn print(&mut self, args: &[Reg], lazy: &HashMap<Reg, Origin>, f: &Func) -> Result<(), NunnError> {
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.emit("call gn_print_space");
            }
            match lazy.get(a).cloned() {
                Some(Origin::Text(s)) => {
                    self.lea_str(&s, "%rdi");
                    self.emit("call gn_print_text");
                }
                Some(Origin::None) => self.emit("call gn_print_none"),
                Some(Origin::Boxed(r, IrTy::I64)) => {
                    self.emit(&format!("movq {}, %rdi", slot(r)));
                    self.emit("call gn_print_i64");
                }
                Some(Origin::Boxed(r, IrTy::Bool)) => {
                    self.emit(&format!("movq {}, %rdi", slot(r)));
                    self.emit("call gn_print_bool");
                }
                Some(Origin::Boxed(r, IrTy::F64)) => {
                    self.emit(&format!("movsd {}, %xmm0", slot(r)));
                    self.emit("call gn_print_f64");
                }
                Some(Origin::IntDiv(x, y, dl)) => {
                    let (exact, done) = (self.next_label(), self.next_label());
                    self.int_divide(slot(x), slot(y), dl);
                    self.emit("testq %rdx, %rdx");
                    self.emit(&format!("je {}", exact));
                    self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(x)));
                    self.emit(&format!("cvtsi2sdq {}, %xmm1", slot(y)));
                    self.emit("divsd %xmm1, %xmm0");
                    self.emit("call gn_print_f64");
                    self.emit(&format!("jmp {}", done));
                    self.here(&exact);
                    self.emit("movq %rax, %rdi");
                    self.emit("call gn_print_i64");
                    self.here(&done);
                }
                Some(_) => return Err(unsupported(format!("printing this value in {}()", f.name))),
                None => {
                    self.emit(&format!("movq {}, %rdi", slot(*a)));
                    self.emit("call gn_v_print");
                }
            }
        }
        self.emit("call gn_print_end");
        Ok(())
    }

    /// A one-number maths built-in on a machine number; the result stays a machine
    /// number in the lazy register's slot.
    fn math(&mut self, d: Reg, name: &str, args: &[Reg], line: usize, lazy: &HashMap<Reg, Origin>)
            -> Result<(), NunnError> {
        let Some(Origin::Boxed(src, t)) = lazy.get(&args[0]).cloned() else {
            return Err(unsupported(format!("{}() with this value", name)));
        };
        if t == IrTy::I64 {
            self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(src)));
        } else {
            self.emit(&format!("movsd {}, %xmm0", slot(src)));
        }
        match name {
            "sqrt" => {
                self.emit("xorpd %xmm1, %xmm1");
                self.emit("ucomisd %xmm0, %xmm1");
                self.guard("jbe", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("sqrtsd %xmm0, %xmm0");
            }
            "log" => {
                self.emit("xorpd %xmm1, %xmm1");
                self.emit("ucomisd %xmm0, %xmm1");
                self.guard("jb", line, "log() could not use those values (math domain error)", "");
                self.emit("call log@PLT");
            }
            "sin" | "cos" | "tan" | "exp" => self.emit(&format!("call {}@PLT", name)),
            "floor" | "ceil" => {
                if t == IrTy::I64 {
                    self.emit(&format!("movq {}, %rax", slot(src)));
                } else {
                    // in C, not roundsd: processors before about 2008 lack SSE4.1 (decision 210)
                    self.emit(&format!("movq ${}, %rdi", line));
                    self.emit(&format!("call gn_{}", name));
                }
                self.emit(&format!("movq %rax, {}", slot(d)));
                return Ok(());
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        self.emit(&format!("movsd %xmm0, {}", slot(d)));
        Ok(())
    }

    /// rax = a / b, rdx = remainder (truncated); b = 0 is the interpreter's error.
    fn int_divide(&mut self, a: String, b: String, line: usize) {
        self.emit(&format!("movq {}, %rcx", b));
        self.emit("testq %rcx, %rcx");
        self.guard("jne", line, "division by zero", "check the divisor is not 0 before dividing");
        let (general, done) = (self.next_label(), self.next_label());
        self.emit(&format!("movq {}, %rax", a));
        self.emit("cmpq $-1, %rcx");
        self.emit(&format!("jne {}", general));
        self.emit("negq %rax");
        self.guard("jno", line, "this whole number is too big for 64 bits",
                   "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values");
        self.emit("xorl %edx, %edx");
        self.emit(&format!("jmp {}", done));
        self.here(&general);
        self.emit("cqto");
        self.emit("idivq %rcx");
        self.here(&done);
    }

    fn zero_check(&mut self, divisor: String, line: usize) {
        self.emit("xorpd %xmm1, %xmm1");
        self.emit(&format!("ucomisd {}, %xmm1", divisor));
        let ok = self.next_label();
        self.emit(&format!("jne {}", ok));
        self.emit(&format!("jp {}", ok));
        self.fail(&format!("${}", line), "division by zero", "check the divisor is not 0 before dividing");
        self.here(&ok);
    }
}
