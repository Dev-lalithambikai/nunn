//! 32-bit x86 code generation (i686, Linux cdecl): old PCs and netbooks.
//!
//! The same plan as x86.rs, made to fit a 32-bit machine:
//! - every IR register has an 8-byte stack slot below %ebp; whole numbers are 64-bit
//!   (low word first), as on every Nunn machine, so `+` and `-` use add/adc and sub/sbb
//!   with the overflow flag, and `*`, `%` and whole-number `/` call small helpers in
//!   runtime/nunn_rt.c that give the same errors;
//! - decimals use SSE2 (Pentium 4 and later, the oldest x86 CPUs AIOS supports),
//!   so f64 maths rounds exactly as on x86-64; C functions return decimals on the
//!   x87 stack (st0), which is stored straight to memory;
//! - all arguments go on the stack (cdecl): an address takes 4 bytes, a whole
//!   number or a decimal 8. Arguments are written into a fixed area at the bottom of
//!   the frame, so %esp stays 16-byte aligned for every call;
//! - `val` registers hold a 4-byte runtime pointer in the low word of their slot.
//!
//! Programs are linked with `cc -m32 -no-pie`.

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::Value;
use crate::x86::{data_section, fusable, intern, lazy_regs, reachable, typed, unsupported, writes, Origin};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

const BIG: &str = "this whole number is too big for 64 bits";
const BIG_HINT: &str = "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values";

/// One argument of a cdecl call.
enum A {
    /// a 4-byte constant
    Imm(i64),
    /// an 8-byte whole number
    Imm64(i64),
    /// an 8-byte decimal
    ImmF(f64),
    /// a string constant's address
    Str(String),
    /// a symbol's address
    Lab(String),
    /// a val register (the 4-byte pointer)
    P(Reg),
    /// an 8-byte register: i64, bool or f64
    W(Reg),
    /// 4 bytes at a frame offset
    Fr32(i64),
    /// 8 bytes at a frame offset
    Fr64(i64),
    /// the address of a frame offset
    Addr(i64),
    /// %eax
    Eax,
}

struct Gen<'a> {
    m: &'a Module,
    root: String,
    out: String,
    strings: Vec<String>,
    label: usize,
    fused: HashSet<Reg>,
}

/// Frame offsets (from %ebp, negative) of a function's fixed slots.
struct Ctx {
    saved_line: i64,
    retval: i64,
    saved_file: i64,
    tmp: i64,
    tmp2: i64,
    tmp3: i64,
    scratch: i64,
    dims: i64,
}

fn lo(r: Reg) -> i64 {
    -((r as i64 + 1) * 8)
}

fn m(off: i64) -> String {
    format!("{}(%ebp)", off)
}

pub fn generate(m: &Module, src: &str, root: &str) -> Result<String, NunnError> {
    let mut g = Gen { m, out: String::new(), strings: vec![], label: 0, root: root.to_string(), fused: HashSet::new() };
    g.out.push_str("    .text\n");
    for (i, f) in m.funcs.iter().enumerate() {
        g.function(i, f)?;
    }
    let referenced: Vec<usize> = (0..m.funcs.len())
        .filter(|&i| m.funcs.iter().any(|f| f.blocks.iter().any(|b| b.insts.iter().any(|x| {
            matches!(x, Inst::FnRef(_, k) | Inst::Closure(_, k, _) if *k == i)
        }))))
        .collect();
    for &i in &referenced {
        g.boxed_entry(i, &m.funcs[i]);
    }
    data_section(&mut g.out, &mut g.strings, m, &referenced, src, ".long");
    g.out.push_str("    .section .note.GNU-stack,\"\",@progbits\n");
    Ok(g.out)
}

impl<'a> Gen<'a> {
    fn emit(&mut self, s: &str) {
        self.out.push_str("    ");
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn here(&mut self, label: &str) {
        self.out.push_str(label);
        self.out.push_str(":\n");
    }

    fn next_label(&mut self) -> String {
        self.label += 1;
        format!(".Lk{}", self.label)
    }

    fn str_label(&mut self, s: &str) -> String {
        intern(&mut self.strings, s)
    }

    /// copies 8 bytes between frame offsets through %ecx
    fn copy64(&mut self, from: i64, to: i64) {
        for k in [0, 4] {
            self.emit(&format!("movl {}, %ecx", m(from + k)));
            self.emit(&format!("movl %ecx, {}", m(to + k)));
        }
    }

    fn set64(&mut self, to: i64, v: i64) {
        self.emit(&format!("movl ${}, {}", v as u64 as u32 as i32, m(to)));
        self.emit(&format!("movl ${}, {}", ((v as u64) >> 32) as u32 as i32, m(to + 4)));
    }

    /// stores %edx:%eax into an 8-byte slot
    fn store_eax_edx(&mut self, to: i64) {
        self.emit(&format!("movl %eax, {}", m(to)));
        self.emit(&format!("movl %edx, {}", m(to + 4)));
    }

    /// Writes the arguments into the outgoing area and calls `func`.
    fn call(&mut self, func: &str, args: &[A]) {
        let mut k = 0i64;
        for a in args {
            match a {
                A::Imm(v) => {
                    self.emit(&format!("movl ${}, {}(%esp)", v, k));
                    k += 4;
                }
                A::Imm64(v) => {
                    self.emit(&format!("movl ${}, {}(%esp)", *v as u64 as u32 as i32, k));
                    self.emit(&format!("movl ${}, {}(%esp)", ((*v as u64) >> 32) as u32 as i32, k + 4));
                    k += 8;
                }
                A::ImmF(x) => {
                    let b = x.to_bits();
                    self.emit(&format!("movl ${}, {}(%esp)", b as u32 as i32, k));
                    self.emit(&format!("movl ${}, {}(%esp)", (b >> 32) as u32 as i32, k + 4));
                    k += 8;
                }
                A::Str(s) => {
                    let l = self.str_label(s);
                    self.emit(&format!("movl ${}, {}(%esp)", l, k));
                    k += 4;
                }
                A::Lab(l) => {
                    self.emit(&format!("movl ${}, {}(%esp)", l, k));
                    k += 4;
                }
                A::P(r) => {
                    self.emit(&format!("movl {}, %ecx", m(lo(*r))));
                    self.emit(&format!("movl %ecx, {}(%esp)", k));
                    k += 4;
                }
                A::Fr32(off) => {
                    self.emit(&format!("movl {}, %ecx", m(*off)));
                    self.emit(&format!("movl %ecx, {}(%esp)", k));
                    k += 4;
                }
                A::W(r) => {
                    let off = lo(*r);
                    self.arg64(off, k);
                    k += 8;
                }
                A::Fr64(off) => {
                    self.arg64(*off, k);
                    k += 8;
                }
                A::Addr(off) => {
                    self.emit(&format!("leal {}, %ecx", m(*off)));
                    self.emit(&format!("movl %ecx, {}(%esp)", k));
                    k += 4;
                }
                A::Eax => {
                    self.emit(&format!("movl %eax, {}(%esp)", k));
                    k += 4;
                }
            }
        }
        self.emit(&format!("call {}", func));
    }

    fn arg64(&mut self, off: i64, k: i64) {
        for j in [0, 4] {
            self.emit(&format!("movl {}, %ecx", m(off + j)));
            self.emit(&format!("movl %ecx, {}(%esp)", k + j));
        }
    }

    fn fail(&mut self, line: usize, msg: &str, hint: &str) {
        self.call("gn_fail", &[A::Imm64(line as i64), A::Str(msg.into()), A::Str(hint.into())]);
    }

    /// Jumps over a failure when `cond_ok` (a jcc mnemonic) holds.
    fn guard(&mut self, cond_ok: &str, line: usize, msg: &str, hint: &str) {
        let ok = self.next_label();
        self.emit(&format!("{} {}", cond_ok, ok));
        self.fail(line, msg, hint);
        self.here(&ok);
    }

    fn function(&mut self, id: usize, f: &Func) -> Result<(), NunnError> {
        let live = reachable(f);
        let lazy = lazy_regs(f, &live);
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
        let n = f.regs.len() as i64;
        let s = scratch as i64;
        let ctx = Ctx {
            saved_line: -(n + 1) * 8,
            retval: -(n + 2) * 8,
            saved_file: -(n + 3) * 8,
            tmp: -(n + 4) * 8,
            tmp2: -(n + 5) * 8,
            tmp3: -(n + 6) * 8,
            scratch: -(n + 6) * 8 - s * 8,
            dims: -(n + 6) * 8 - s * 8 - 64,
        };
        let locals = -ctx.dims;
        let outgoing = 32.max(8 * s + 8);
        // after `pushl %ebp` the stack is 8 bytes past a 16-byte boundary
        let frame = (locals + outgoing + 8 + 15) / 16 * 16 - 8;
        self.fused = fusable(f, &live);
        let name = format!("gn_f{}", id);
        let _ = writeln!(self.out, "\n    .globl {}\n{}:  # {}", name, name, f.name);
        self.emit("pushl %ebp");
        self.emit("movl %esp, %ebp");
        self.emit(&format!("subl ${}, %esp", frame));
        for r in 0..f.regs.len() {
            if f.regs[r] == IrTy::Val {
                self.emit(&format!("movl $0, {}", m(lo(r))));
            }
        }
        self.emit("movl gn_call_line, %eax");
        self.emit(&format!("movl %eax, {}", m(ctx.saved_line)));
        self.emit("movl gn_call_line+4, %eax");
        self.emit(&format!("movl %eax, {}", m(ctx.saved_line + 4)));
        self.emit("addl $1, gn_depth");
        self.emit("adcl $0, gn_depth+4");
        self.emit("cmpl $900, gn_depth");
        self.guard("jle", 0, "a function called itself too many times", "check that the recursion has a stopping case");
        // parameters, from the caller's argument area
        let mut at = 8i64;
        for r in &f.params {
            if f.regs[*r] == IrTy::Val {
                self.emit(&format!("movl {}(%ebp), %eax", at));
                self.emit(&format!("movl %eax, {}", m(lo(*r))));
                at += 4;
            } else {
                self.copy64(at, lo(*r));
                at += 8;
            }
        }
        if id == 0 {
            let root = self.root.clone();
            self.call("gn_v_set_root", &[A::Str(root)]);
            self.call("gn_set_fn_names", &[A::Imm64(self.m.funcs.len() as i64), A::Lab("gn_fn_names".into()),
                                           A::Lab("gn_fn_tasks".into())]);
            for (i, rec) in self.m.records.iter().enumerate() {
                self.call("gn_v_record_type", &[A::Str(rec.name.clone()), A::Imm64(rec.fields.len() as i64),
                                                A::Lab(format!("gn_recnames{}", i)), A::Lab(format!("gn_rectypes{}", i))]);
            }
        }
        let mut fused_cc: HashMap<Reg, &'static str> = HashMap::new();
        for (b, block) in f.blocks.iter().enumerate() {
            if !live[b] {
                continue;
            }
            let _ = writeln!(self.out, ".L{}_{}:", id, b);
            for inst in &block.insts {
                if let Some(cc) = self.inst(inst, f, &lazy, &ctx)? {
                    if let Some(d) = writes(inst).first() {
                        fused_cc.insert(*d, cc);
                    }
                }
            }
            match &block.term {
                Term::Jmp(t) => self.emit(&format!("jmp .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    match fused_cc.get(c) {
                        Some(cc) if matches!(block.insts.last(), Some(Inst::CmpI(d, ..)) if d == c) => {
                            self.emit(&format!("{} .L{}_{}", cc, id, t));
                        }
                        _ => {
                            self.emit(&format!("cmpl $0, {}", m(lo(*c))));
                            self.emit(&format!("jne .L{}_{}", id, t));
                        }
                    }
                    self.emit(&format!("jmp .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match r {
                        Some(r) if id != 0 => {
                            self.copy64(lo(*r), ctx.retval);
                            if f.regs[*r] == IrTy::Val {
                                self.emit(&format!("movl $0, {}", m(lo(*r))));
                            }
                        }
                        _ if f.ret == IrTy::Val && id != 0 => {
                            self.call("gn_v_none", &[]);
                            self.emit(&format!("movl %eax, {}", m(ctx.retval)));
                            self.emit(&format!("movl $0, {}", m(ctx.retval + 4)));
                        }
                        _ => self.set64(ctx.retval, 0),
                    }
                    self.emit(&format!("jmp .Lret{}", id));
                }
            }
        }
        self.here(&format!(".Lret{}", id));
        for r in 0..f.regs.len() {
            if f.regs[r] == IrTy::Val && !lazy.contains_key(&r) {
                self.call("gn_v_drop", &[A::P(r)]);
            }
        }
        self.emit("subl $1, gn_depth");
        self.emit("sbbl $0, gn_depth+4");
        if f.ret == IrTy::F64 && id != 0 {
            self.emit(&format!("fldl {}", m(ctx.retval)));
        } else {
            self.emit(&format!("movl {}, %eax", m(ctx.retval)));
            self.emit(&format!("movl {}, %edx", m(ctx.retval + 4)));
        }
        self.fused.clear();
        self.emit("leave");
        self.emit("ret");
        Ok(())
    }

    /// Stores a new value (in %eax) into a val register, dropping the old one.
    fn set_val(&mut self, d: Reg) {
        self.emit(&format!("movl {}, %ecx", m(lo(d))));
        self.emit(&format!("movl %eax, {}", m(lo(d))));
        self.emit("movl %ecx, 0(%esp)");
        self.emit("call gn_v_drop");
    }

    fn call_set(&mut self, d: Reg, func: &str, args: &[A]) {
        self.call(func, args);
        self.set_val(d);
    }

    /// Copies the given val registers into the scratch array.
    fn scratch_array(&mut self, regs: &[Reg], ctx: &Ctx, f: &Func, lazy: &HashMap<Reg, Origin>)
                     -> Result<(), NunnError> {
        for (i, r) in regs.iter().enumerate() {
            if f.regs[*r] != IrTy::Val || lazy.contains_key(r) {
                return Err(unsupported(format!("this call in {}()", f.name)));
            }
            self.emit(&format!("movl {}, %eax", m(lo(*r))));
            self.emit(&format!("movl %eax, {}", m(ctx.scratch + 4 * i as i64)));
        }
        Ok(())
    }

    /// A container's declared type as an argument (calls first if it needs the runtime).
    fn container_type(&mut self, c: &Option<Container>, ctx: &Ctx) -> A {
        match c {
            Some(Container { typ: Some(t), .. }) => A::Str(t.clone()),
            Some(Container { field_of: Some((o, name)), .. }) => {
                self.call("gn_v_field_type", &[A::P(*o), A::Str(name.clone())]);
                self.emit(&format!("movl %eax, {}", m(ctx.tmp)));
                A::Fr32(ctx.tmp)
            }
            _ => A::Imm(0),
        }
    }

    fn place(c: &Option<Container>) -> String {
        c.as_ref().map(|c| c.place.clone()).unwrap_or_default()
    }

    fn check(&mut self, s: Reg, c: &TypeCheck, line: usize) {
        let who = match &c.who {
            Some(w) => A::Str(w.clone()),
            None => A::Imm(0),
        };
        self.call("gn_v_check", &[A::P(s), A::Str(c.typ.clone()), A::Str(c.name.clone()), who, A::Imm64(line as i64)]);
    }

    /// Compares two 8-byte whole numbers; gives the jcc that is taken when `op` holds.
    fn compare64(&mut self, op: &str, a: Reg, b: Reg) -> &'static str {
        match op {
            "==" | "!=" => {
                self.emit(&format!("movl {}, %eax", m(lo(a))));
                self.emit(&format!("xorl {}, %eax", m(lo(b))));
                self.emit(&format!("movl {}, %edx", m(lo(a) + 4)));
                self.emit(&format!("xorl {}, %edx", m(lo(b) + 4)));
                self.emit("orl %edx, %eax");
                if op == "==" { "je" } else { "jne" }
            }
            _ => {
                // x - y sets the sign and overflow flags of the whole 64-bit subtraction
                let (x, y, cc) = match op {
                    "<" => (a, b, "jl"),
                    ">=" => (a, b, "jge"),
                    "<=" => (b, a, "jge"),
                    _ => (b, a, "jl"),
                };
                self.emit(&format!("movl {}, %eax", m(lo(x))));
                self.emit(&format!("movl {}, %edx", m(lo(x) + 4)));
                self.emit(&format!("subl {}, %eax", m(lo(y))));
                self.emit(&format!("sbbl {}, %edx", m(lo(y) + 4)));
                cc
            }
        }
    }

    /// Returns the jcc of a comparison whose flags the next branch uses.
    fn inst(&mut self, inst: &Inst, f: &Func, lazy: &HashMap<Reg, Origin>, ctx: &Ctx)
            -> Result<Option<&'static str>, NunnError> {
        use Inst::*;
        let ty = |r: Reg| f.regs[r];
        if let Some(d) = writes(inst).first() {
            if lazy.contains_key(d) {
                if let CallBuiltin(d, name, args, line) = inst {
                    self.math(*d, name, args, *line, lazy, ctx)?;
                }
                return Ok(None);
            }
        }
        match inst {
            ConstI(d, v) => self.set64(lo(*d), *v),
            ConstF(d, v) => self.set64(lo(*d), v.to_bits() as i64),
            ConstB(d, v) => self.set64(lo(*d), *v as i64),
            ConstV(d, v) => {
                let args = match v {
                    Value::Text(s) => ("gn_v_text", vec![A::Str(s.to_string())]),
                    Value::None => ("gn_v_none", vec![]),
                    Value::Int(i) => ("gn_v_int", vec![A::Imm64(*i)]),
                    Value::Float(x) => ("gn_v_float", vec![A::ImmF(*x)]),
                    Value::Bool(b) => ("gn_v_bool", vec![A::Imm64(*b as i64)]),
                    Value::Builtin(name) => ("gn_v_builtin", vec![A::Str(name.to_string())]),
                    Value::Qty(q) => {
                        for (i, p) in q.dims.iter().enumerate() {
                            self.set64(ctx.dims + 8 * i as i64, *p as i64);
                        }
                        let label = match &q.label {
                            Some(l) => A::Str(l.to_string()),
                            None => A::Imm(0),
                        };
                        ("gn_v_qty", vec![A::ImmF(q.value), A::Addr(ctx.dims), label, A::ImmF(q.scale)])
                    }
                    other => return Err(unsupported(format!("the constant {}", crate::runtime::show(other)))),
                };
                self.call_set(*d, args.0, &args.1);
            }
            Copy(d, s) => {
                if ty(*s) == IrTy::Val {
                    self.call_set(*d, "gn_v_clone", &[A::P(*s)]);
                } else {
                    self.copy64(lo(*s), lo(*d));
                }
            }
            Own(d, s) => self.call_set(*d, "gn_v_own", &[A::P(*s)]),
            Box(d, s) => match ty(*s) {
                IrTy::I64 => self.call_set(*d, "gn_v_int", &[A::W(*s)]),
                IrTy::Bool => self.call_set(*d, "gn_v_bool", &[A::W(*s)]),
                IrTy::F64 => self.call_set(*d, "gn_v_float", &[A::W(*s)]),
                IrTy::Val => self.call_set(*d, "gn_v_clone", &[A::P(*s)]),
            },
            Unbox(d, s, check, line) => {
                if let Some(o) = lazy.get(s).cloned() {
                    self.unbox_lazy(*d, *s, &o, check, *line, f, ctx)?;
                    return Ok(None);
                }
                if let Some(c) = check {
                    self.check(*s, c, *line);
                }
                if ty(*d) == IrTy::F64 {
                    self.call("gn_v_to_f64", &[A::P(*s)]);
                    self.emit(&format!("fstpl {}", m(lo(*d))));
                } else {
                    self.call("gn_v_to_i64", &[A::P(*s)]);
                    self.store_eax_edx(lo(*d));
                }
            }
            IntToF64(d, s) => {
                self.emit(&format!("fildll {}", m(lo(*s))));
                self.emit(&format!("fstpl {}", m(lo(*d))));
            }
            BinI(d, op, a, b, line) => match *op {
                "+" | "-" => {
                    let (x, y) = if *op == "+" { ("addl", "adcl") } else { ("subl", "sbbl") };
                    self.emit(&format!("movl {}, %eax", m(lo(*a))));
                    self.emit(&format!("movl {}, %edx", m(lo(*a) + 4)));
                    self.emit(&format!("{} {}, %eax", x, m(lo(*b))));
                    self.emit(&format!("{} {}, %edx", y, m(lo(*b) + 4)));
                    self.guard("jno", *line, BIG, BIG_HINT);
                    self.store_eax_edx(lo(*d));
                }
                "*" | "%" => {
                    let func = if *op == "*" { "gn_mul64" } else { "gn_mod64" };
                    self.call(func, &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
                    self.store_eax_edx(lo(*d));
                }
                func => {
                    self.call(&format!("gn_{}", func), &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
                    self.store_eax_edx(lo(*d));
                }
            },
            BinF(d, op, a, b, line) => {
                match *op {
                    "+" | "-" | "*" | "/" => {
                        if *op == "/" {
                            self.zero_check(lo(*b), *line);
                        }
                        let ins = match *op { "+" => "addsd", "-" => "subsd", "*" => "mulsd", _ => "divsd" };
                        self.emit(&format!("movsd {}, %xmm0", m(lo(*a))));
                        self.emit(&format!("{} {}, %xmm0", ins, m(lo(*b))));
                        self.emit(&format!("movsd %xmm0, {}", m(lo(*d))));
                    }
                    "%" | "^" => {
                        if *op == "%" {
                            self.zero_check(lo(*b), *line);
                            self.call("gn_fmod", &[A::W(*a), A::W(*b)]);
                        } else {
                            self.call("gn_pow", &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
                        }
                        self.emit(&format!("fstpl {}", m(lo(*d))));
                    }
                    other => return Err(unsupported(format!("the decimal operator {}", other))),
                }
            }
            CmpI(d, op, a, b) | CmpB(d, op, a, b) => {
                let cc = self.compare64(op, *a, *b);
                if self.fused.contains(d) {
                    return Ok(Some(cc)); // the branch after it jumps on the flags
                }
                let set = format!("set{}", &cc[1..]);
                self.emit(&format!("{} %al", set));
                self.emit("movzbl %al, %eax");
                self.emit(&format!("movl %eax, {}", m(lo(*d))));
                self.emit(&format!("movl $0, {}", m(lo(*d) + 4)));
            }
            CmpF(d, op, a, b) => {
                let (x, y, set) = match *op {
                    "<" => (b, a, "seta"),
                    "<=" => (b, a, "setae"),
                    ">" => (a, b, "seta"),
                    ">=" => (a, b, "setae"),
                    _ => (a, b, ""),
                };
                self.emit(&format!("movsd {}, %xmm0", m(lo(*x))));
                self.emit(&format!("ucomisd {}, %xmm0", m(lo(*y))));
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
                self.emit("movzbl %al, %eax");
                self.emit(&format!("movl %eax, {}", m(lo(*d))));
                self.emit(&format!("movl $0, {}", m(lo(*d) + 4)));
            }
            Not(d, s) => {
                self.emit(&format!("movl {}, %eax", m(lo(*s))));
                self.emit("xorl $1, %eax");
                self.emit(&format!("movl %eax, {}", m(lo(*d))));
                self.emit(&format!("movl $0, {}", m(lo(*d) + 4)));
            }
            NegI(d, s, line) => {
                self.emit("xorl %eax, %eax");
                self.emit("xorl %edx, %edx");
                self.emit(&format!("subl {}, %eax", m(lo(*s))));
                self.emit(&format!("sbbl {}, %edx", m(lo(*s) + 4)));
                self.guard("jno", *line, BIG, BIG_HINT);
                self.store_eax_edx(lo(*d));
            }
            NegF(d, s) => {
                self.emit(&format!("movl {}, %eax", m(lo(*s))));
                self.emit(&format!("movl {}, %edx", m(lo(*s) + 4)));
                self.emit("xorl $0x80000000, %edx");
                self.store_eax_edx(lo(*d));
            }
            BinV(d, op, a, b, line) => {
                self.call_set(*d, "gn_v_binop", &[A::Str(op.to_string()), A::P(*a), A::P(*b), A::Imm64(*line as i64)])
            }
            NegV(d, s, line) => self.call_set(*d, "gn_v_neg", &[A::P(*s), A::Imm64(*line as i64)]),
            Truthy(d, s, line) => {
                self.call("gn_v_truthy", &[A::P(*s), A::Imm64(*line as i64)]);
                self.store_eax_edx(lo(*d));
            }
            MakeList(d, xs) => {
                self.scratch_array(xs, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_list", &[A::Imm64(xs.len() as i64), A::Addr(ctx.scratch)]);
            }
            Range(d, a, b, line) => self.call_set(*d, "gn_v_range", &[A::P(*a), A::P(*b), A::Imm64(*line as i64)]),
            Items(d, s, line) => self.call_set(*d, "gn_v_items", &[A::P(*s), A::Imm64(*line as i64)]),
            Len(d, s) => {
                self.call("gn_v_len", &[A::P(*s)]);
                self.store_eax_edx(lo(*d));
            }
            Index(d, a, i, line) if ty(*i) == IrTy::I64 => {
                let args = [A::P(*a), A::W(*i), A::Imm64(*line as i64)];
                let func = typed("gn_v_at", ty(*d));
                if ty(*d) == IrTy::Val {
                    self.call_set(*d, &func, &args);
                } else {
                    self.call(&func, &args);
                    self.store_eax_edx(lo(*d));
                }
            }
            SetIndex(a, i, v, _, line) if ty(*v) != IrTy::Val => {
                self.call(&typed("gn_v_set", ty(*v)), &[A::P(*a), A::W(*i), A::W(*v), A::Imm64(*line as i64)]);
            }
            Push(l, v, _, line) if ty(*v) != IrTy::Val => {
                self.call(&typed("gn_v_push", ty(*v)), &[A::P(*l), A::W(*v), A::Imm64(*line as i64)]);
            }
            Index(d, a, i, line) => self.call_set(*d, "gn_v_index", &[A::P(*a), A::P(*i), A::Imm64(*line as i64)]),
            SetIndex(a, i, v, c, line) => {
                let t = self.container_type(c, ctx);
                self.call("gn_v_setindex", &[A::P(*a), A::P(*i), A::P(*v), t, A::Str(Self::place(c)),
                                             A::Imm64(*line as i64)]);
            }
            Push(l, v, c, line) => {
                let t = self.container_type(c, ctx);
                self.call("gn_v_push", &[A::P(*l), A::P(*v), t, A::Str(Self::place(c)), A::Imm64(*line as i64)]);
            }
            CheckType(s, c, line) => self.check(*s, c, *line),
            CheckConv(d, s, c, line) => {
                self.check(*s, c, *line);
                self.call_set(*d, "gn_v_conv", &[A::P(*s), A::Str(c.typ.clone())]);
            }
            NewMap(d) => self.call_set(*d, "gn_v_map", &[]),
            CheckKey(k, line) => self.call("gn_v_checkkey", &[A::P(*k), A::Imm64(*line as i64)]),
            Remove(mm, k, line) => self.call("gn_v_remove", &[A::P(*mm), A::P(*k), A::Imm64(*line as i64)]),
            MakeRec(d, t, xs) => {
                self.scratch_array(xs, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_record", &[A::Imm64(*t as i64), A::Addr(ctx.scratch)]);
            }
            GetField(d, o, name, line) => {
                self.call_set(*d, "gn_v_field", &[A::P(*o), A::Str(name.to_string()), A::Imm64(*line as i64)])
            }
            SetField(o, name, v, line) => {
                self.call("gn_v_setfield", &[A::P(*o), A::Str(name.to_string()), A::P(*v), A::Imm64(*line as i64)])
            }
            Convert(d, s, dims, label, scale, line) => {
                for (i, p) in dims.iter().enumerate() {
                    self.set64(ctx.dims + 8 * i as i64, *p as i64);
                }
                self.call_set(*d, "gn_v_convert", &[A::P(*s), A::Addr(ctx.dims), A::Str(label.to_string()),
                                                    A::ImmF(*scale), A::Imm64(*line as i64)]);
            }
            CallBuiltin(d, name, args, line) => {
                if *name == "print" {
                    self.print(args, lazy, f, ctx)?;
                    return Ok(None);
                }
                self.scratch_array(args, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_builtin_call", &[A::Str(name.to_string()), A::Imm64(args.len() as i64),
                                                         A::Addr(ctx.scratch), A::Imm64(*line as i64)]);
            }
            Call(d, fi, args, line) => {
                // val arguments are handed over as copies the callee owns
                for (i, a) in args.iter().enumerate() {
                    if ty(*a) == IrTy::Val {
                        self.call("gn_v_clone", &[A::P(*a)]);
                        self.emit(&format!("movl %eax, {}", m(ctx.scratch + 4 * i as i64)));
                    }
                }
                self.emit(&format!("movl ${}, gn_call_line", line));
                self.emit("movl $0, gn_call_line+4");
                let list: Vec<A> = args.iter().enumerate().map(|(i, a)| {
                    if ty(*a) == IrTy::Val { A::Fr32(ctx.scratch + 4 * i as i64) } else { A::W(*a) }
                }).collect();
                self.call(&format!("gn_f{}", fi), &list);
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.emit(&format!("fstpl {}", m(lo(*d)))),
                    IrTy::Val => self.set_val(*d),
                    _ => self.store_eax_edx(lo(*d)),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let (msg, hint) = (format!("'{}' has not been declared", gl.name),
                                   format!("declare it first: let {} = ...", gl.name));
                let val = gl.ty == IrTy::Val;
                self.emit(&format!("cmpl $0, gn_ginit{}", g));
                self.guard("jne", *line, &msg, &hint);
                if val {
                    self.emit(&format!("movl gn_g{}, %eax", g));
                    self.call_set(*d, "gn_v_clone", &[A::Eax]);
                } else {
                    for k in [0, 4] {
                        self.emit(&format!("movl gn_g{}+{}, %eax", g, k));
                        self.emit(&format!("movl %eax, {}", m(lo(*d) + k)));
                    }
                }
            }
            GlobalSet(g, s) => {
                if self.m.globals[*g].ty == IrTy::Val {
                    self.call("gn_v_clone", &[A::P(*s)]);
                    self.emit(&format!("movl gn_g{}, %ecx", g));
                    self.emit(&format!("movl %eax, gn_g{}", g));
                    self.emit("movl %ecx, 0(%esp)");
                    self.emit("call gn_v_drop");
                } else {
                    for k in [0, 4] {
                        self.emit(&format!("movl {}, %eax", m(lo(*s) + k)));
                        self.emit(&format!("movl %eax, gn_g{}+{}", g, k));
                    }
                }
                self.emit(&format!("movl $1, gn_ginit{}", g));
            }
            Import(init) => {
                let done = self.next_label();
                self.emit(&format!("cmpl $0, gn_imported{}", init));
                self.emit(&format!("jne {}", done));
                self.emit(&format!("movl $1, gn_imported{}", init));
                self.emit("movl gn_cur_file, %eax");
                self.emit(&format!("movl %eax, {}", m(ctx.saved_file)));
                self.emit(&format!("movl $gn_file{}, gn_cur_file", init));
                self.emit(&format!("call gn_f{}", init));
                self.emit(&format!("movl {}, %eax", m(ctx.saved_file)));
                self.emit("movl %eax, gn_cur_file");
                self.here(&done);
            }
            LoopGuard(g, line) => {
                self.emit(&format!("addl $1, {}", m(lo(*g))));
                self.emit(&format!("adcl $0, {}", m(lo(*g) + 4)));
                let (stop, ok) = (self.next_label(), self.next_label());
                self.emit(&format!("cmpl $0, {}", m(lo(*g) + 4)));
                self.emit(&format!("jne {}", stop));
                self.emit(&format!("cmpl $10000000, {}", m(lo(*g))));
                self.emit(&format!("jbe {}", ok));
                self.here(&stop);
                self.fail(*line, "this loop ran 10 million times and was stopped",
                          "check that the loop condition eventually becomes false");
                self.here(&ok);
            }
            NewCell(d, v) => self.call_set(*d, "gn_v_cell", &[A::P(*v)]),
            CellGet(d, c) => self.call_set(*d, "gn_v_cell_get", &[A::P(*c)]),
            CellSet(c, v) => self.call("gn_v_cell_set", &[A::P(*c), A::P(*v)]),
            Closure(d, fi, cells) => {
                self.scratch_array(cells, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_closure", &[A::Imm64(*fi as i64), A::Imm64(cells.len() as i64),
                                                    A::Addr(ctx.scratch)]);
            }
            FnRef(d, fi) => self.call_set(*d, "gn_v_fn", &[A::Imm64(*fi as i64)]),
            CallVal(d, fv, args, line) => {
                if lazy.contains_key(fv) {
                    return Err(unsupported(format!("this call in {}()", f.name)));
                }
                self.scratch_array(args, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_callval", &[A::P(*fv), A::Imm64(args.len() as i64), A::Addr(ctx.scratch),
                                                    A::Imm64(*line as i64)]);
            }
            Charge(k, c, line) => {
                let skip = self.next_label();
                if let Some(c) = c {
                    self.emit(&format!("cmpl $0, {}", m(lo(*c))));
                    self.emit(&format!("je {}", skip));
                }
                match k {
                    ChargeKind::Span(a, b) => {
                        self.call("gn_charge_span", &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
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
                        let v = match v {
                            Some(r) => A::P(r),
                            None => A::Imm(0),
                        };
                        self.call("gn_charge", &[A::Imm64(kind as i64), v, A::Imm64(n as i64), A::Imm64(*line as i64)]);
                    }
                }
                self.here(&skip);
            }
            NewKey(d, mm, k) => {
                self.call("gn_v_newkey", &[A::P(*mm), A::P(*k)]);
                self.store_eax_edx(lo(*d));
            }
            TaskEnter(name, budget, latency, power) => {
                let (b, bl) = match budget {
                    Some((r, l)) => (A::P(*r), A::Imm64(*l as i64)),
                    None => (A::Imm(0), A::Imm64(0)),
                };
                let (l, ll) = match latency {
                    Some((r, l)) => (A::P(*r), A::Imm64(*l as i64)),
                    None => (A::Imm(0), A::Imm64(0)),
                };
                let p = match power {
                    Some(p) => A::Str(p.to_string()),
                    None => A::Imm(0),
                };
                self.call("gn_task_enter", &[A::Str(name.to_string()), b, bl, l, ll, p]);
            }
            TaskLeave => self.call("gn_task_leave", &[A::Fr64(ctx.saved_line)]),
            NoResult(name, typ) => {
                let msg = format!("{}() should give back {} but ended without a result", name, typ);
                let hint = format!("end every path through {}() with return ...", name);
                self.call("gn_fail", &[A::Fr64(ctx.saved_line), A::Str(msg), A::Str(hint)]);
            }
        }
        Ok(None)
    }

    /// gn_b<id>(args, line): calls function `id` with boxed arguments and gives back a
    /// boxed result (see x86.rs).
    fn boxed_entry(&mut self, id: usize, f: &Func) {
        let n = f.params.len() as i64;
        let local = |i: i64| -(16 + 8 * i);
        let locals = 16 + 8 * n;
        let outgoing = 16.max(8 * n + 8);
        // after the return address, %ebp and %ebx, %esp is 4 bytes past a 16-byte
        // boundary, so the frame is 4 more than a multiple of 16
        let frame = (locals + outgoing + 12 + 15) / 16 * 16 - 12;
        let _ = writeln!(self.out, "\ngn_b{}:  # {} as a value", id, f.name);
        self.emit("pushl %ebp");
        self.emit("movl %esp, %ebp");
        self.emit("pushl %ebx");
        self.emit(&format!("subl ${}, %esp", frame));
        self.emit("movl 8(%ebp), %ebx");
        for (i, p) in f.params.iter().enumerate() {
            let i = i as i64;
            self.emit(&format!("movl {}(%ebx), %eax", i * 4));
            self.emit("movl %eax, 0(%esp)");
            match f.regs[*p] {
                IrTy::Val => {
                    self.emit("call gn_v_clone");
                    self.emit(&format!("movl %eax, {}", m(local(i))));
                }
                IrTy::F64 => {
                    self.emit("call gn_v_to_f64");
                    self.emit(&format!("fstpl {}", m(local(i))));
                }
                _ => {
                    self.emit("call gn_v_to_i64");
                    self.store_eax_edx(local(i));
                }
            }
        }
        for k in [0, 4] {
            self.emit(&format!("movl {}(%ebp), %eax", 12 + k));
            self.emit(&format!("movl %eax, gn_call_line+{}", k));
        }
        let list: Vec<A> = f.params.iter().enumerate().map(|(i, p)| {
            if f.regs[*p] == IrTy::Val { A::Fr32(local(i as i64)) } else { A::Fr64(local(i as i64)) }
        }).collect();
        self.call(&format!("gn_f{}", id), &list);
        match f.ret {
            IrTy::Val => {}
            IrTy::I64 | IrTy::Bool => {
                self.emit("movl %eax, 0(%esp)");
                self.emit("movl %edx, 4(%esp)");
                self.emit(if f.ret == IrTy::I64 { "call gn_v_int" } else { "call gn_v_bool" });
            }
            IrTy::F64 => {
                self.emit("fstpl 0(%esp)");
                self.emit("call gn_v_float");
            }
        }
        self.emit("movl -4(%ebp), %ebx");
        self.emit("leave");
        self.emit("ret");
    }

    fn unbox_lazy(&mut self, d: Reg, s: Reg, o: &Origin, check: &Option<TypeCheck>, line: usize, f: &Func, ctx: &Ctx)
                  -> Result<(), NunnError> {
        match (o, check) {
            (Origin::Native, None) => self.copy64(lo(s), lo(d)),
            (Origin::Boxed(r, _), None) => self.copy64(lo(*r), lo(d)),
            (Origin::IntDiv(a, b, dl), Some(check)) => {
                self.int_divide(*a, *b, *dl, ctx);
                if crate::types::split_type(&check.typ).0 == "int" {
                    let who = check.who.clone().unwrap_or_else(|| format!("'{}'", check.name));
                    self.emit(&format!("movl {}, %ecx", m(ctx.tmp)));
                    self.emit(&format!("orl {}, %ecx", m(ctx.tmp + 4)));
                    self.guard("je", line, &format!("{} should be int but got f64", who), "");
                    self.store_eax_edx(lo(d));
                } else {
                    self.quotient_f64(*a, *b, ctx);
                    self.emit(&format!("movsd %xmm0, {}", m(lo(d))));
                }
            }
            _ => return Err(unsupported(format!("{}() (a value only known while running)", f.name))),
        }
        Ok(())
    }

    /// xmm0 = a / b, each whole number first rounded to a decimal (as cvtsi2sd does)
    fn quotient_f64(&mut self, a: Reg, b: Reg, ctx: &Ctx) {
        self.emit(&format!("fildll {}", m(lo(a))));
        self.emit(&format!("fstpl {}", m(ctx.tmp2)));
        self.emit(&format!("fildll {}", m(lo(b))));
        self.emit(&format!("fstpl {}", m(ctx.tmp3)));
        self.emit(&format!("movsd {}, %xmm0", m(ctx.tmp2)));
        self.emit(&format!("divsd {}, %xmm0", m(ctx.tmp3)));
    }

    fn print(&mut self, args: &[Reg], lazy: &HashMap<Reg, Origin>, f: &Func, ctx: &Ctx) -> Result<(), NunnError> {
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.call("gn_print_space", &[]);
            }
            match lazy.get(a).cloned() {
                Some(Origin::Text(s)) => self.call("gn_print_text", &[A::Str(s)]),
                Some(Origin::None) => self.call("gn_print_none", &[]),
                Some(Origin::Boxed(r, IrTy::I64)) => self.call("gn_print_i64", &[A::W(r)]),
                Some(Origin::Boxed(r, IrTy::Bool)) => self.call("gn_print_bool", &[A::W(r)]),
                Some(Origin::Boxed(r, IrTy::F64)) => self.call("gn_print_f64", &[A::W(r)]),
                Some(Origin::IntDiv(x, y, dl)) => {
                    let (exact, done) = (self.next_label(), self.next_label());
                    self.int_divide(x, y, dl, ctx);
                    self.emit(&format!("movl {}, %ecx", m(ctx.tmp)));
                    self.emit(&format!("orl {}, %ecx", m(ctx.tmp + 4)));
                    self.emit(&format!("je {}", exact));
                    self.quotient_f64(x, y, ctx);
                    self.emit("movsd %xmm0, 0(%esp)");
                    self.emit("call gn_print_f64");
                    self.emit(&format!("jmp {}", done));
                    self.here(&exact);
                    self.emit("movl %eax, 0(%esp)");
                    self.emit("movl %edx, 4(%esp)");
                    self.emit("call gn_print_i64");
                    self.here(&done);
                }
                Some(_) => return Err(unsupported(format!("printing this value in {}()", f.name))),
                None => self.call("gn_v_print", &[A::P(*a)]),
            }
        }
        self.call("gn_print_end", &[]);
        Ok(())
    }

    /// A one-number maths built-in on a machine number, kept in the lazy register's slot.
    fn math(&mut self, d: Reg, name: &str, args: &[Reg], line: usize, lazy: &HashMap<Reg, Origin>, ctx: &Ctx)
            -> Result<(), NunnError> {
        let Some(Origin::Boxed(src, t)) = lazy.get(&args[0]).cloned() else {
            return Err(unsupported(format!("{}() with this value", name)));
        };
        if name == "floor" || name == "ceil" {
            if t == IrTy::I64 {
                self.copy64(lo(src), lo(d));
            } else {
                self.call(if name == "floor" { "gn_floor" } else { "gn_ceil" }, &[A::W(src), A::Imm64(line as i64)]);
                self.store_eax_edx(lo(d));
            }
            return Ok(());
        }
        if t == IrTy::I64 {
            self.emit(&format!("fildll {}", m(lo(src))));
            self.emit(&format!("fstpl {}", m(ctx.tmp2)));
            self.emit(&format!("movsd {}, %xmm0", m(ctx.tmp2)));
        } else {
            self.emit(&format!("movsd {}, %xmm0", m(lo(src))));
        }
        match name {
            "sqrt" => {
                self.emit("xorpd %xmm1, %xmm1");
                self.emit("ucomisd %xmm0, %xmm1");
                self.guard("jbe", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("sqrtsd %xmm0, %xmm0");
                self.emit(&format!("movsd %xmm0, {}", m(lo(d))));
            }
            "log" | "sin" | "cos" | "tan" | "exp" => {
                if name == "log" {
                    self.emit("xorpd %xmm1, %xmm1");
                    self.emit("ucomisd %xmm0, %xmm1");
                    self.guard("jb", line, "log() could not use those values (math domain error)", "");
                }
                self.emit("movsd %xmm0, 0(%esp)");
                self.emit(&format!("call {}", name));
                self.emit(&format!("fstpl {}", m(lo(d))));
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        Ok(())
    }

    /// %edx:%eax = a / b, the remainder in ctx.tmp (gn_div64 in nunn_rt.c).
    fn int_divide(&mut self, a: Reg, b: Reg, line: usize, ctx: &Ctx) {
        self.call("gn_div64", &[A::W(a), A::W(b), A::Imm64(line as i64), A::Addr(ctx.tmp)]);
    }

    fn zero_check(&mut self, divisor: i64, line: usize) {
        self.emit("xorpd %xmm1, %xmm1");
        self.emit(&format!("ucomisd {}, %xmm1", m(divisor)));
        let ok = self.next_label();
        self.emit(&format!("jne {}", ok));
        self.emit(&format!("jp {}", ok));
        self.fail(line, "division by zero", "check the divisor is not 0 before dividing");
        self.here(&ok);
    }
}
