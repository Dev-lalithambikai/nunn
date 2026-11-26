//! x86-64 code generation (System V: Linux, BSD; macOS needs '_' before names).
//!
//! First version: programs whose values are all whole numbers, decimals and
//! true/false (the `i64`, `f64` and `bool` parts of the IR), printing them with
//! text, calling each other, and the common maths built-ins. Anything else is
//! reported as not supported yet; `ganitc run` still runs it.
//!
//! Every virtual register lives in a stack slot; each instruction loads its operands
//! into rax/rcx or xmm0/xmm1 and stores the result. Simple and correct first; a
//! register allocator comes with the optimiser. Run-time mistakes call gn_fail in
//! runtime/ganit_rt.c with the interpreter's messages.

use crate::error::GanitError;
use crate::ir::*;
use crate::runtime::Value;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Where a `val` register's value comes from: native code only allows `val`s it can
/// see through.
#[derive(Clone, Debug)]
enum Origin {
    Text(String),
    None,
    /// a typed register, boxed to be printed or passed to a built-in
    Boxed(Reg, IrTy),
    /// the result of a maths built-in, already in this register's slot
    Native,
    /// a / b on two whole numbers: whole when it divides exactly, else a decimal
    IntDiv(Reg, Reg, usize),
}

struct Gen<'a> {
    m: &'a Module,
    out: String,
    strings: Vec<String>,
    label: usize,
}

fn unsupported(what: String) -> GanitError {
    GanitError::new(format!("the native code generator cannot build {} yet", what), 0)
        .hint("run the program with: ganitc run")
}

const INT_ARGS: [&str; 6] = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

pub fn generate(m: &Module, src: &str) -> Result<String, GanitError> {
    let mut g = Gen { m, out: String::new(), strings: vec![], label: 0 };
    if !m.records.is_empty() {
        return Err(unsupported("records".into()));
    }
    g.out.push_str("    .text\n");
    for (i, f) in m.funcs.iter().enumerate() {
        g.function(i, f)?;
    }
    // data: globals, their "has a value" flags, strings, the source for messages
    g.out.push_str("\n    .data\n    .p2align 3\n");
    for (i, gl) in m.globals.iter().enumerate() {
        if gl.ty == IrTy::Val {
            return Err(unsupported(format!("the variable '{}' (its type changes while running)", gl.name)));
        }
        let _ = writeln!(g.out, "gn_g{}: .quad 0\ngn_ginit{}: .quad 0", i, i);
    }
    let lines: Vec<&str> = src.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        let _ = writeln!(g.out, "gn_line{}: .asciz \"{}\"", i, escape(l));
    }
    g.out.push_str("    .p2align 3\n    .globl gn_src_lines\ngn_src_lines:\n");
    for i in 0..lines.len() {
        let _ = writeln!(g.out, "    .quad gn_line{}", i);
    }
    let _ = writeln!(g.out, "    .globl gn_src_count\ngn_src_count: .quad {}", lines.len());
    for (i, s) in g.strings.iter().enumerate() {
        let _ = writeln!(g.out, "gn_str{}: .asciz \"{}\"", i, escape(s));
    }
    g.out.push_str("    .section .note.GNU-stack,\"\",@progbits\n");
    Ok(g.out)
}

fn escape(s: &str) -> String {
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

fn reachable(f: &Func) -> Vec<bool> {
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

    /// Code that stops the program with the interpreter's message.
    fn fail(&mut self, line: &str, msg: &str, hint: &str) {
        let (m, h) = (self.string(msg), self.string(hint));
        self.emit(&format!("movq {}, %rdi", line));
        self.emit(&format!("leaq {}(%rip), %rsi", m));
        self.emit(&format!("leaq {}(%rip), %rdx", h));
        self.emit("call gn_fail");
    }

    /// Jumps over a failure when `cond_ok` (a jcc mnemonic) holds.
    fn guard(&mut self, cond_ok: &str, line: usize, msg: &str, hint: &str) {
        let ok = self.next_label();
        self.emit(&format!("{} {}", cond_ok, ok));
        self.fail(&format!("${}", line), msg, hint);
        self.out.push_str(&format!("{}:\n", ok));
    }

    fn function(&mut self, id: usize, f: &Func) -> Result<(), GanitError> {
        if id != 0 && f.ret == IrTy::Val {
            return Err(unsupported(format!("{}() (its result's type is only known while running)", f.name)));
        }
        let live = reachable(f);
        // what every val register is
        let mut origin: HashMap<Reg, Origin> = HashMap::new();
        let mut uses_ok: HashSet<Reg> = HashSet::new();
        for (b, block) in f.blocks.iter().enumerate() {
            if !live[b] {
                continue;
            }
            for inst in &block.insts {
                match inst {
                    Inst::ConstV(d, Value::Text(s)) => {
                        origin.insert(*d, Origin::Text(s.to_string()));
                    }
                    Inst::ConstV(d, Value::None) => {
                        origin.insert(*d, Origin::None);
                    }
                    Inst::Box(d, s) => {
                        origin.insert(*d, Origin::Boxed(*s, f.regs[*s]));
                    }
                    Inst::BinV(d, op, a, b, line) if op == "/" => {
                        if let (Some(Origin::Boxed(x, IrTy::I64)), Some(Origin::Boxed(y, IrTy::I64))) =
                            (origin.get(a), origin.get(b))
                        {
                            origin.insert(*d, Origin::IntDiv(*x, *y, *line));
                        }
                    }
                    Inst::CallBuiltin(d, name, _, _) => {
                        let t = match *name {
                            "print" => Origin::None,
                            "floor" | "ceil" | "round" => Origin::Native,
                            _ => Origin::Native,
                        };
                        origin.insert(*d, t);
                        uses_ok.insert(*d);
                    }
                    _ => {}
                }
            }
        }
        for (p, r) in f.params.iter().enumerate() {
            if f.regs[*r] == IrTy::Val {
                return Err(unsupported(format!("{}() (parameter {} has no fixed type)", f.name, p + 1)));
            }
        }
        let n = f.regs.len();
        let frame = ((n + 2) * 8 + 15) / 16 * 16;
        let saved_line = format!("-{}(%rbp)", (n + 1) * 8);
        let slot = |r: Reg| format!("-{}(%rbp)", (r + 1) * 8);
        let name = format!("gn_f{}", id);
        let _ = writeln!(self.out, "\n    .globl {}\n{}:  # {}", name, name, f.name);
        self.emit("pushq %rbp");
        self.emit("movq %rsp, %rbp");
        self.emit(&format!("subq ${}, %rsp", frame));
        self.emit("movq gn_call_line(%rip), %rax");
        self.emit(&format!("movq %rax, {}", saved_line));
        self.emit("incq gn_depth(%rip)");
        self.emit("cmpq $900, gn_depth(%rip)");
        let ok = self.next_label();
        self.emit(&format!("jle {}", ok));
        self.fail("$0", "a function called itself too many times", "check that the recursion has a stopping case");
        self.out.push_str(&format!("{}:\n", ok));
        let (mut ni, mut nf) = (0, 0);
        for r in &f.params {
            match f.regs[*r] {
                IrTy::F64 => {
                    if nf >= 8 {
                        return Err(unsupported(format!("{}() with more than 8 decimal parameters", f.name)));
                    }
                    self.emit(&format!("movsd %xmm{}, {}", nf, slot(*r)));
                    nf += 1;
                }
                _ => {
                    if ni >= 6 {
                        return Err(unsupported(format!("{}() with more than 6 parameters", f.name)));
                    }
                    self.emit(&format!("movq {}, {}", INT_ARGS[ni], slot(*r)));
                    ni += 1;
                }
            }
        }
        for (b, block) in f.blocks.iter().enumerate() {
            if !live[b] {
                continue;
            }
            let _ = writeln!(self.out, ".L{}_{}:", id, b);
            for inst in &block.insts {
                self.inst(inst, f, &origin, &slot, &saved_line)?;
            }
            match &block.term {
                Term::Jmp(t) => self.emit(&format!("jmp .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    self.emit(&format!("cmpq $0, {}", slot(*c)));
                    self.emit(&format!("jne .L{}_{}", id, t));
                    self.emit(&format!("jmp .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match (r, f.ret) {
                        (Some(r), IrTy::F64) if id != 0 => self.emit(&format!("movsd {}, %xmm0", slot(*r))),
                        (Some(r), _) if id != 0 => self.emit(&format!("movq {}, %rax", slot(*r))),
                        _ => self.emit("xorl %eax, %eax"),
                    }
                    self.emit("decq gn_depth(%rip)");
                    self.emit("leave");
                    self.emit("ret");
                }
            }
        }
        let _ = uses_ok;
        Ok(())
    }

    fn inst(&mut self, inst: &Inst, f: &Func, origin: &HashMap<Reg, Origin>, slot: &dyn Fn(Reg) -> String,
            saved_line: &str) -> Result<(), GanitError> {
        use Inst::*;
        let ty = |r: Reg| f.regs[r];
        match inst {
            ConstI(d, v) => {
                self.emit(&format!("movabsq ${}, %rax", v));
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            ConstF(d, v) => {
                self.emit(&format!("movabsq ${}, %rax", v.to_bits() as i64));
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            ConstB(d, v) => self.emit(&format!("movq ${}, {}", *v as i64, slot(*d))),
            ConstV(..) | Box(..) => {} // seen through: only printed or passed to built-ins
            Copy(d, s) => {
                if ty(*s) == IrTy::Val {
                    return Err(unsupported("values whose type changes while running".into()));
                }
                self.emit(&format!("movq {}, %rax", slot(*s)));
                self.emit(&format!("movq %rax, {}", slot(*d)));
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
                        self.out.push_str(&format!("{}:\n", general));
                        self.emit("cqto");
                        self.emit("idivq %rcx");
                        // Python: the remainder takes the divisor's sign
                        self.emit("testq %rdx, %rdx");
                        self.emit(&format!("je {}", done));
                        self.emit("movq %rdx, %rax");
                        self.emit("xorq %rcx, %rax");
                        self.emit(&format!("jns {}", done));
                        self.emit("addq %rcx, %rdx");
                        self.out.push_str(&format!("{}:\n", done));
                        self.emit("movq %rdx, %rax");
                    }
                    other => return Err(unsupported(format!("the whole-number operator {}", other))),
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
                        self.emit("call pow@PLT");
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
            Unbox(d, s, Some(check), line) => match origin.get(s) {
                Some(Origin::IntDiv(a, b, dl)) => {
                    let (a, b, dl) = (*a, *b, *dl);
                    match crate::types::split_type(&check.typ).0 {
                        "int" => {
                            // whole when exact; otherwise the declared int refuses the decimal
                            self.int_divide(slot(a), slot(b), dl);
                            let who = check.who.clone().unwrap_or_else(|| format!("'{}'", check.name));
                            self.emit("testq %rdx, %rdx");
                            self.guard("je", *line, &format!("{} should be int but got f64", who), "");
                            self.emit(&format!("movq %rax, {}", slot(*d)));
                        }
                        "f64" | "f32" => {
                            self.int_divide(slot(a), slot(b), dl);
                            self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(a)));
                            self.emit(&format!("cvtsi2sdq {}, %xmm1", slot(b)));
                            self.emit("divsd %xmm1, %xmm0");
                            self.emit(&format!("movsd %xmm0, {}", slot(*d)));
                        }
                        _ => return Err(unsupported("this declared type".into())),
                    }
                }
                _ => return Err(unsupported("values whose type is only known while running".into())),
            },
            BinV(_, op, _, _, _) if op == "/" => {} // a whole-number division, done where it is used
            Unbox(d, s, None, _) => match origin.get(s) {
                Some(Origin::Native) | Some(Origin::Boxed(..)) => {
                    let src = match origin.get(s) {
                        Some(Origin::Boxed(r, _)) => *r,
                        _ => *s,
                    };
                    self.emit(&format!("movq {}, %rax", slot(src)));
                    self.emit(&format!("movq %rax, {}", slot(*d)));
                }
                _ => return Err(unsupported("values whose type is only known while running".into())),
            },
            CallBuiltin(d, name, args, line) => self.builtin(*d, name, args, *line, origin, slot)?,
            Call(d, fi, args, line) => {
                self.emit(&format!("movq ${}, gn_call_line(%rip)", line));
                let (mut ni, mut nf) = (0, 0);
                for a in args {
                    match ty(*a) {
                        IrTy::F64 => {
                            self.emit(&format!("movsd {}, %xmm{}", slot(*a), nf));
                            nf += 1;
                        }
                        IrTy::Val => return Err(unsupported("values whose type is only known while running".into())),
                        _ => {
                            self.emit(&format!("movq {}, {}", slot(*a), INT_ARGS[ni]));
                            ni += 1;
                        }
                    }
                }
                self.emit(&format!("call gn_f{}", fi));
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.emit(&format!("movsd %xmm0, {}", slot(*d))),
                    _ => self.emit(&format!("movq %rax, {}", slot(*d))),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let msg = format!("'{}' has not been declared", gl.name);
                let hint = format!("declare it first: let {} = ...", gl.name);
                self.emit(&format!("cmpq $0, gn_ginit{}(%rip)", g));
                self.guard("jne", *line, &msg, &hint);
                self.emit(&format!("movq gn_g{}(%rip), %rax", g));
                self.emit(&format!("movq %rax, {}", slot(*d)));
            }
            GlobalSet(g, s) => {
                self.emit(&format!("movq {}, %rax", slot(*s)));
                self.emit(&format!("movq %rax, gn_g{}(%rip)", g));
                self.emit(&format!("movq $1, gn_ginit{}(%rip)", g));
            }
            LoopGuard(g, line) => {
                self.emit(&format!("incq {}", slot(*g)));
                self.emit(&format!("cmpq $10000000, {}", slot(*g)));
                self.guard("jle", *line, "this loop ran 10 million times and was stopped",
                           "check that the loop condition eventually becomes false");
            }
            NoResult(name, typ) => {
                let msg = format!("{}() should give back {} but ended without a result", name, typ);
                let hint = format!("end every path through {}() with return ...", name);
                self.fail(saved_line, &msg, &hint);
            }
            other => return Err(unsupported(format!("the instruction '{}'", other))),
        }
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
        self.out.push_str(&format!("{}:\n", general));
        self.emit("cqto");
        self.emit("idivq %rcx");
        self.out.push_str(&format!("{}:\n", done));
    }

    fn zero_check(&mut self, divisor: String, line: usize) {
        self.emit("xorpd %xmm1, %xmm1");
        self.emit(&format!("ucomisd {}, %xmm1", divisor));
        let ok = self.next_label();
        self.emit(&format!("jne {}", ok));
        self.emit(&format!("jp {}", ok));
        self.fail(&format!("${}", line), "division by zero", "check the divisor is not 0 before dividing");
        self.out.push_str(&format!("{}:\n", ok));
    }

    fn builtin(&mut self, d: Reg, name: &str, args: &[Reg], line: usize, origin: &HashMap<Reg, Origin>,
               slot: &dyn Fn(Reg) -> String) -> Result<(), GanitError> {
        let arg = |a: &Reg| origin.get(a).cloned();
        if name == "print" {
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    self.emit("call gn_print_space");
                }
                match arg(a) {
                    Some(Origin::Text(s)) => {
                        let l = self.string(&s);
                        self.emit(&format!("leaq {}(%rip), %rdi", l));
                        self.emit("call gn_print_text");
                    }
                    Some(Origin::None) => self.emit("call gn_print_none"),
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
                        self.out.push_str(&format!("{}:\n", exact));
                        self.emit("movq %rax, %rdi");
                        self.emit("call gn_print_i64");
                        self.out.push_str(&format!("{}:\n", done));
                    }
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
                    _ => return Err(unsupported("printing this value".into())),
                }
            }
            self.emit("call gn_print_end");
            return Ok(());
        }
        // one-number maths built-ins
        let [a] = args else { return Err(unsupported(format!("{}() with these values", name))) };
        let (src, t) = match arg(a) {
            Some(Origin::Boxed(r, t @ (IrTy::I64 | IrTy::F64))) => (r, t),
            _ => return Err(unsupported(format!("{}() with this value", name))),
        };
        if t == IrTy::I64 {
            self.emit(&format!("cvtsi2sdq {}, %xmm0", slot(src)));
        } else {
            self.emit(&format!("movsd {}, %xmm0", slot(src)));
        }
        match name {
            "sqrt" => {
                self.emit("xorpd %xmm1, %xmm1");
                self.emit("ucomisd %xmm1, %xmm0");
                self.guard("jae", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("sqrtsd %xmm0, %xmm0");
            }
            "log" => {
                self.emit("xorpd %xmm1, %xmm1");
                self.emit("ucomisd %xmm1, %xmm0");
                self.guard("ja", line, "log() could not use those values (math domain error)", "");
                self.emit("call log@PLT");
            }
            "sin" | "cos" | "tan" | "exp" => self.emit(&format!("call {}@PLT", name)),
            "floor" | "ceil" => {
                if t == IrTy::I64 {
                    self.emit(&format!("movq {}, %rax", slot(src)));
                    self.emit(&format!("movq %rax, {}", slot(d)));
                    return Ok(());
                }
                self.emit(&format!("roundsd ${}, %xmm0, %xmm0", if name == "floor" { 9 } else { 10 }));
                self.emit("cvttsd2siq %xmm0, %rax");
                self.emit(&format!("movq %rax, {}", slot(d)));
                return Ok(());
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        self.emit(&format!("movsd %xmm0, {}", slot(d)));
        Ok(())
    }
}
