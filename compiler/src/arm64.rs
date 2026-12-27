//! ARM64 code generation (AArch64, AAPCS64: Linux on Raspberry Pi, phones, ARM servers).
//!
//! The same plan as x86.rs, instruction for instruction: whole numbers, decimals and
//! true/false are machine values; `val` registers are pointers handled by the runtime
//! library (libnunn_rt + runtime/nunn_rt.c, the same C interface on every machine).
//! The analyses (which registers are lazy, which comparisons feed a branch, which
//! registers live in callee-saved machine registers) are shared with x86.rs, so both
//! targets compile every program the same way.
//!
//! Frame: x29/x30 are pushed, then `sp` points at the slots. IR register r lives at
//! [sp, #8r] (or in one of x19-x28); after the registers come the saved call line, the
//! return value, the saved module file, the scratch array for argument lists, the
//! units array and the room for callee-saved registers. x9-x11 are scratch, x16 forms
//! global addresses and x17 forms large frame offsets.

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::Value;
use crate::x86::{allocate, data_section, fusable, intern, lazy_regs, reachable, typed, unsupported, writes, Origin};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Callee-saved registers, kept across calls.
const SAVED: [&str; 10] = ["x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28"];
const BIG: &str = "this whole number is too big for 64 bits";
const BIG_HINT: &str = "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values";

struct Gen<'a> {
    m: &'a Module,
    root: String,
    out: String,
    strings: Vec<String>,
    label: usize,
    /// the function being generated: IR registers kept in machine registers
    in_reg: HashMap<Reg, String>,
    fused: HashSet<Reg>,
    /// added to every sp offset while sp is lowered for a call's stack arguments
    bias: usize,
}

/// Frame offsets (from sp) of a function's fixed slots.
struct Ctx {
    saved_line: usize,
    retval: usize,
    saved_file: usize,
    scratch: usize,
    dims: usize,
}

fn cond(op: &str) -> &'static str {
    match op {
        "==" => "eq",
        "!=" => "ne",
        "<" => "lt",
        "<=" => "le",
        ">" => "gt",
        _ => "ge",
    }
}

pub fn generate(m: &Module, src: &str, root: &str) -> Result<String, NunnError> {
    let mut g = Gen {
        m,
        out: String::new(),
        strings: vec![],
        label: 0,
        root: root.to_string(),
        in_reg: HashMap::new(),
        fused: HashSet::new(),
        bias: 0,
    };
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
        g.boxed_entry(i, &m.funcs[i])?;
    }
    data_section(&mut g.out, &mut g.strings, m, &referenced, src, ".quad");
    g.out.push_str("    .section .note.GNU-stack,\"\",%progbits\n");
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

    /// x = any 64-bit constant
    fn mov_imm(&mut self, x: &str, v: i64) {
        if (-65536..65536).contains(&v) {
            self.emit(&format!("mov {}, #{}", x, v));
            return;
        }
        let u = v as u64;
        self.emit(&format!("movz {}, #{}", x, u & 0xffff));
        for k in 1..4 {
            let half = (u >> (16 * k)) & 0xffff;
            if half != 0 {
                self.emit(&format!("movk {}, #{}, lsl #{}", x, half, 16 * k));
            }
        }
    }

    /// A memory operand for frame offset `off`; large offsets go through x17.
    fn mem(&mut self, off: usize) -> String {
        let off = off + self.bias;
        if off <= 32760 {
            return format!("[sp, #{}]", off);
        }
        self.mov_imm("x17", off as i64);
        self.emit("add x17, sp, x17");
        "[x17]".to_string()
    }

    /// x = sp + off
    fn addr(&mut self, off: usize, x: &str) {
        let off = off + self.bias;
        if off < 4096 {
            self.emit(&format!("add {}, sp, #{}", x, off));
        } else {
            self.mov_imm("x17", off as i64);
            self.emit(&format!("add {}, sp, x17", x));
        }
    }

    fn ld_off(&mut self, off: usize, x: &str) {
        let m = self.mem(off);
        self.emit(&format!("ldr {}, {}", x, m));
    }

    fn st_off(&mut self, x: &str, off: usize) {
        let m = self.mem(off);
        self.emit(&format!("str {}, {}", x, m));
    }

    /// Loads IR register r into machine register x (an x or a d register).
    fn ld(&mut self, r: Reg, x: &str) {
        if let Some(m) = self.in_reg.get(&r).cloned() {
            if x.starts_with('d') {
                self.emit(&format!("fmov {}, {}", x, m));
            } else if x != m {
                self.emit(&format!("mov {}, {}", x, m));
            }
            return;
        }
        self.ld_off(r * 8, x);
    }

    /// Stores machine register x into IR register r.
    fn st(&mut self, x: &str, r: Reg) {
        if let Some(m) = self.in_reg.get(&r).cloned() {
            if x.starts_with('d') {
                self.emit(&format!("fmov {}, {}", m, x));
            } else if x != m {
                self.emit(&format!("mov {}, {}", m, x));
            }
            return;
        }
        self.st_off(x, r * 8);
    }

    /// The machine register holding r: its own, or `scratch` after loading it.
    fn opnd(&mut self, r: Reg, scratch: &str) -> String {
        if let Some(m) = self.in_reg.get(&r).cloned() {
            return m;
        }
        self.ld(r, scratch);
        scratch.to_string()
    }

    /// x = address of a symbol
    fn gaddr(&mut self, sym: &str, x: &str) {
        self.emit(&format!("adrp {}, {}", x, sym));
        self.emit(&format!("add {}, {}, :lo12:{}", x, x, sym));
    }

    fn gld(&mut self, sym: &str, x: &str) {
        self.emit(&format!("adrp x16, {}", sym));
        self.emit(&format!("ldr {}, [x16, :lo12:{}]", x, sym));
    }

    fn gst(&mut self, x: &str, sym: &str) {
        self.emit(&format!("adrp x16, {}", sym));
        self.emit(&format!("str {}, [x16, :lo12:{}]", x, sym));
    }

    fn lea_str(&mut self, s: &str, x: &str) {
        let l = intern(&mut self.strings, s);
        self.gaddr(&l, x);
    }

    fn call(&mut self, f: &str) {
        self.emit(&format!("bl {}", f));
    }

    /// Stops the program with the interpreter's message; x0 already holds the line.
    fn fail_x0(&mut self, msg: &str, hint: &str) {
        self.lea_str(msg, "x1");
        self.lea_str(hint, "x2");
        self.call("gn_fail");
    }

    fn fail(&mut self, line: usize, msg: &str, hint: &str) {
        self.mov_imm("x0", line as i64);
        self.fail_x0(msg, hint);
    }

    /// Skips a failure when the condition `ok` (eq, vc, ...) holds after a compare.
    fn guard(&mut self, ok: &str, line: usize, msg: &str, hint: &str) {
        let l = self.next_label();
        self.emit(&format!("b.{} {}", ok, l));
        self.fail(line, msg, hint);
        self.here(&l);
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
        let n = f.regs.len();
        let ctx = Ctx {
            saved_line: n * 8,
            retval: n * 8 + 8,
            saved_file: n * 8 + 16,
            scratch: n * 8 + 24,
            dims: n * 8 + 24 + scratch * 8,
        };
        let save_off = ctx.dims + 8 * 8;
        let frame = (save_off + 8 * SAVED.len() + 15) / 16 * 16;
        let fused = fusable(f, &live);
        let regs = allocate(f, &live, &fused, &SAVED);
        let mut used: Vec<String> = regs.values().cloned().collect();
        used.sort();
        self.in_reg = HashMap::new();
        self.fused = fused.clone();
        let name = format!("gn_f{}", id);
        let _ = writeln!(self.out, "\n    .globl {}\n    .p2align 2\n{}:  // {}", name, name, f.name);
        self.emit("stp x29, x30, [sp, #-16]!");
        self.emit("mov x29, sp");
        if frame < 4096 {
            self.emit(&format!("sub sp, sp, #{}", frame));
        } else {
            self.mov_imm("x17", frame as i64);
            self.emit("sub sp, sp, x17");
        }
        for (k, m) in used.iter().enumerate() {
            self.st_off(m, save_off + 8 * k);
        }
        self.in_reg = regs;
        for r in 0..n {
            if f.regs[r] == IrTy::Val {
                self.st("xzr", r);
            }
        }
        // x0-x7 and d0-d7 still hold the parameters: use x9/x10 here
        self.gld("gn_call_line", "x9");
        self.st_off("x9", ctx.saved_line);
        self.gld("gn_depth", "x9");
        self.emit("add x9, x9, #1");
        self.gst("x9", "gn_depth");
        self.emit("cmp x9, #900");
        self.guard("le", 0, "a function called itself too many times", "check that the recursion has a stopping case");
        let (mut ni, mut nf) = (0, 0);
        for r in &f.params {
            if f.regs[*r] == IrTy::F64 {
                if nf >= 8 {
                    return Err(unsupported(format!("{}() with more than 8 decimal parameters", f.name)));
                }
                self.st(&format!("d{}", nf), *r);
                nf += 1;
            } else {
                if ni >= 8 {
                    // the 9th value on is on the stack, where the caller's sp was
                    self.emit(&format!("ldr x9, [x29, #{}]", 16 + 8 * (ni - 8)));
                    self.st("x9", *r);
                } else {
                    self.st(&format!("x{}", ni), *r);
                }
                ni += 1;
            }
        }
        if id == 0 {
            let root = self.root.clone();
            self.lea_str(&root, "x0");
            self.call("gn_v_set_root");
            self.mov_imm("x0", self.m.funcs.len() as i64);
            self.gaddr("gn_fn_names", "x1");
            self.gaddr("gn_fn_tasks", "x2");
            self.call("gn_set_fn_names");
            for (i, rec) in self.m.records.iter().enumerate() {
                self.lea_str(&rec.name.clone(), "x0");
                self.mov_imm("x1", rec.fields.len() as i64);
                self.gaddr(&format!("gn_recnames{}", i), "x2");
                self.gaddr(&format!("gn_rectypes{}", i), "x3");
                self.call("gn_v_record_type");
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
                Term::Jmp(t) => self.emit(&format!("b .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    match block.insts.last() {
                        Some(Inst::CmpI(d, op, ..)) if d == c && fused.contains(c) => {
                            self.emit(&format!("b.{} .L{}_{}", cond(op), id, t));
                        }
                        _ => {
                            let x = self.opnd(*c, "x9");
                            self.emit(&format!("cbnz {}, .L{}_{}", x, id, t));
                        }
                    }
                    self.emit(&format!("b .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match r {
                        Some(r) if id != 0 => {
                            self.ld(*r, "x9");
                            self.st_off("x9", ctx.retval);
                            if f.regs[*r] == IrTy::Val {
                                self.st("xzr", *r); // handed to the caller
                            }
                        }
                        _ if f.ret == IrTy::Val && id != 0 => {
                            self.call("gn_v_none");
                            self.st_off("x0", ctx.retval);
                        }
                        _ => self.st_off("xzr", ctx.retval),
                    }
                    self.emit(&format!("b .Lret{}", id));
                }
            }
        }
        self.here(&format!(".Lret{}", id));
        for r in 0..n {
            if f.regs[r] == IrTy::Val && !lazy.contains_key(&r) {
                self.ld(r, "x0");
                self.call("gn_v_drop");
            }
        }
        self.gld("gn_depth", "x9");
        self.emit("sub x9, x9, #1");
        self.gst("x9", "gn_depth");
        self.ld_off(ctx.retval, "x0");
        self.emit("fmov d0, x0");
        for (k, m) in used.iter().enumerate() {
            self.ld_off(save_off + 8 * k, m);
        }
        self.in_reg.clear();
        self.fused.clear();
        self.emit("mov sp, x29");
        self.emit("ldp x29, x30, [sp], #16");
        self.emit("ret");
        Ok(())
    }

    /// Stores a new value (in x0) into a val register, dropping the old one.
    fn set_val(&mut self, d: Reg) {
        self.emit("mov x9, x0");
        self.ld(d, "x0");
        self.st("x9", d);
        self.call("gn_v_drop");
    }

    /// Puts the given val registers into the scratch array; x = its address.
    fn scratch_array(&mut self, regs: &[Reg], ctx: &Ctx, f: &Func, lazy: &HashMap<Reg, Origin>, x: &str)
                     -> Result<(), NunnError> {
        for (i, r) in regs.iter().enumerate() {
            if f.regs[*r] != IrTy::Val || lazy.contains_key(r) {
                return Err(unsupported(format!("this call in {}()", f.name)));
            }
            self.ld(*r, "x9");
            self.st_off("x9", ctx.scratch + i * 8);
        }
        self.addr(ctx.scratch, x);
        Ok(())
    }

    /// Loads a container's declared type into x (a string, or null). Calls first.
    fn container_type(&mut self, c: &Option<Container>, x: &str) {
        match c {
            Some(Container { typ: Some(t), .. }) => self.lea_str(&t.clone(), x),
            Some(Container { field_of: Some((o, name)), .. }) => {
                self.ld(*o, "x0");
                self.lea_str(&name.clone(), "x1");
                self.call("gn_v_field_type");
                self.emit(&format!("mov {}, x0", x));
            }
            _ => self.emit(&format!("mov {}, #0", x)),
        }
    }

    fn place(c: &Option<Container>) -> String {
        c.as_ref().map(|c| c.place.clone()).unwrap_or_default()
    }

    /// A runtime call taking val registers (and a line), giving a new value.
    fn call_val(&mut self, d: Reg, func: &str, args: &[Reg], line: Option<usize>) {
        for (i, a) in args.iter().enumerate() {
            self.ld(*a, &format!("x{}", i));
        }
        if let Some(l) = line {
            self.mov_imm(&format!("x{}", args.len()), l as i64);
        }
        self.call(func);
        self.set_val(d);
    }

    /// Calls a runtime function with registers as they are (a decimal as its bits) and the line.
    fn call_words(&mut self, func: &str, args: &[Reg], line: usize) {
        for (i, a) in args.iter().enumerate() {
            self.ld(*a, &format!("x{}", i));
        }
        self.mov_imm(&format!("x{}", args.len()), line as i64);
        self.call(func);
    }

    fn check(&mut self, s: Reg, c: &TypeCheck, line: usize) {
        self.ld(s, "x0");
        self.lea_str(&c.typ, "x1");
        self.lea_str(&c.name, "x2");
        match &c.who {
            Some(w) => self.lea_str(w, "x3"),
            None => self.emit("mov x3, #0"),
        }
        self.mov_imm("x4", line as i64);
        self.call("gn_v_check");
    }

    fn inst(&mut self, inst: &Inst, f: &Func, lazy: &HashMap<Reg, Origin>, ctx: &Ctx) -> Result<(), NunnError> {
        use Inst::*;
        let ty = |r: Reg| f.regs[r];
        if let Some(d) = writes(inst).first() {
            if lazy.contains_key(d) {
                if let CallBuiltin(d, name, args, line) = inst {
                    return self.math(*d, name, args, *line, lazy);
                }
                return Ok(());
            }
        }
        match inst {
            ConstI(d, v) => {
                match self.in_reg.get(d).cloned() {
                    Some(m) => self.mov_imm(&m, *v),
                    None => {
                        self.mov_imm("x9", *v);
                        self.st("x9", *d);
                    }
                }
            }
            ConstF(d, v) => {
                self.mov_imm("x9", v.to_bits() as i64);
                self.st("x9", *d);
            }
            ConstB(d, v) => {
                self.emit(&format!("mov x9, #{}", *v as i64));
                self.st("x9", *d);
            }
            ConstV(d, v) => {
                match v {
                    Value::Text(s) => {
                        self.lea_str(&s.to_string(), "x0");
                        self.call("gn_v_text");
                    }
                    Value::None => self.call("gn_v_none"),
                    Value::Int(i) => {
                        self.mov_imm("x0", *i);
                        self.call("gn_v_int");
                    }
                    Value::Float(x) => {
                        self.mov_imm("x9", x.to_bits() as i64);
                        self.emit("fmov d0, x9");
                        self.call("gn_v_float");
                    }
                    Value::Bool(b) => {
                        self.emit(&format!("mov x0, #{}", *b as i64));
                        self.call("gn_v_bool");
                    }
                    Value::Builtin(name) => {
                        self.lea_str(name, "x0");
                        self.call("gn_v_builtin");
                    }
                    Value::Qty(q) => {
                        for (i, p) in q.dims.iter().enumerate() {
                            self.mov_imm("x9", *p as i64);
                            self.st_off("x9", ctx.dims + i * 8);
                        }
                        self.mov_imm("x9", q.value.to_bits() as i64);
                        self.emit("fmov d0, x9");
                        self.addr(ctx.dims, "x0");
                        match &q.label {
                            Some(l) => self.lea_str(&l.to_string(), "x1"),
                            None => self.emit("mov x1, #0"),
                        }
                        self.mov_imm("x9", q.scale.to_bits() as i64);
                        self.emit("fmov d1, x9");
                        self.call("gn_v_qty");
                    }
                    other => return Err(unsupported(format!("the constant {}", crate::runtime::show(other)))),
                }
                self.set_val(*d);
            }
            Copy(d, s) => {
                if ty(*s) == IrTy::Val {
                    self.ld(*s, "x0");
                    self.call("gn_v_clone");
                    self.set_val(*d);
                } else {
                    let x = self.opnd(*s, "x9");
                    self.st(&x, *d);
                }
            }
            Own(d, s) => {
                self.ld(*s, "x0");
                self.call("gn_v_own");
                self.set_val(*d);
            }
            Box(d, s) => {
                match ty(*s) {
                    IrTy::I64 => {
                        self.ld(*s, "x0");
                        self.call("gn_v_int");
                    }
                    IrTy::Bool => {
                        self.ld(*s, "x0");
                        self.call("gn_v_bool");
                    }
                    IrTy::F64 => {
                        self.ld(*s, "d0");
                        self.call("gn_v_float");
                    }
                    IrTy::Val => {
                        self.ld(*s, "x0");
                        self.call("gn_v_clone");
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
                self.ld(*s, "x0");
                if ty(*d) == IrTy::F64 {
                    self.call("gn_v_to_f64");
                    self.st("d0", *d);
                } else {
                    self.call("gn_v_to_i64");
                    self.st("x0", *d);
                }
            }
            IntToF64(d, s) => {
                let x = self.opnd(*s, "x9");
                self.emit(&format!("scvtf d0, {}", x));
                self.st("d0", *d);
            }
            BinI(d, op, a, b, line) => {
                let xa = self.opnd(*a, "x0");
                let xb = self.opnd(*b, "x1");
                match *op {
                    "+" | "-" => {
                        let ins = if *op == "+" { "adds" } else { "subs" };
                        self.emit(&format!("{} x10, {}, {}", ins, xa, xb));
                        self.guard("vc", *line, BIG, BIG_HINT);
                    }
                    "*" => {
                        self.emit(&format!("mul x10, {}, {}", xa, xb));
                        self.emit(&format!("smulh x11, {}, {}", xa, xb));
                        self.emit("cmp x11, x10, asr #63");
                        self.guard("eq", *line, BIG, BIG_HINT);
                    }
                    "%" => {
                        let l = self.next_label();
                        self.emit(&format!("cbnz {}, {}", xb, l));
                        self.fail(*line, "division by zero", "check the divisor is not 0 before dividing");
                        self.here(&l);
                        // sdiv never traps; x % -1 comes out 0
                        self.emit(&format!("sdiv x11, {}, {}", xa, xb));
                        self.emit(&format!("msub x10, x11, {}, {}", xb, xa));
                        // Python: the remainder takes the divisor's sign
                        let done = self.next_label();
                        self.emit(&format!("cbz x10, {}", done));
                        self.emit(&format!("eor x11, x10, {}", xb));
                        self.emit(&format!("tbz x11, #63, {}", done));
                        self.emit(&format!("add x10, x10, {}", xb));
                        self.here(&done);
                    }
                    "bit_and" | "bit_or" | "bit_xor" | "wrap_add" | "wrap_mul" => {
                        let ins = match *op {
                            "bit_and" => "and", "bit_or" => "orr", "bit_xor" => "eor", "wrap_add" => "add", _ => "mul",
                        };
                        self.emit(&format!("{} x10, {}, {}", ins, xa, xb));
                    }
                    func => {
                        self.emit(&format!("mov x0, {}", xa));
                        self.emit(&format!("mov x1, {}", xb));
                        self.mov_imm("x2", *line as i64);
                        self.call(&format!("gn_{}", func));
                        self.emit("mov x10, x0");
                    }
                }
                self.st("x10", *d);
            }
            BinF(d, op, a, b, line) => {
                self.ld(*a, "d0");
                self.ld(*b, "d1");
                match *op {
                    "+" | "-" | "*" | "/" => {
                        if *op == "/" {
                            self.zero_check(*line);
                        }
                        let ins = match *op { "+" => "fadd", "-" => "fsub", "*" => "fmul", _ => "fdiv" };
                        self.emit(&format!("{} d0, d0, d1", ins));
                    }
                    "%" => {
                        self.zero_check(*line);
                        self.call("gn_fmod");
                    }
                    "^" => {
                        self.mov_imm("x0", *line as i64);
                        self.call("gn_pow");
                    }
                    other => return Err(unsupported(format!("the decimal operator {}", other))),
                }
                self.st("d0", *d);
            }
            CmpI(d, op, a, b) | CmpB(d, op, a, b) => {
                let xa = self.opnd(*a, "x0");
                let xb = self.opnd(*b, "x1");
                self.emit(&format!("cmp {}, {}", xa, xb));
                if self.fused.contains(d) {
                    return Ok(()); // the branch after it reads the flags
                }
                self.emit(&format!("cset x9, {}", cond(op)));
                self.st("x9", *d);
            }
            CmpF(d, op, a, b) => {
                // after fcmp, these conditions are false when either side is NaN (except !=)
                let c = match *op {
                    "==" => "eq", "!=" => "ne", "<" => "mi", "<=" => "ls", ">" => "gt", _ => "ge",
                };
                self.ld(*a, "d0");
                self.ld(*b, "d1");
                self.emit("fcmp d0, d1");
                self.emit(&format!("cset x9, {}", c));
                self.st("x9", *d);
            }
            Not(d, s) => {
                let x = self.opnd(*s, "x9");
                self.emit(&format!("eor x9, {}, #1", x));
                self.st("x9", *d);
            }
            NegI(d, s, line) => {
                let x = self.opnd(*s, "x9");
                self.emit(&format!("negs x9, {}", x));
                self.guard("vc", *line, BIG, BIG_HINT);
                self.st("x9", *d);
            }
            NegF(d, s) => {
                self.ld(*s, "d0");
                self.emit("fneg d0, d0");
                self.st("d0", *d);
            }
            BinV(d, op, a, b, line) => {
                self.lea_str(op, "x0");
                self.ld(*a, "x1");
                self.ld(*b, "x2");
                self.mov_imm("x3", *line as i64);
                self.call("gn_v_binop");
                self.set_val(*d);
            }
            NegV(d, s, line) => self.call_val(*d, "gn_v_neg", &[*s], Some(*line)),
            Truthy(d, s, line) => {
                self.ld(*s, "x0");
                self.mov_imm("x1", *line as i64);
                self.call("gn_v_truthy");
                self.st("x0", *d);
            }
            MakeList(d, xs) => {
                self.scratch_array(xs, ctx, f, lazy, "x1")?;
                self.mov_imm("x0", xs.len() as i64);
                self.call("gn_v_list");
                self.set_val(*d);
            }
            Range(d, a, b, line) => self.call_val(*d, "gn_v_range", &[*a, *b], Some(*line)),
            Items(d, s, line) => self.call_val(*d, "gn_v_items", &[*s], Some(*line)),
            Len(d, s) => {
                self.ld(*s, "x0");
                self.call("gn_v_len");
                self.st("x0", *d);
            }
            Index(d, a, i, line) if ty(*i) == IrTy::I64 => {
                let func = typed("gn_v_at", ty(*d));
                if ty(*d) == IrTy::Val {
                    self.call_val(*d, &func, &[*a, *i], Some(*line));
                } else {
                    self.call_words(&func, &[*a, *i], *line);
                    self.st("x0", *d);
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
                self.container_type(c, "x3");
                self.lea_str(&Self::place(c), "x4");
                self.ld(*a, "x0");
                self.ld(*i, "x1");
                self.ld(*v, "x2");
                self.mov_imm("x5", *line as i64);
                self.call("gn_v_setindex");
            }
            Push(l, v, c, line) => {
                self.container_type(c, "x2");
                self.lea_str(&Self::place(c), "x3");
                self.ld(*l, "x0");
                self.ld(*v, "x1");
                self.mov_imm("x4", *line as i64);
                self.call("gn_v_push");
            }
            CheckType(s, c, line) => self.check(*s, c, *line),
            CheckConv(d, s, c, line) => {
                self.check(*s, c, *line);
                self.ld(*s, "x0");
                self.lea_str(&c.typ, "x1");
                self.call("gn_v_conv");
                self.set_val(*d);
            }
            NewMap(d) => {
                self.call("gn_v_map");
                self.set_val(*d);
            }
            CheckKey(k, line) => {
                self.ld(*k, "x0");
                self.mov_imm("x1", *line as i64);
                self.call("gn_v_checkkey");
            }
            Remove(m, k, line) => {
                self.ld(*m, "x0");
                self.ld(*k, "x1");
                self.mov_imm("x2", *line as i64);
                self.call("gn_v_remove");
            }
            MakeRec(d, t, xs) => {
                self.scratch_array(xs, ctx, f, lazy, "x1")?;
                self.mov_imm("x0", *t as i64);
                self.call("gn_v_record");
                self.set_val(*d);
            }
            GetField(d, o, name, line) => {
                self.ld(*o, "x0");
                self.lea_str(name, "x1");
                self.mov_imm("x2", *line as i64);
                self.call("gn_v_field");
                self.set_val(*d);
            }
            SetField(o, name, v, line) => {
                self.ld(*o, "x0");
                self.lea_str(name, "x1");
                self.ld(*v, "x2");
                self.mov_imm("x3", *line as i64);
                self.call("gn_v_setfield");
            }
            Convert(d, s, dims, label, scale, line) => {
                for (i, p) in dims.iter().enumerate() {
                    self.mov_imm("x9", *p as i64);
                    self.st_off("x9", ctx.dims + i * 8);
                }
                self.ld(*s, "x0");
                self.addr(ctx.dims, "x1");
                self.lea_str(label, "x2");
                self.mov_imm("x9", scale.to_bits() as i64);
                self.emit("fmov d0, x9");
                self.mov_imm("x3", *line as i64);
                self.call("gn_v_convert");
                self.set_val(*d);
            }
            CallBuiltin(d, name, args, line) => {
                if *name == "print" {
                    return self.print(args, lazy, f);
                }
                self.scratch_array(args, ctx, f, lazy, "x2")?;
                self.mov_imm("x1", args.len() as i64);
                self.lea_str(name, "x0");
                self.mov_imm("x3", *line as i64);
                self.call("gn_v_builtin_call");
                self.set_val(*d);
            }
            Call(d, fi, args, line) => {
                // val arguments are handed over as copies the callee owns
                for (i, a) in args.iter().enumerate() {
                    if ty(*a) == IrTy::Val {
                        self.ld(*a, "x0");
                        self.call("gn_v_clone");
                        self.st_off("x0", ctx.scratch + i * 8);
                    }
                }
                self.mov_imm("x9", *line as i64);
                self.gst("x9", "gn_call_line");
                let (mut ni, mut nf) = (0, 0);
                for (i, a) in args.iter().enumerate() {
                    match ty(*a) {
                        IrTy::F64 => {
                            self.ld(*a, &format!("d{}", nf));
                            nf += 1;
                        }
                        t => {
                            if ni < 8 {
                                let x = format!("x{}", ni);
                                if t == IrTy::Val {
                                    self.ld_off(ctx.scratch + i * 8, &x);
                                } else {
                                    self.ld(*a, &x);
                                }
                            }
                            ni += 1;
                        }
                    }
                }
                if nf > 8 {
                    return Err(unsupported("a call with more than 8 decimal values".into()));
                }
                // whole-number and val values after the 8th go on the stack (x9 and x17
                // only, x0-x7 and d0-d7 are loaded), sp kept 16-byte aligned
                let extra: Vec<(usize, Reg)> = args.iter().enumerate().filter(|(_, a)| ty(**a) != IrTy::F64)
                    .skip(8).map(|(i, a)| (i, *a)).collect();
                let room = (extra.len() * 8 + 15) / 16 * 16;
                if room > 2032 {
                    return Err(unsupported("a call with more than 250 values".into()));
                }
                if room > 0 {
                    self.emit(&format!("sub sp, sp, #{}", room));
                    self.bias = room;
                    for (k, (i, a)) in extra.iter().enumerate() {
                        if ty(*a) == IrTy::Val {
                            self.ld_off(ctx.scratch + i * 8, "x9");
                        } else {
                            self.ld(*a, "x9");
                        }
                        self.bias = 0;
                        self.st_off("x9", 8 * k);
                        self.bias = room;
                    }
                    self.bias = 0;
                }
                self.call(&format!("gn_f{}", fi));
                if room > 0 {
                    self.emit(&format!("add sp, sp, #{}", room));
                }
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.st("d0", *d),
                    IrTy::Val => self.set_val(*d),
                    _ => self.st("x0", *d),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let (msg, hint) = (format!("'{}' has not been declared", gl.name),
                                   format!("declare it first: let {} = ...", gl.name));
                let val = gl.ty == IrTy::Val;
                self.gld(&format!("gn_ginit{}", g), "x9");
                let ok = self.next_label();
                self.emit(&format!("cbnz x9, {}", ok));
                self.fail(*line, &msg, &hint);
                self.here(&ok);
                if val {
                    self.gld(&format!("gn_g{}", g), "x0");
                    self.call("gn_v_clone");
                    self.set_val(*d);
                } else {
                    self.gld(&format!("gn_g{}", g), "x9");
                    self.st("x9", *d);
                }
            }
            GlobalSet(g, s) => {
                let sym = format!("gn_g{}", g);
                if self.m.globals[*g].ty == IrTy::Val {
                    self.ld(*s, "x0");
                    self.call("gn_v_clone");
                    self.gaddr(&sym, "x10");
                    self.emit("ldr x9, [x10]");
                    self.emit("str x0, [x10]");
                    self.emit("mov x0, x9");
                    self.call("gn_v_drop");
                } else {
                    self.ld(*s, "x9");
                    self.gst("x9", &sym);
                }
                self.emit("mov x9, #1");
                self.gst("x9", &format!("gn_ginit{}", g));
            }
            Import(init) => {
                let done = self.next_label();
                let flag = format!("gn_imported{}", init);
                self.gld(&flag, "x9");
                self.emit(&format!("cbnz x9, {}", done));
                self.emit("mov x9, #1");
                self.gst("x9", &flag);
                self.gld("gn_cur_file", "x9");
                self.st_off("x9", ctx.saved_file);
                self.gaddr(&format!("gn_file{}", init), "x9");
                self.gst("x9", "gn_cur_file");
                self.call(&format!("gn_f{}", init));
                self.ld_off(ctx.saved_file, "x9");
                self.gst("x9", "gn_cur_file");
                self.here(&done);
            }
            LoopGuard(g, line) => {
                let x = self.opnd(*g, "x9");
                self.emit(&format!("add {}, {}, #1", x, x));
                self.st(&x, *g);
                self.mov_imm("x10", 10_000_000);
                self.emit(&format!("cmp {}, x10", x));
                self.guard("le", *line, "this loop ran 10 million times and was stopped",
                           "check that the loop condition eventually becomes false");
            }
            NewCell(d, v) => self.call_val(*d, "gn_v_cell", &[*v], None),
            CellGet(d, c) => self.call_val(*d, "gn_v_cell_get", &[*c], None),
            CellSet(c, v) => {
                self.ld(*c, "x0");
                self.ld(*v, "x1");
                self.call("gn_v_cell_set");
            }
            Closure(d, fi, cells) => {
                self.scratch_array(cells, ctx, f, lazy, "x2")?;
                self.mov_imm("x1", cells.len() as i64);
                self.mov_imm("x0", *fi as i64);
                self.call("gn_v_closure");
                self.set_val(*d);
            }
            FnRef(d, fi) => {
                self.mov_imm("x0", *fi as i64);
                self.call("gn_v_fn");
                self.set_val(*d);
            }
            CallVal(d, fv, args, line) => {
                if lazy.contains_key(fv) {
                    return Err(unsupported(format!("this call in {}()", f.name)));
                }
                self.scratch_array(args, ctx, f, lazy, "x2")?;
                self.mov_imm("x1", args.len() as i64);
                self.ld(*fv, "x0");
                self.mov_imm("x3", *line as i64);
                self.call("gn_v_callval");
                self.set_val(*d);
            }
            Charge(k, c, line) => {
                let skip = self.next_label();
                if let Some(c) = c {
                    let x = self.opnd(*c, "x9");
                    self.emit(&format!("cbz {}, {}", x, skip));
                }
                match k {
                    ChargeKind::Span(a, b) => {
                        self.ld(*a, "x0");
                        self.ld(*b, "x1");
                        self.mov_imm("x2", *line as i64);
                        self.call("gn_charge_span");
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
                        self.mov_imm("x0", kind as i64);
                        match v {
                            Some(r) => self.ld(r, "x1"),
                            None => self.emit("mov x1, #0"),
                        }
                        self.mov_imm("x2", n as i64);
                        self.mov_imm("x3", *line as i64);
                        self.call("gn_charge");
                    }
                }
                self.here(&skip);
            }
            NewKey(d, m, k) => {
                self.ld(*m, "x0");
                self.ld(*k, "x1");
                self.call("gn_v_newkey");
                self.st("x0", *d);
            }
            TaskEnter(name, budget, latency, power) => {
                self.lea_str(name, "x0");
                match budget {
                    Some((r, l)) => {
                        self.ld(*r, "x1");
                        self.mov_imm("x2", *l as i64);
                    }
                    None => {
                        self.emit("mov x1, #0");
                        self.emit("mov x2, #0");
                    }
                }
                match latency {
                    Some((r, l)) => {
                        self.ld(*r, "x3");
                        self.mov_imm("x4", *l as i64);
                    }
                    None => {
                        self.emit("mov x3, #0");
                        self.emit("mov x4, #0");
                    }
                }
                match power {
                    Some(p) => self.lea_str(p, "x5"),
                    None => self.emit("mov x5, #0"),
                }
                self.call("gn_task_enter");
            }
            TaskLeave => {
                self.ld_off(ctx.saved_line, "x0");
                self.call("gn_task_leave");
            }
            NoResult(name, typ) => {
                let msg = format!("{}() should give back {} but ended without a result", name, typ);
                let hint = format!("end every path through {}() with return ...", name);
                self.ld_off(ctx.saved_line, "x0");
                self.fail_x0(&msg, &hint);
            }
        }
        Ok(())
    }

    /// gn_b<id>(args, line): calls function `id` with boxed arguments and gives back a
    /// boxed result (see x86.rs).
    fn boxed_entry(&mut self, id: usize, f: &Func) -> Result<(), NunnError> {
        let n = f.params.len();
        let (ni, nf) = f.params.iter().fold((0, 0), |(i, x), p| if f.regs[*p] == IrTy::F64 { (i, x + 1) } else { (i + 1, x) });
        if ni > 8 || nf > 8 {
            return Err(unsupported(format!("{}() as a value (too many parameters)", f.name)));
        }
        let room = (n * 8 + 15) / 16 * 16;
        let _ = writeln!(self.out, "\n    .p2align 2\ngn_b{}:  // {} as a value", id, f.name);
        self.emit("stp x29, x30, [sp, #-32]!");
        self.emit("mov x29, sp");
        self.emit("stp x19, x20, [sp, #16]");
        if room > 0 {
            if room < 4096 {
                self.emit(&format!("sub sp, sp, #{}", room));
            } else {
                self.mov_imm("x17", room as i64);
                self.emit("sub sp, sp, x17");
            }
        }
        self.emit("mov x19, x0");
        self.emit("mov x20, x1");
        for (i, p) in f.params.iter().enumerate() {
            self.emit(&format!("ldr x0, [x19, #{}]", i * 8));
            match f.regs[*p] {
                IrTy::Val => {
                    self.call("gn_v_clone");
                    self.st_off("x0", i * 8);
                }
                IrTy::F64 => {
                    self.call("gn_v_to_f64");
                    self.st_off("d0", i * 8);
                }
                _ => {
                    self.call("gn_v_to_i64");
                    self.st_off("x0", i * 8);
                }
            }
        }
        self.gst("x20", "gn_call_line");
        let (mut ii, mut fi) = (0, 0);
        for (i, p) in f.params.iter().enumerate() {
            if f.regs[*p] == IrTy::F64 {
                self.ld_off(i * 8, &format!("d{}", fi));
                fi += 1;
            } else {
                self.ld_off(i * 8, &format!("x{}", ii));
                ii += 1;
            }
        }
        self.call(&format!("gn_f{}", id));
        match f.ret {
            IrTy::Val => {}
            IrTy::I64 => self.call("gn_v_int"),
            IrTy::F64 => self.call("gn_v_float"),
            IrTy::Bool => self.call("gn_v_bool"),
        }
        self.emit("mov sp, x29");
        self.emit("ldp x19, x20, [sp, #16]");
        self.emit("ldp x29, x30, [sp], #32");
        self.emit("ret");
        Ok(())
    }

    fn unbox_lazy(&mut self, d: Reg, s: Reg, o: &Origin, check: &Option<TypeCheck>, line: usize, f: &Func)
                  -> Result<(), NunnError> {
        match (o, check) {
            (Origin::Native, None) => {
                self.ld(s, "x9");
                self.st("x9", d);
            }
            (Origin::Boxed(r, _), None) => {
                self.ld(*r, "x9");
                self.st("x9", d);
            }
            (Origin::IntDiv(a, b, dl), Some(check)) => {
                if crate::types::split_type(&check.typ).0 == "int" {
                    self.int_divide(*a, *b, *dl);
                    let who = check.who.clone().unwrap_or_else(|| format!("'{}'", check.name));
                    self.emit("cmp x2, #0");
                    self.guard("eq", line, &format!("{} should be int but got f64", who), "");
                    self.st("x0", d);
                } else {
                    self.int_divide(*a, *b, *dl);
                    self.int_quotient_f64(*a, *b);
                    self.st("d0", d);
                }
            }
            _ => return Err(unsupported(format!("{}() (a value only known while running)", f.name))),
        }
        Ok(())
    }

    /// d0 = a / b as decimals
    fn int_quotient_f64(&mut self, a: Reg, b: Reg) {
        let xa = self.opnd(a, "x9");
        self.emit(&format!("scvtf d0, {}", xa));
        let xb = self.opnd(b, "x10");
        self.emit(&format!("scvtf d1, {}", xb));
        self.emit("fdiv d0, d0, d1");
    }

    fn print(&mut self, args: &[Reg], lazy: &HashMap<Reg, Origin>, f: &Func) -> Result<(), NunnError> {
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.call("gn_print_space");
            }
            match lazy.get(a).cloned() {
                Some(Origin::Text(s)) => {
                    self.lea_str(&s, "x0");
                    self.call("gn_print_text");
                }
                Some(Origin::None) => self.call("gn_print_none"),
                Some(Origin::Boxed(r, IrTy::I64)) => {
                    self.ld(r, "x0");
                    self.call("gn_print_i64");
                }
                Some(Origin::Boxed(r, IrTy::Bool)) => {
                    self.ld(r, "x0");
                    self.call("gn_print_bool");
                }
                Some(Origin::Boxed(r, IrTy::F64)) => {
                    self.ld(r, "d0");
                    self.call("gn_print_f64");
                }
                Some(Origin::IntDiv(x, y, dl)) => {
                    let (exact, done) = (self.next_label(), self.next_label());
                    self.int_divide(x, y, dl);
                    self.emit(&format!("cbz x2, {}", exact));
                    self.int_quotient_f64(x, y);
                    self.call("gn_print_f64");
                    self.emit(&format!("b {}", done));
                    self.here(&exact);
                    self.call("gn_print_i64");
                    self.here(&done);
                }
                Some(_) => return Err(unsupported(format!("printing this value in {}()", f.name))),
                None => {
                    self.ld(*a, "x0");
                    self.call("gn_v_print");
                }
            }
        }
        self.call("gn_print_end");
        Ok(())
    }

    /// A one-number maths built-in on a machine number, kept in the lazy register's slot.
    fn math(&mut self, d: Reg, name: &str, args: &[Reg], line: usize, lazy: &HashMap<Reg, Origin>)
            -> Result<(), NunnError> {
        let Some(Origin::Boxed(src, t)) = lazy.get(&args[0]).cloned() else {
            return Err(unsupported(format!("{}() with this value", name)));
        };
        if t == IrTy::I64 {
            let x = self.opnd(src, "x9");
            self.emit(&format!("scvtf d0, {}", x));
        } else {
            self.ld(src, "d0");
        }
        match name {
            "sqrt" => {
                self.emit("fcmp d0, #0.0");
                self.guard("pl", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("fsqrt d0, d0");
            }
            "log" => {
                self.emit("fcmp d0, #0.0");
                self.guard("hi", line, "log() could not use those values (math domain error)", "");
                self.call("log");
            }
            "sin" | "cos" | "tan" | "exp" => self.call(name),
            "floor" | "ceil" => {
                if t == IrTy::I64 {
                    self.ld(src, "x9");
                } else {
                    self.mov_imm("x0", line as i64);
                    self.call(if name == "floor" { "gn_floor" } else { "gn_ceil" });
                    self.emit("mov x9, x0");
                }
                self.st("x9", d);
                return Ok(());
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        self.st("d0", d);
        Ok(())
    }

    /// x0 = a / b, x2 = remainder (truncated); b = 0 is the interpreter's error.
    fn int_divide(&mut self, a: Reg, b: Reg, line: usize) {
        self.ld(b, "x1");
        let ok = self.next_label();
        self.emit(&format!("cbnz x1, {}", ok));
        self.fail(line, "division by zero", "check the divisor is not 0 before dividing");
        self.here(&ok);
        self.ld(a, "x0");
        let (general, done) = (self.next_label(), self.next_label());
        self.emit("cmn x1, #1");
        self.emit(&format!("b.ne {}", general));
        self.emit("negs x0, x0");
        self.guard("vc", line, BIG, BIG_HINT);
        self.emit("mov x2, #0");
        self.emit(&format!("b {}", done));
        self.here(&general);
        self.emit("sdiv x3, x0, x1");
        self.emit("msub x2, x3, x1, x0");
        self.emit("mov x0, x3");
        self.here(&done);
    }

    /// d1 is the divisor: 0 stops the program (NaN does not).
    fn zero_check(&mut self, line: usize) {
        self.emit("fcmp d1, #0.0");
        self.guard("ne", line, "division by zero", "check the divisor is not 0 before dividing");
    }
}
