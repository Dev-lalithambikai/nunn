//! RISC-V code generation (RV64GC, Linux lp64d ABI): RISC-V boards and the open
//! hardware AIOS wants to run on.
//!
//! The same plan as arm64.rs, instruction for instruction where RISC-V has one: whole
//! numbers, decimals and true/false are machine values; `val` registers are pointers
//! handled by the runtime library (the same C interface on every machine). The shared
//! analyses (lazy values, comparisons that only feed a branch, register choice) come
//! from x86.rs, so every target compiles a program the same way.
//!
//! RISC-V has no flags: a comparison that only decides the branch after it becomes one
//! compare-and-branch instruction, and overflow is found by comparing results (`add`
//! then `slt`; `mul` with `mulh`). Conditional branches reach only 4 KB, so a branch to
//! another block jumps over a `j` (which reaches 1 MB).
//!
//! Frame: ra and s0 are pushed, s0 = the frame, then `sp` points at the slots. IR
//! register r lives at 8r(sp) (or in one of s1-s11); after the registers come the saved
//! call line, the return value, the saved module file, the scratch array for argument
//! lists, the units array and the room for callee-saved registers. t0-t2 are scratch,
//! t3 forms global addresses and t4 forms large frame offsets.

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::Value;
use crate::x86::{allocate, data_section, fusable, intern, lazy_regs, reachable, typed, unsupported, writes, Origin};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Callee-saved registers, kept across calls (s0 is the frame pointer).
const SAVED: [&str; 11] = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11"];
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

/// The compare-and-branch taken when `op` holds, and whether its operands swap.
fn branch(op: &str) -> (&'static str, bool) {
    match op {
        "==" => ("beq", false),
        "!=" => ("bne", false),
        "<" => ("blt", false),
        "<=" => ("bge", true),
        ">" => ("blt", true),
        _ => ("bge", false),
    }
}

/// The opposite branch (taken when `op` does not hold).
fn inverse(b: &str) -> &'static str {
    match b {
        "beq" => "bne",
        "bne" => "beq",
        "blt" => "bge",
        _ => "blt",
    }
}

fn fits12(v: i64) -> bool {
    (-2048..2048).contains(&v)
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
    g.out.push_str("    .option nopic\n    .text\n");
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

    fn li(&mut self, x: &str, v: i64) {
        self.emit(&format!("li {}, {}", x, v));
    }

    /// A memory operand for frame offset `off`; large offsets go through t4.
    fn mem(&mut self, off: usize) -> String {
        let off = off + self.bias;
        if fits12(off as i64) {
            return format!("{}(sp)", off);
        }
        self.li("t4", off as i64);
        self.emit("add t4, sp, t4");
        "0(t4)".to_string()
    }

    /// x = sp + off
    fn addr(&mut self, off: usize, x: &str) {
        let off = off + self.bias;
        if fits12(off as i64) {
            self.emit(&format!("addi {}, sp, {}", x, off));
        } else {
            self.li("t4", off as i64);
            self.emit(&format!("add {}, sp, t4", x));
        }
    }

    /// Loads a frame slot into x (an integer or an f register).
    fn ld_off(&mut self, off: usize, x: &str) {
        let m = self.mem(off);
        let op = if x.starts_with('f') { "fld" } else { "ld" };
        self.emit(&format!("{} {}, {}", op, x, m));
    }

    fn st_off(&mut self, x: &str, off: usize) {
        let m = self.mem(off);
        let op = if x.starts_with('f') { "fsd" } else { "sd" };
        self.emit(&format!("{} {}, {}", op, x, m));
    }

    /// Loads IR register r into machine register x.
    fn ld(&mut self, r: Reg, x: &str) {
        if let Some(m) = self.in_reg.get(&r).cloned() {
            if x.starts_with('f') {
                self.emit(&format!("fmv.d.x {}, {}", x, m));
            } else if x != m {
                self.emit(&format!("mv {}, {}", x, m));
            }
            return;
        }
        self.ld_off(r * 8, x);
    }

    /// Stores machine register x into IR register r.
    fn st(&mut self, x: &str, r: Reg) {
        if let Some(m) = self.in_reg.get(&r).cloned() {
            if x.starts_with('f') {
                self.emit(&format!("fmv.x.d {}, {}", m, x));
            } else if x != m {
                self.emit(&format!("mv {}, {}", m, x));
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
        self.emit(&format!("lla {}, {}", x, sym));
    }

    fn gld(&mut self, sym: &str, x: &str) {
        self.emit(&format!("lla t3, {}", sym));
        self.emit(&format!("ld {}, 0(t3)", x));
    }

    fn gst(&mut self, x: &str, sym: &str) {
        self.emit(&format!("lla t3, {}", sym));
        self.emit(&format!("sd {}, 0(t3)", x));
    }

    fn lea_str(&mut self, s: &str, x: &str) {
        let l = intern(&mut self.strings, s);
        self.gaddr(&l, x);
    }

    fn call(&mut self, f: &str) {
        self.emit(&format!("call {}", f));
    }

    /// fa-register = a decimal constant
    fn fconst(&mut self, fx: &str, v: f64) {
        self.li("t0", v.to_bits() as i64);
        self.emit(&format!("fmv.d.x {}, t0", fx));
    }

    /// Stops the program with the interpreter's message; a0 already holds the line.
    fn fail_a0(&mut self, msg: &str, hint: &str) {
        self.lea_str(msg, "a1");
        self.lea_str(hint, "a2");
        self.call("gn_fail");
    }

    fn fail(&mut self, line: usize, msg: &str, hint: &str) {
        self.li("a0", line as i64);
        self.fail_a0(msg, hint);
    }

    /// Skips a failure when the branch `ok` (for example "beqz t0") is taken.
    fn guard(&mut self, ok: &str, line: usize, msg: &str, hint: &str) {
        let l = self.next_label();
        self.emit(&format!("{}, {}", ok, l));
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
        let _ = writeln!(self.out, "\n    .globl {n}\n    .type {n}, @function\n    .p2align 2\n{n}:  # {}", f.name, n = name);
        self.emit("addi sp, sp, -16");
        self.emit("sd ra, 8(sp)");
        self.emit("sd s0, 0(sp)");
        self.emit("mv s0, sp");
        if fits12(frame as i64) {
            self.emit(&format!("addi sp, sp, -{}", frame));
        } else {
            self.li("t4", frame as i64);
            self.emit("sub sp, sp, t4");
        }
        for (k, m) in used.iter().enumerate() {
            self.st_off(m, save_off + 8 * k);
        }
        self.in_reg = regs;
        for r in 0..n {
            if f.regs[r] == IrTy::Val {
                self.st("zero", r);
            }
        }
        // a0-a7 and fa0-fa7 still hold the parameters: use t0 here
        self.gld("gn_call_line", "t0");
        self.st_off("t0", ctx.saved_line);
        self.gld("gn_depth", "t0");
        self.emit("addi t0, t0, 1");
        self.gst("t0", "gn_depth");
        self.li("t1", 900);
        self.guard("ble t0, t1", 0, "a function called itself too many times", "check that the recursion has a stopping case");
        let (mut ni, mut nf) = (0, 0);
        for r in &f.params {
            if f.regs[*r] == IrTy::F64 {
                if nf >= 8 {
                    return Err(unsupported(format!("{}() with more than 8 decimal parameters", f.name)));
                }
                self.st(&format!("fa{}", nf), *r);
                nf += 1;
            } else {
                if ni >= 8 {
                    // the 9th value on is on the stack, where the caller's sp was
                    self.emit(&format!("ld t0, {}(s0)", 16 + 8 * (ni - 8)));
                    self.st("t0", *r);
                } else {
                    self.st(&format!("a{}", ni), *r);
                }
                ni += 1;
            }
        }
        if id == 0 {
            let root = self.root.clone();
            self.lea_str(&root, "a0");
            self.call("gn_v_set_root");
            self.li("a0", self.m.funcs.len() as i64);
            self.gaddr("gn_fn_names", "a1");
            self.gaddr("gn_fn_tasks", "a2");
            self.call("gn_set_fn_names");
            for (i, rec) in self.m.records.iter().enumerate() {
                self.lea_str(&rec.name.clone(), "a0");
                self.li("a1", rec.fields.len() as i64);
                self.gaddr(&format!("gn_recnames{}", i), "a2");
                self.gaddr(&format!("gn_rectypes{}", i), "a3");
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
                Term::Jmp(t) => self.emit(&format!("j .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    let skip = self.next_label();
                    match block.insts.last() {
                        Some(Inst::CmpI(d, op, a, bb)) if d == c && fused.contains(c) => {
                            let (br, swap) = branch(op);
                            let xa = self.opnd(*a, "t0");
                            let xb = self.opnd(*bb, "t1");
                            let (x, y) = if swap { (xb, xa) } else { (xa, xb) };
                            self.emit(&format!("{} {}, {}, {}", inverse(br), x, y, skip));
                        }
                        _ => {
                            let x = self.opnd(*c, "t0");
                            self.emit(&format!("beqz {}, {}", x, skip));
                        }
                    }
                    self.emit(&format!("j .L{}_{}", id, t));
                    self.here(&skip);
                    self.emit(&format!("j .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match r {
                        Some(r) if id != 0 => {
                            self.ld(*r, "t0");
                            self.st_off("t0", ctx.retval);
                            if f.regs[*r] == IrTy::Val {
                                self.st("zero", *r); // handed to the caller
                            }
                        }
                        _ if f.ret == IrTy::Val && id != 0 => {
                            self.call("gn_v_none");
                            self.st_off("a0", ctx.retval);
                        }
                        _ => self.st_off("zero", ctx.retval),
                    }
                    self.emit(&format!("j .Lret{}", id));
                }
            }
        }
        self.here(&format!(".Lret{}", id));
        for r in 0..n {
            if f.regs[r] == IrTy::Val && !lazy.contains_key(&r) {
                self.ld(r, "a0");
                self.call("gn_v_drop");
            }
        }
        self.gld("gn_depth", "t0");
        self.emit("addi t0, t0, -1");
        self.gst("t0", "gn_depth");
        self.ld_off(ctx.retval, "a0");
        self.emit("fmv.d.x fa0, a0");
        for (k, m) in used.iter().enumerate() {
            self.ld_off(save_off + 8 * k, m);
        }
        self.in_reg.clear();
        self.fused.clear();
        self.emit("mv sp, s0");
        self.emit("ld ra, 8(sp)");
        self.emit("ld s0, 0(sp)");
        self.emit("addi sp, sp, 16");
        self.emit("ret");
        Ok(())
    }

    /// Stores a new value (in a0) into a val register, dropping the old one.
    fn set_val(&mut self, d: Reg) {
        self.emit("mv t0, a0");
        self.ld(d, "a0");
        self.st("t0", d);
        self.call("gn_v_drop");
    }

    /// Puts the given val registers into the scratch array; x = its address.
    fn scratch_array(&mut self, regs: &[Reg], ctx: &Ctx, f: &Func, lazy: &HashMap<Reg, Origin>, x: &str)
                     -> Result<(), NunnError> {
        for (i, r) in regs.iter().enumerate() {
            if f.regs[*r] != IrTy::Val || lazy.contains_key(r) {
                return Err(unsupported(format!("this call in {}()", f.name)));
            }
            self.ld(*r, "t0");
            self.st_off("t0", ctx.scratch + i * 8);
        }
        self.addr(ctx.scratch, x);
        Ok(())
    }

    /// Loads a container's declared type into x (a string, or null). Calls first.
    fn container_type(&mut self, c: &Option<Container>, x: &str) {
        match c {
            Some(Container { typ: Some(t), .. }) => self.lea_str(&t.clone(), x),
            Some(Container { field_of: Some((o, name)), .. }) => {
                self.ld(*o, "a0");
                self.lea_str(&name.clone(), "a1");
                self.call("gn_v_field_type");
                self.emit(&format!("mv {}, a0", x));
            }
            _ => self.emit(&format!("li {}, 0", x)),
        }
    }

    fn place(c: &Option<Container>) -> String {
        c.as_ref().map(|c| c.place.clone()).unwrap_or_default()
    }

    /// A runtime call taking val registers (and a line), giving a new value.
    fn call_val(&mut self, d: Reg, func: &str, args: &[Reg], line: Option<usize>) {
        for (i, a) in args.iter().enumerate() {
            self.ld(*a, &format!("a{}", i));
        }
        if let Some(l) = line {
            self.li(&format!("a{}", args.len()), l as i64);
        }
        self.call(func);
        self.set_val(d);
    }

    /// Calls a runtime function with registers as they are (a decimal as its bits) and the line.
    fn call_words(&mut self, func: &str, args: &[Reg], line: usize) {
        for (i, a) in args.iter().enumerate() {
            self.ld(*a, &format!("a{}", i));
        }
        self.li(&format!("a{}", args.len()), line as i64);
        self.call(func);
    }

    fn check(&mut self, s: Reg, c: &TypeCheck, line: usize) {
        self.ld(s, "a0");
        self.lea_str(&c.typ, "a1");
        self.lea_str(&c.name, "a2");
        match &c.who {
            Some(w) => self.lea_str(w, "a3"),
            None => self.emit("li a3, 0"),
        }
        self.li("a4", line as i64);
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
            ConstI(d, v) => match self.in_reg.get(d).cloned() {
                Some(m) => self.li(&m, *v),
                None => {
                    self.li("t0", *v);
                    self.st("t0", *d);
                }
            },
            ConstF(d, v) => {
                self.li("t0", v.to_bits() as i64);
                self.st("t0", *d);
            }
            ConstB(d, v) => {
                self.li("t0", *v as i64);
                self.st("t0", *d);
            }
            ConstV(d, v) => {
                match v {
                    Value::Text(s) => {
                        self.lea_str(&s.to_string(), "a0");
                        self.call("gn_v_text");
                    }
                    Value::None => self.call("gn_v_none"),
                    Value::Int(i) => {
                        self.li("a0", *i);
                        self.call("gn_v_int");
                    }
                    Value::Float(x) => {
                        self.fconst("fa0", *x);
                        self.call("gn_v_float");
                    }
                    Value::Bool(b) => {
                        self.li("a0", *b as i64);
                        self.call("gn_v_bool");
                    }
                    Value::Builtin(name) => {
                        self.lea_str(name, "a0");
                        self.call("gn_v_builtin");
                    }
                    Value::Qty(q) => {
                        for (i, p) in q.dims.iter().enumerate() {
                            self.li("t0", *p as i64);
                            self.st_off("t0", ctx.dims + i * 8);
                        }
                        self.fconst("fa0", q.value);
                        self.addr(ctx.dims, "a0");
                        match &q.label {
                            Some(l) => self.lea_str(&l.to_string(), "a1"),
                            None => self.emit("li a1, 0"),
                        }
                        self.fconst("fa1", q.scale);
                        self.call("gn_v_qty");
                    }
                    other => return Err(unsupported(format!("the constant {}", crate::runtime::show(other)))),
                }
                self.set_val(*d);
            }
            Copy(d, s) => {
                if ty(*s) == IrTy::Val {
                    self.ld(*s, "a0");
                    self.call("gn_v_clone");
                    self.set_val(*d);
                } else {
                    let x = self.opnd(*s, "t0");
                    self.st(&x, *d);
                }
            }
            Own(d, s) => {
                self.ld(*s, "a0");
                self.call("gn_v_own");
                self.set_val(*d);
            }
            Box(d, s) => {
                match ty(*s) {
                    IrTy::I64 => {
                        self.ld(*s, "a0");
                        self.call("gn_v_int");
                    }
                    IrTy::Bool => {
                        self.ld(*s, "a0");
                        self.call("gn_v_bool");
                    }
                    IrTy::F64 => {
                        self.ld(*s, "fa0");
                        self.call("gn_v_float");
                    }
                    IrTy::Val => {
                        self.ld(*s, "a0");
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
                self.ld(*s, "a0");
                if ty(*d) == IrTy::F64 {
                    self.call("gn_v_to_f64");
                    self.st("fa0", *d);
                } else {
                    self.call("gn_v_to_i64");
                    self.st("a0", *d);
                }
            }
            IntToF64(d, s) => {
                let x = self.opnd(*s, "t0");
                self.emit(&format!("fcvt.d.l fa0, {}", x));
                self.st("fa0", *d);
            }
            BinI(d, op, a, b, line) => {
                let xa = self.opnd(*a, "a0");
                let xb = self.opnd(*b, "a1");
                match *op {
                    "+" => {
                        // overflow when (b < 0) differs from (sum < a)
                        self.emit(&format!("add t1, {}, {}", xa, xb));
                        self.emit(&format!("slt t2, t1, {}", xa));
                        self.emit(&format!("sltz t0, {}", xb));
                        self.guard("beq t0, t2", *line, BIG, BIG_HINT);
                    }
                    "-" => {
                        // overflow when (b > 0) differs from (difference < a)
                        self.emit(&format!("sub t1, {}, {}", xa, xb));
                        self.emit(&format!("slt t2, t1, {}", xa));
                        self.emit(&format!("sgtz t0, {}", xb));
                        self.guard("beq t0, t2", *line, BIG, BIG_HINT);
                    }
                    "*" => {
                        self.emit(&format!("mul t1, {}, {}", xa, xb));
                        self.emit(&format!("mulh t2, {}, {}", xa, xb));
                        self.emit("srai t0, t1, 63");
                        self.guard("beq t0, t2", *line, BIG, BIG_HINT);
                    }
                    "%" => {
                        self.guard(&format!("bnez {}", xb), *line, "division by zero",
                                   "check the divisor is not 0 before dividing");
                        // rem never traps; x % -1 comes out 0
                        self.emit(&format!("rem t1, {}, {}", xa, xb));
                        // Python: the remainder takes the divisor's sign
                        let done = self.next_label();
                        self.emit(&format!("beqz t1, {}", done));
                        self.emit(&format!("xor t2, t1, {}", xb));
                        self.emit(&format!("bgez t2, {}", done));
                        self.emit(&format!("add t1, t1, {}", xb));
                        self.here(&done);
                    }
                    "bit_and" | "bit_or" | "bit_xor" | "wrap_add" | "wrap_mul" => {
                        let ins = match *op {
                            "bit_and" => "and", "bit_or" => "or", "bit_xor" => "xor", "wrap_add" => "add", _ => "mul",
                        };
                        self.emit(&format!("{} t1, {}, {}", ins, xa, xb));
                    }
                    func => {
                        self.emit(&format!("mv a0, {}", xa));
                        self.emit(&format!("mv a1, {}", xb));
                        self.li("a2", *line as i64);
                        self.call(&format!("gn_{}", func));
                        self.emit("mv t1, a0");
                    }
                }
                self.st("t1", *d);
            }
            BinF(d, op, a, b, line) => {
                self.ld(*a, "fa0");
                self.ld(*b, "fa1");
                match *op {
                    "+" | "-" | "*" | "/" => {
                        if *op == "/" {
                            self.zero_check(*line);
                        }
                        let ins = match *op { "+" => "fadd.d", "-" => "fsub.d", "*" => "fmul.d", _ => "fdiv.d" };
                        self.emit(&format!("{} fa0, fa0, fa1", ins));
                    }
                    "%" => {
                        self.zero_check(*line);
                        self.call("gn_fmod");
                    }
                    "^" => {
                        self.li("a0", *line as i64);
                        self.call("gn_pow");
                    }
                    other => return Err(unsupported(format!("the decimal operator {}", other))),
                }
                self.st("fa0", *d);
            }
            CmpI(d, op, a, b) | CmpB(d, op, a, b) => {
                if self.fused.contains(d) {
                    return Ok(()); // the branch after it compares
                }
                let xa = self.opnd(*a, "a0");
                let xb = self.opnd(*b, "a1");
                match *op {
                    "==" | "!=" => {
                        self.emit(&format!("sub t0, {}, {}", xa, xb));
                        self.emit(if *op == "==" { "seqz t0, t0" } else { "snez t0, t0" });
                    }
                    "<" => self.emit(&format!("slt t0, {}, {}", xa, xb)),
                    ">" => self.emit(&format!("slt t0, {}, {}", xb, xa)),
                    "<=" => {
                        self.emit(&format!("slt t0, {}, {}", xb, xa));
                        self.emit("xori t0, t0, 1");
                    }
                    _ => {
                        self.emit(&format!("slt t0, {}, {}", xa, xb));
                        self.emit("xori t0, t0, 1");
                    }
                }
                self.st("t0", *d);
            }
            CmpF(d, op, a, b) => {
                // each is false when either side is nan, except !=
                self.ld(*a, "fa0");
                self.ld(*b, "fa1");
                match *op {
                    "==" => self.emit("feq.d t0, fa0, fa1"),
                    "!=" => {
                        self.emit("feq.d t0, fa0, fa1");
                        self.emit("xori t0, t0, 1");
                    }
                    "<" => self.emit("flt.d t0, fa0, fa1"),
                    "<=" => self.emit("fle.d t0, fa0, fa1"),
                    ">" => self.emit("flt.d t0, fa1, fa0"),
                    _ => self.emit("fle.d t0, fa1, fa0"),
                }
                self.st("t0", *d);
            }
            Not(d, s) => {
                let x = self.opnd(*s, "t0");
                self.emit(&format!("xori t0, {}, 1", x));
                self.st("t0", *d);
            }
            NegI(d, s, line) => {
                let x = self.opnd(*s, "t1");
                // only the smallest whole number is its own negative (besides 0)
                let ok = self.next_label();
                self.emit(&format!("neg t0, {}", x));
                self.emit(&format!("bne t0, {}, {}", x, ok));
                self.emit(&format!("beqz {}, {}", x, ok));
                self.fail(*line, BIG, BIG_HINT);
                self.here(&ok);
                self.st("t0", *d);
            }
            NegF(d, s) => {
                self.ld(*s, "fa0");
                self.emit("fneg.d fa0, fa0");
                self.st("fa0", *d);
            }
            BinV(d, op, a, b, line) => {
                self.lea_str(op, "a0");
                self.ld(*a, "a1");
                self.ld(*b, "a2");
                self.li("a3", *line as i64);
                self.call("gn_v_binop");
                self.set_val(*d);
            }
            NegV(d, s, line) => self.call_val(*d, "gn_v_neg", &[*s], Some(*line)),
            Truthy(d, s, line) => {
                self.ld(*s, "a0");
                self.li("a1", *line as i64);
                self.call("gn_v_truthy");
                self.st("a0", *d);
            }
            MakeList(d, xs) => {
                self.scratch_array(xs, ctx, f, lazy, "a1")?;
                self.li("a0", xs.len() as i64);
                self.call("gn_v_list");
                self.set_val(*d);
            }
            Range(d, a, b, line) => self.call_val(*d, "gn_v_range", &[*a, *b], Some(*line)),
            Items(d, s, line) => self.call_val(*d, "gn_v_items", &[*s], Some(*line)),
            Len(d, s) => {
                self.ld(*s, "a0");
                self.call("gn_v_len");
                self.st("a0", *d);
            }
            Index(d, a, i, line) if ty(*i) == IrTy::I64 => {
                let func = typed("gn_v_at", ty(*d));
                if ty(*d) == IrTy::Val {
                    self.call_val(*d, &func, &[*a, *i], Some(*line));
                } else {
                    self.call_words(&func, &[*a, *i], *line);
                    self.st("a0", *d);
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
                self.container_type(c, "a3");
                self.lea_str(&Self::place(c), "a4");
                self.ld(*a, "a0");
                self.ld(*i, "a1");
                self.ld(*v, "a2");
                self.li("a5", *line as i64);
                self.call("gn_v_setindex");
            }
            Push(l, v, c, line) => {
                self.container_type(c, "a2");
                self.lea_str(&Self::place(c), "a3");
                self.ld(*l, "a0");
                self.ld(*v, "a1");
                self.li("a4", *line as i64);
                self.call("gn_v_push");
            }
            CheckType(s, c, line) => self.check(*s, c, *line),
            CheckConv(d, s, c, line) => {
                self.check(*s, c, *line);
                self.ld(*s, "a0");
                self.lea_str(&c.typ, "a1");
                self.call("gn_v_conv");
                self.set_val(*d);
            }
            NewMap(d) => {
                self.call("gn_v_map");
                self.set_val(*d);
            }
            CheckKey(k, line) => {
                self.ld(*k, "a0");
                self.li("a1", *line as i64);
                self.call("gn_v_checkkey");
            }
            Remove(m, k, line) => {
                self.ld(*m, "a0");
                self.ld(*k, "a1");
                self.li("a2", *line as i64);
                self.call("gn_v_remove");
            }
            MakeRec(d, t, xs) => {
                self.scratch_array(xs, ctx, f, lazy, "a1")?;
                self.li("a0", *t as i64);
                self.call("gn_v_record");
                self.set_val(*d);
            }
            GetField(d, o, name, line) => {
                self.ld(*o, "a0");
                self.lea_str(name, "a1");
                self.li("a2", *line as i64);
                self.call("gn_v_field");
                self.set_val(*d);
            }
            SetField(o, name, v, line) => {
                self.ld(*o, "a0");
                self.lea_str(name, "a1");
                self.ld(*v, "a2");
                self.li("a3", *line as i64);
                self.call("gn_v_setfield");
            }
            Convert(d, s, dims, label, scale, line) => {
                for (i, p) in dims.iter().enumerate() {
                    self.li("t0", *p as i64);
                    self.st_off("t0", ctx.dims + i * 8);
                }
                self.ld(*s, "a0");
                self.addr(ctx.dims, "a1");
                self.lea_str(label, "a2");
                self.fconst("fa0", *scale);
                self.li("a3", *line as i64);
                self.call("gn_v_convert");
                self.set_val(*d);
            }
            CallBuiltin(d, name, args, line) => {
                if *name == "print" {
                    return self.print(args, lazy, f);
                }
                self.scratch_array(args, ctx, f, lazy, "a2")?;
                self.li("a1", args.len() as i64);
                self.lea_str(name, "a0");
                self.li("a3", *line as i64);
                self.call("gn_v_builtin_call");
                self.set_val(*d);
            }
            Call(d, fi, args, line) => {
                // val arguments are handed over as copies the callee owns
                for (i, a) in args.iter().enumerate() {
                    if ty(*a) == IrTy::Val {
                        self.ld(*a, "a0");
                        self.call("gn_v_clone");
                        self.st_off("a0", ctx.scratch + i * 8);
                    }
                }
                self.li("t0", *line as i64);
                self.gst("t0", "gn_call_line");
                let (mut ni, mut nf) = (0, 0);
                for (i, a) in args.iter().enumerate() {
                    match ty(*a) {
                        IrTy::F64 => {
                            if nf >= 8 {
                                return Err(unsupported("a call with more than 8 decimal values".into()));
                            }
                            self.ld(*a, &format!("fa{}", nf));
                            nf += 1;
                        }
                        t => {
                            if ni < 8 {
                                let x = format!("a{}", ni);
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
                // whole-number and val values after the 8th go on the stack (t0 and t4
                // only, a0-a7 and fa0-fa7 are loaded), sp kept 16-byte aligned
                let extra: Vec<(usize, Reg)> = args.iter().enumerate().filter(|(_, a)| ty(**a) != IrTy::F64)
                    .skip(8).map(|(i, a)| (i, *a)).collect();
                let room = (extra.len() * 8 + 15) / 16 * 16;
                if room > 2032 {
                    return Err(unsupported("a call with more than 250 values".into()));
                }
                if room > 0 {
                    self.emit(&format!("addi sp, sp, -{}", room));
                    for (k, (i, a)) in extra.iter().enumerate() {
                        self.bias = room;
                        if ty(*a) == IrTy::Val {
                            self.ld_off(ctx.scratch + i * 8, "t0");
                        } else {
                            self.ld(*a, "t0");
                        }
                        self.bias = 0;
                        self.st_off("t0", 8 * k);
                    }
                }
                self.call(&format!("gn_f{}", fi));
                if room > 0 {
                    self.emit(&format!("addi sp, sp, {}", room));
                }
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.st("fa0", *d),
                    IrTy::Val => self.set_val(*d),
                    _ => self.st("a0", *d),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let (msg, hint) = (format!("'{}' has not been declared", gl.name),
                                   format!("declare it first: let {} = ...", gl.name));
                let val = gl.ty == IrTy::Val;
                self.gld(&format!("gn_ginit{}", g), "t0");
                self.guard("bnez t0", *line, &msg, &hint);
                if val {
                    self.gld(&format!("gn_g{}", g), "a0");
                    self.call("gn_v_clone");
                    self.set_val(*d);
                } else {
                    self.gld(&format!("gn_g{}", g), "t0");
                    self.st("t0", *d);
                }
            }
            GlobalSet(g, s) => {
                let sym = format!("gn_g{}", g);
                if self.m.globals[*g].ty == IrTy::Val {
                    self.ld(*s, "a0");
                    self.call("gn_v_clone");
                    self.gaddr(&sym, "t1");
                    self.emit("ld t0, 0(t1)");
                    self.emit("sd a0, 0(t1)");
                    self.emit("mv a0, t0");
                    self.call("gn_v_drop");
                } else {
                    self.ld(*s, "t0");
                    self.gst("t0", &sym);
                }
                self.li("t0", 1);
                self.gst("t0", &format!("gn_ginit{}", g));
            }
            Import(init) => {
                let done = self.next_label();
                let flag = format!("gn_imported{}", init);
                self.gld(&flag, "t0");
                self.emit(&format!("bnez t0, {}", done));
                self.li("t0", 1);
                self.gst("t0", &flag);
                self.gld("gn_cur_file", "t0");
                self.st_off("t0", ctx.saved_file);
                self.gaddr(&format!("gn_file{}", init), "t0");
                self.gst("t0", "gn_cur_file");
                self.call(&format!("gn_f{}", init));
                self.ld_off(ctx.saved_file, "t0");
                self.gst("t0", "gn_cur_file");
                self.here(&done);
            }
            LoopGuard(g, line) => {
                let x = self.opnd(*g, "t0");
                self.emit(&format!("addi {}, {}, 1", x, x));
                self.st(&x, *g);
                self.li("t1", 10_000_000);
                self.guard(&format!("ble {}, t1", x), *line, "this loop ran 10 million times and was stopped",
                           "check that the loop condition eventually becomes false");
            }
            NewCell(d, v) => self.call_val(*d, "gn_v_cell", &[*v], None),
            CellGet(d, c) => self.call_val(*d, "gn_v_cell_get", &[*c], None),
            CellSet(c, v) => {
                self.ld(*c, "a0");
                self.ld(*v, "a1");
                self.call("gn_v_cell_set");
            }
            Closure(d, fi, cells) => {
                self.scratch_array(cells, ctx, f, lazy, "a2")?;
                self.li("a1", cells.len() as i64);
                self.li("a0", *fi as i64);
                self.call("gn_v_closure");
                self.set_val(*d);
            }
            FnRef(d, fi) => {
                self.li("a0", *fi as i64);
                self.call("gn_v_fn");
                self.set_val(*d);
            }
            CallVal(d, fv, args, line) => {
                if lazy.contains_key(fv) {
                    return Err(unsupported(format!("this call in {}()", f.name)));
                }
                self.scratch_array(args, ctx, f, lazy, "a2")?;
                self.li("a1", args.len() as i64);
                self.ld(*fv, "a0");
                self.li("a3", *line as i64);
                self.call("gn_v_callval");
                self.set_val(*d);
            }
            Charge(k, c, line) => {
                let skip = self.next_label();
                if let Some(c) = c {
                    let x = self.opnd(*c, "t0");
                    self.emit(&format!("beqz {}, {}", x, skip));
                }
                match k {
                    ChargeKind::Span(a, b) => {
                        self.ld(*a, "a0");
                        self.ld(*b, "a1");
                        self.li("a2", *line as i64);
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
                        self.li("a0", kind as i64);
                        match v {
                            Some(r) => self.ld(r, "a1"),
                            None => self.emit("li a1, 0"),
                        }
                        self.li("a2", n as i64);
                        self.li("a3", *line as i64);
                        self.call("gn_charge");
                    }
                }
                self.here(&skip);
            }
            NewKey(d, m, k) => {
                self.ld(*m, "a0");
                self.ld(*k, "a1");
                self.call("gn_v_newkey");
                self.st("a0", *d);
            }
            TaskEnter(name, budget, latency, power) => {
                self.lea_str(name, "a0");
                match budget {
                    Some((r, l)) => {
                        self.ld(*r, "a1");
                        self.li("a2", *l as i64);
                    }
                    None => {
                        self.emit("li a1, 0");
                        self.emit("li a2, 0");
                    }
                }
                match latency {
                    Some((r, l)) => {
                        self.ld(*r, "a3");
                        self.li("a4", *l as i64);
                    }
                    None => {
                        self.emit("li a3, 0");
                        self.emit("li a4, 0");
                    }
                }
                match power {
                    Some(p) => self.lea_str(p, "a5"),
                    None => self.emit("li a5, 0"),
                }
                self.call("gn_task_enter");
            }
            TaskLeave => {
                self.ld_off(ctx.saved_line, "a0");
                self.call("gn_task_leave");
            }
            NoResult(name, typ) => {
                let msg = format!("{}() should give back {} but ended without a result", name, typ);
                let hint = format!("end every path through {}() with return ...", name);
                self.ld_off(ctx.saved_line, "a0");
                self.fail_a0(&msg, &hint);
            }
        }
        Ok(())
    }

    /// gn_b<id>(args, line): calls function `id` with boxed arguments and gives back a
    /// boxed result (see x86.rs). s1 keeps the arguments, s2 the line.
    fn boxed_entry(&mut self, id: usize, f: &Func) -> Result<(), NunnError> {
        let n = f.params.len();
        let (ni, nf) = f.params.iter().fold((0, 0), |(i, x), p| if f.regs[*p] == IrTy::F64 { (i, x + 1) } else { (i + 1, x) });
        if ni > 8 || nf > 8 {
            return Err(unsupported(format!("{}() as a value (too many parameters)", f.name)));
        }
        let room = (n * 8 + 15) / 16 * 16;
        let _ = writeln!(self.out, "\n    .type gn_b{id}, @function\n    .p2align 2\ngn_b{id}:  # {} as a value", f.name, id = id);
        self.emit("addi sp, sp, -32");
        self.emit("sd ra, 24(sp)");
        self.emit("sd s0, 16(sp)");
        self.emit("sd s1, 8(sp)");
        self.emit("sd s2, 0(sp)");
        self.emit("mv s0, sp");
        if room > 0 {
            if fits12(room as i64) {
                self.emit(&format!("addi sp, sp, -{}", room));
            } else {
                self.li("t4", room as i64);
                self.emit("sub sp, sp, t4");
            }
        }
        self.emit("mv s1, a0");
        self.emit("mv s2, a1");
        for (i, p) in f.params.iter().enumerate() {
            let off = i * 8;
            if fits12(off as i64) {
                self.emit(&format!("ld a0, {}(s1)", off));
            } else {
                self.li("t4", off as i64);
                self.emit("add t4, s1, t4");
                self.emit("ld a0, 0(t4)");
            }
            match f.regs[*p] {
                IrTy::Val => {
                    self.call("gn_v_clone");
                    self.st_off("a0", i * 8);
                }
                IrTy::F64 => {
                    self.call("gn_v_to_f64");
                    self.st_off("fa0", i * 8);
                }
                _ => {
                    self.call("gn_v_to_i64");
                    self.st_off("a0", i * 8);
                }
            }
        }
        self.gst("s2", "gn_call_line");
        let (mut ii, mut fi) = (0, 0);
        for (i, p) in f.params.iter().enumerate() {
            if f.regs[*p] == IrTy::F64 {
                self.ld_off(i * 8, &format!("fa{}", fi));
                fi += 1;
            } else {
                self.ld_off(i * 8, &format!("a{}", ii));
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
        self.emit("mv sp, s0");
        self.emit("ld ra, 24(sp)");
        self.emit("ld s0, 16(sp)");
        self.emit("ld s1, 8(sp)");
        self.emit("ld s2, 0(sp)");
        self.emit("addi sp, sp, 32");
        self.emit("ret");
        Ok(())
    }

    fn unbox_lazy(&mut self, d: Reg, s: Reg, o: &Origin, check: &Option<TypeCheck>, line: usize, f: &Func)
                  -> Result<(), NunnError> {
        match (o, check) {
            (Origin::Native, None) => {
                self.ld(s, "t0");
                self.st("t0", d);
            }
            (Origin::Boxed(r, _), None) => {
                self.ld(*r, "t0");
                self.st("t0", d);
            }
            (Origin::IntDiv(a, b, dl), Some(check)) => {
                if crate::types::split_type(&check.typ).0 == "int" {
                    self.int_divide(*a, *b, *dl);
                    let who = check.who.clone().unwrap_or_else(|| format!("'{}'", check.name));
                    self.guard("beqz a2", line, &format!("{} should be int but got f64", who), "");
                    self.st("a0", d);
                } else {
                    self.int_divide(*a, *b, *dl);
                    self.int_quotient_f64(*a, *b);
                    self.st("fa0", d);
                }
            }
            _ => return Err(unsupported(format!("{}() (a value only known while running)", f.name))),
        }
        Ok(())
    }

    /// fa0 = a / b as decimals
    fn int_quotient_f64(&mut self, a: Reg, b: Reg) {
        let xa = self.opnd(a, "t0");
        self.emit(&format!("fcvt.d.l fa0, {}", xa));
        let xb = self.opnd(b, "t1");
        self.emit(&format!("fcvt.d.l fa1, {}", xb));
        self.emit("fdiv.d fa0, fa0, fa1");
    }

    fn print(&mut self, args: &[Reg], lazy: &HashMap<Reg, Origin>, f: &Func) -> Result<(), NunnError> {
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.call("gn_print_space");
            }
            match lazy.get(a).cloned() {
                Some(Origin::Text(s)) => {
                    self.lea_str(&s, "a0");
                    self.call("gn_print_text");
                }
                Some(Origin::None) => self.call("gn_print_none"),
                Some(Origin::Boxed(r, IrTy::I64)) => {
                    self.ld(r, "a0");
                    self.call("gn_print_i64");
                }
                Some(Origin::Boxed(r, IrTy::Bool)) => {
                    self.ld(r, "a0");
                    self.call("gn_print_bool");
                }
                Some(Origin::Boxed(r, IrTy::F64)) => {
                    self.ld(r, "fa0");
                    self.call("gn_print_f64");
                }
                Some(Origin::IntDiv(x, y, dl)) => {
                    let (exact, done) = (self.next_label(), self.next_label());
                    self.int_divide(x, y, dl);
                    self.emit(&format!("beqz a2, {}", exact));
                    self.int_quotient_f64(x, y);
                    self.call("gn_print_f64");
                    self.emit(&format!("j {}", done));
                    self.here(&exact);
                    self.call("gn_print_i64");
                    self.here(&done);
                }
                Some(_) => return Err(unsupported(format!("printing this value in {}()", f.name))),
                None => {
                    self.ld(*a, "a0");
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
            let x = self.opnd(src, "t0");
            self.emit(&format!("fcvt.d.l fa0, {}", x));
        } else {
            self.ld(src, "fa0");
        }
        match name {
            "sqrt" => {
                self.emit("fmv.d.x ft0, zero");
                self.emit("flt.d t0, fa0, ft0");
                self.guard("beqz t0", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("fsqrt.d fa0, fa0");
            }
            "log" => {
                self.emit("fmv.d.x ft0, zero");
                self.emit("fle.d t0, fa0, ft0");
                self.guard("beqz t0", line, "log() could not use those values (math domain error)", "");
                self.call("log");
            }
            "sin" | "cos" | "tan" | "exp" => self.call(name),
            "floor" | "ceil" => {
                if t == IrTy::I64 {
                    self.ld(src, "t0");
                } else {
                    self.li("a0", line as i64);
                    self.call(if name == "floor" { "gn_floor" } else { "gn_ceil" });
                    self.emit("mv t0, a0");
                }
                self.st("t0", d);
                return Ok(());
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        self.st("fa0", d);
        Ok(())
    }

    /// a0 = a / b, a2 = remainder (truncated); b = 0 is the interpreter's error.
    fn int_divide(&mut self, a: Reg, b: Reg, line: usize) {
        self.ld(b, "a1");
        self.guard("bnez a1", line, "division by zero", "check the divisor is not 0 before dividing");
        self.ld(a, "a0");
        let (general, done) = (self.next_label(), self.next_label());
        self.li("t0", -1);
        self.emit(&format!("bne a1, t0, {}", general));
        // dividing by -1: only the smallest whole number overflows
        let ok = self.next_label();
        self.emit("neg t1, a0");
        self.emit(&format!("bne t1, a0, {}", ok));
        self.emit(&format!("beqz a0, {}", ok));
        self.fail(line, BIG, BIG_HINT);
        self.here(&ok);
        self.emit("mv a0, t1");
        self.emit("li a2, 0");
        self.emit(&format!("j {}", done));
        self.here(&general);
        self.emit("div t1, a0, a1");
        self.emit("rem a2, a0, a1");
        self.emit("mv a0, t1");
        self.here(&done);
    }

    /// fa1 is the divisor: 0 stops the program (nan does not).
    fn zero_check(&mut self, line: usize) {
        self.emit("fmv.d.x ft0, zero");
        self.emit("feq.d t0, fa1, ft0");
        self.guard("beqz t0", line, "division by zero", "check the divisor is not 0 before dividing");
    }
}
