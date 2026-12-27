//! 32-bit ARM code generation (ARMv7-A, Linux "armhf": AAPCS with VFP arguments):
//! Raspberry Pi 2, older Android phones and ARM boards.
//!
//! The plan of i386.rs, made to fit 32-bit ARM:
//! - every IR register has an 8-byte stack slot below the frame pointer (fp = r11);
//!   whole numbers are 64-bit (low word first) as on every Nunn machine, so `+` and `-`
//!   use adds/adcs and subs/sbcs with the overflow flag, and `*`, `%` and whole-number
//!   `/` call the helpers in runtime/nunn_rt.c that give the same errors;
//! - decimals use VFP (vfpv3-d16, which every ARMv7 Linux phone and board has), so
//!   f64 maths rounds exactly as on the other machines;
//! - calls follow AAPCS-VFP: 4-byte values in r0-r3, 8-byte whole numbers in an even
//!   pair (r0:r1 or r2:r3), decimals in d0-d7, the rest on the stack (8-byte values
//!   8-byte aligned). Arguments are written into a fixed area at the bottom of the frame;
//! - r0-r3 and lr are scratch, ip (r12) forms frame addresses too far for one
//!   instruction; constants and addresses are built with movw/movt (no literal pools).
//!
//! Programs are ARM code (not Thumb); the linker joins them to a Thumb C library.

use crate::error::NunnError;
use crate::ir::*;
use crate::runtime::Value;
use crate::x86::{data_section_eabi, fusable, intern, lazy_regs, reachable, typed, unsupported, writes, Origin};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

const BIG: &str = "this whole number is too big for 64 bits";
const BIG_HINT: &str = "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values";

/// One argument of a call.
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
    /// an i64 or bool register
    W(Reg),
    /// an f64 register
    F(Reg),
    /// 4 bytes at a frame offset
    Fr32(i64),
    /// a whole number at a frame offset
    Fr64(i64),
    /// a decimal at a frame offset
    FrF(i64),
    /// the address of a frame offset
    Addr(i64),
    /// r0 (only as the first argument)
    R0,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Word,
    Int64,
    Float,
}

/// Where AAPCS-VFP puts an argument.
#[derive(Clone, Copy)]
enum Loc {
    Core(u8),
    Pair(u8),
    Vfp(u8),
    Stack(i64),
}

fn kind(a: &A) -> Kind {
    match a {
        A::Imm64(_) | A::W(_) | A::Fr64(_) => Kind::Int64,
        A::ImmF(_) | A::F(_) | A::FrF(_) => Kind::Float,
        _ => Kind::Word,
    }
}

/// The AAPCS-VFP places of a list of arguments (or parameters).
fn classify(kinds: &[Kind]) -> Vec<Loc> {
    let (mut ncrn, mut nvfp, mut nsaa) = (0u8, 0u8, 0i64);
    let mut out = vec![];
    for k in kinds {
        match k {
            Kind::Word => {
                if ncrn < 4 {
                    out.push(Loc::Core(ncrn));
                    ncrn += 1;
                } else {
                    out.push(Loc::Stack(nsaa));
                    nsaa += 4;
                }
            }
            Kind::Int64 => {
                if ncrn % 2 == 1 {
                    ncrn += 1;
                }
                if ncrn <= 2 {
                    out.push(Loc::Pair(ncrn));
                    ncrn += 2;
                } else {
                    ncrn = 4;
                    nsaa = (nsaa + 7) & !7;
                    out.push(Loc::Stack(nsaa));
                    nsaa += 8;
                }
            }
            Kind::Float => {
                if nvfp < 8 {
                    out.push(Loc::Vfp(nvfp));
                    nvfp += 1;
                } else {
                    nsaa = (nsaa + 7) & !7;
                    out.push(Loc::Stack(nsaa));
                    nsaa += 8;
                }
            }
        }
    }
    out
}

fn ty_kind(t: IrTy) -> Kind {
    match t {
        IrTy::Val => Kind::Word,
        IrTy::F64 => Kind::Float,
        _ => Kind::Int64,
    }
}

struct Gen<'a> {
    m: &'a Module,
    root: String,
    out: String,
    strings: Vec<String>,
    label: usize,
    fused: HashSet<Reg>,
}

/// Frame offsets (from fp, negative) of a function's fixed slots.
struct Ctx {
    saved_line: i64,
    retval: i64,
    saved_file: i64,
    tmp: i64,
    tmp2: i64,
    scratch: i64,
    dims: i64,
}

fn lo(r: Reg) -> i64 {
    -((r as i64 + 1) * 8)
}

/// the condition that holds when a whole-number comparison `op` does (after compare64)
fn swap_or(op: &str) -> &'static str {
    match op {
        "==" => "eq",
        "!=" => "ne",
        "<" | ">" => "lt",
        _ => "ge",
    }
}

pub fn generate(m: &Module, src: &str, root: &str) -> Result<String, NunnError> {
    let mut g = Gen { m, out: String::new(), strings: vec![], label: 0, root: root.to_string(), fused: HashSet::new() };
    g.out.push_str("    .syntax unified\n    .arch armv7-a\n    .fpu vfpv3-d16\n    .arm\n");
    // the same build attributes as gcc's armhf code, so the linker accepts the mix
    for (tag, v) in [(20, 1), (21, 1), (23, 3), (24, 1), (25, 1), (26, 2), (28, 1), (30, 2), (34, 1), (18, 4)] {
        let _ = writeln!(g.out, "    .eabi_attribute {}, {}", tag, v);
    }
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
    data_section_eabi(&mut g.out, &mut g.strings, m, &referenced, src);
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

    fn str_label(&mut self, s: &str) -> String {
        intern(&mut self.strings, s)
    }

    /// reg = a 32-bit constant
    fn imm(&mut self, reg: &str, v: u32) {
        self.emit(&format!("movw {}, #{}", reg, v & 0xffff));
        if v >> 16 != 0 {
            self.emit(&format!("movt {}, #{}", reg, v >> 16));
        }
    }

    /// reg = the address of a symbol
    fn lab(&mut self, reg: &str, label: &str) {
        self.emit(&format!("movw {}, #:lower16:{}", reg, label));
        self.emit(&format!("movt {}, #:upper16:{}", reg, label));
    }

    /// The memory operand for a frame offset (ldr/str reach 4095 bytes; past that,
    /// ip holds the address).
    fn addr(&mut self, off: i64) -> String {
        if (-4095..=4095).contains(&off) {
            format!("[fp, #{}]", off)
        } else {
            self.far(off)
        }
    }

    /// The memory operand for vldr/vstr (they reach 1020 bytes).
    fn vaddr(&mut self, off: i64) -> String {
        if (-1020..=1020).contains(&off) {
            format!("[fp, #{}]", off)
        } else {
            self.far(off)
        }
    }

    fn far(&mut self, off: i64) -> String {
        if off < 0 {
            self.imm("ip", (-off) as u32);
            self.emit("sub ip, fp, ip");
        } else {
            self.imm("ip", off as u32);
            self.emit("add ip, fp, ip");
        }
        "[ip]".to_string()
    }

    fn ld(&mut self, reg: &str, off: i64) {
        let a = self.addr(off);
        self.emit(&format!("ldr {}, {}", reg, a));
    }

    fn st(&mut self, reg: &str, off: i64) {
        debug_assert!(reg != "ip");
        let a = self.addr(off);
        self.emit(&format!("str {}, {}", reg, a));
    }

    fn vld(&mut self, d: &str, off: i64) {
        let a = self.vaddr(off);
        self.emit(&format!("vldr {}, {}", d, a));
    }

    fn vst(&mut self, d: &str, off: i64) {
        let a = self.vaddr(off);
        self.emit(&format!("vstr {}, {}", d, a));
    }

    fn copy64(&mut self, from: i64, to: i64) {
        for k in [0, 4] {
            self.ld("lr", from + k);
            self.st("lr", to + k);
        }
    }

    fn set64(&mut self, to: i64, v: i64) {
        self.imm("lr", v as u64 as u32);
        self.st("lr", to);
        self.imm("lr", ((v as u64) >> 32) as u32);
        self.st("lr", to + 4);
    }

    fn load64(&mut self, off: i64, a: &str, b: &str) {
        self.ld(a, off);
        self.ld(b, off + 4);
    }

    /// stores r0:r1 into an 8-byte slot
    fn store_r0_r1(&mut self, to: i64) {
        self.st("r0", to);
        self.st("r1", to + 4);
    }

    /// Loads word `part` (0 low, 1 high) of an argument into `reg`.
    fn word(&mut self, a: &A, part: i64, reg: &str) {
        let split = |v: u64| if part == 0 { v as u32 } else { (v >> 32) as u32 };
        match a {
            A::Imm(v) => self.imm(reg, *v as u32),
            A::Imm64(v) => self.imm(reg, split(*v as u64)),
            A::ImmF(x) => self.imm(reg, split(x.to_bits())),
            A::Str(s) => {
                let l = self.str_label(s);
                self.lab(reg, &l);
            }
            A::Lab(l) => self.lab(reg, l),
            A::P(r) => self.ld(reg, lo(*r)),
            A::W(r) | A::F(r) => self.ld(reg, lo(*r) + 4 * part),
            A::Fr32(off) => self.ld(reg, *off),
            A::Fr64(off) | A::FrF(off) => self.ld(reg, off + 4 * part),
            A::Addr(off) => {
                self.imm(reg, (-off) as u32);
                self.emit(&format!("sub {}, fp, {}", reg, reg));
            }
            A::R0 => {
                if reg != "r0" {
                    self.emit(&format!("mov {}, r0", reg));
                }
            }
        }
    }

    /// Puts the arguments where AAPCS-VFP wants them and calls `func`.
    fn call(&mut self, func: &str, args: &[A]) {
        let locs = classify(&args.iter().map(kind).collect::<Vec<_>>());
        for (i, a) in args.iter().enumerate() {
            assert!(!matches!(a, A::R0) || i == 0, "r0 is only passed first");
        }
        // the stack first, then VFP registers (through lr and ip), then r0-r3
        for (a, l) in args.iter().zip(&locs) {
            if let Loc::Stack(k) = l {
                let parts = if kind(a) == Kind::Word { 1 } else { 2 };
                for p in 0..parts {
                    self.word(a, p, "lr");
                    self.emit(&format!("str lr, [sp, #{}]", k + 4 * p));
                }
            }
        }
        for (a, l) in args.iter().zip(&locs) {
            if let Loc::Vfp(n) = l {
                match a {
                    A::F(r) => self.vld(&format!("d{}", n), lo(*r)),
                    A::FrF(off) => self.vld(&format!("d{}", n), *off),
                    _ => {
                        self.word(a, 0, "lr");
                        self.word(a, 1, "ip");
                        self.emit(&format!("vmov d{}, lr, ip", n));
                    }
                }
            }
        }
        for (a, l) in args.iter().zip(&locs) {
            match l {
                Loc::Core(n) => self.word(a, 0, &format!("r{}", n)),
                Loc::Pair(n) => {
                    self.word(a, 0, &format!("r{}", n));
                    self.word(a, 1, &format!("r{}", n + 1));
                }
                _ => {}
            }
        }
        self.emit(&format!("bl {}", func));
    }

    fn fail(&mut self, line: usize, msg: &str, hint: &str) {
        self.call("gn_fail", &[A::Imm64(line as i64), A::Str(msg.into()), A::Str(hint.into())]);
    }

    /// Branches over a failure when condition `ok` holds.
    fn guard(&mut self, ok_cc: &str, line: usize, msg: &str, hint: &str) {
        let ok = self.next_label();
        self.emit(&format!("b{} {}", ok_cc, ok));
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
            scratch: -(n + 5) * 8 - s * 8,
            dims: -(n + 5) * 8 - s * 8 - 64,
        };
        let locals = -ctx.dims;
        let outgoing = 32.max(8 * s + 16);
        let frame = (locals + outgoing + 7) / 8 * 8;
        self.fused = fusable(f, &live);
        let name = format!("gn_f{}", id);
        let _ = writeln!(self.out, "\n    .globl {n}\n    .type {n}, %function\n    .p2align 2\n{n}:  @ {}", f.name, n = name);
        self.emit("push {fp, lr}");
        self.emit("mov fp, sp");
        self.imm("ip", frame as u32);
        self.emit("sub sp, sp, ip");
        // val slots start empty (lr and ip only: r0-r3 and d0-d7 still hold arguments)
        self.emit("mov lr, #0");
        for r in 0..f.regs.len() {
            if f.regs[r] == IrTy::Val {
                self.st("lr", lo(r));
            }
        }
        // parameters, from registers and the caller's stack (which starts at fp + 8)
        let locs = classify(&f.params.iter().map(|p| ty_kind(f.regs[*p])).collect::<Vec<_>>());
        for (p, l) in f.params.iter().zip(&locs) {
            let to = lo(*p);
            match l {
                Loc::Core(k) => self.st(&format!("r{}", k), to),
                Loc::Pair(k) => {
                    self.st(&format!("r{}", k), to);
                    self.st(&format!("r{}", k + 1), to + 4);
                }
                Loc::Vfp(k) => self.vst(&format!("d{}", k), to),
                Loc::Stack(k) => {
                    let parts = if f.regs[*p] == IrTy::Val { 1 } else { 2 };
                    for j in 0..parts {
                        self.ld("lr", 8 + k + 4 * j);
                        self.st("lr", to + 4 * j);
                    }
                }
            }
        }
        self.lab("ip", "gn_call_line");
        self.emit("ldr r0, [ip]");
        self.emit("ldr r1, [ip, #4]");
        self.st("r0", ctx.saved_line);
        self.st("r1", ctx.saved_line + 4);
        self.lab("ip", "gn_depth");
        self.emit("ldr r0, [ip]");
        self.emit("ldr r1, [ip, #4]");
        self.emit("adds r0, r0, #1");
        self.emit("adc r1, r1, #0");
        self.emit("str r0, [ip]");
        self.emit("str r1, [ip, #4]");
        self.emit("cmp r0, #900");
        self.guard("le", 0, "a function called itself too many times", "check that the recursion has a stopping case");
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
                Term::Jmp(t) => self.emit(&format!("b .L{}_{}", id, t)),
                Term::Br(c, t, e) => {
                    match fused_cc.get(c) {
                        Some(cc) if matches!(block.insts.last(), Some(Inst::CmpI(d, ..)) if d == c) => {
                            self.emit(&format!("b{} .L{}_{}", cc, id, t));
                        }
                        _ => {
                            self.ld("lr", lo(*c));
                            self.emit("cmp lr, #0");
                            self.emit(&format!("bne .L{}_{}", id, t));
                        }
                    }
                    self.emit(&format!("b .L{}_{}", id, e));
                }
                Term::Ret(r) => {
                    match r {
                        Some(r) if id != 0 => {
                            self.copy64(lo(*r), ctx.retval);
                            if f.regs[*r] == IrTy::Val {
                                self.emit("mov lr, #0");
                                self.st("lr", lo(*r));
                            }
                        }
                        _ if f.ret == IrTy::Val && id != 0 => {
                            self.call("gn_v_none", &[]);
                            self.st("r0", ctx.retval);
                        }
                        _ => self.set64(ctx.retval, 0),
                    }
                    self.emit(&format!("b .Lret{}", id));
                }
            }
        }
        self.here(&format!(".Lret{}", id));
        for r in 0..f.regs.len() {
            if f.regs[r] == IrTy::Val && !lazy.contains_key(&r) {
                self.call("gn_v_drop", &[A::P(r)]);
            }
        }
        self.lab("ip", "gn_depth");
        self.emit("ldr r0, [ip]");
        self.emit("ldr r1, [ip, #4]");
        self.emit("subs r0, r0, #1");
        self.emit("sbc r1, r1, #0");
        self.emit("str r0, [ip]");
        self.emit("str r1, [ip, #4]");
        if f.ret == IrTy::F64 && id != 0 {
            self.vld("d0", ctx.retval);
        } else {
            self.load64(ctx.retval, "r0", "r1");
        }
        self.fused.clear();
        self.emit("mov sp, fp");
        self.emit("pop {fp, pc}");
        Ok(())
    }

    /// Stores a new value (in r0) into a val register, dropping the old one.
    fn set_val(&mut self, d: Reg) {
        self.ld("r1", lo(d));
        self.st("r0", lo(d));
        self.emit("mov r0, r1");
        self.emit("bl gn_v_drop");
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
            self.ld("lr", lo(*r));
            self.st("lr", ctx.scratch + 4 * i as i64);
        }
        Ok(())
    }

    /// A container's declared type as an argument (calls first if it needs the runtime).
    fn container_type(&mut self, c: &Option<Container>, ctx: &Ctx) -> A {
        match c {
            Some(Container { typ: Some(t), .. }) => A::Str(t.clone()),
            Some(Container { field_of: Some((o, name)), .. }) => {
                self.call("gn_v_field_type", &[A::P(*o), A::Str(name.clone())]);
                self.st("r0", ctx.tmp);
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

    /// Compares two 8-byte whole numbers; gives the condition that holds when `op` does.
    fn compare64(&mut self, op: &str, a: Reg, b: Reg) -> &'static str {
        match op {
            "==" | "!=" => {
                self.load64(lo(a), "r0", "r1");
                self.load64(lo(b), "r2", "r3");
                self.emit("cmp r1, r3");
                self.emit("cmpeq r0, r2");
            }
            _ => {
                // x - y sets N and V for the whole 64-bit subtraction (lt / ge)
                let (x, y) = if op == "<" || op == ">=" { (a, b) } else { (b, a) };
                self.load64(lo(x), "r0", "r1");
                self.load64(lo(y), "r2", "r3");
                self.emit("subs r0, r0, r2");
                self.emit("sbcs r1, r1, r3");
            }
        }
        swap_or(op)
    }

    /// stores condition `cc` as 0 or 1 into an 8-byte slot
    fn set_flag(&mut self, cc: &str, d: Reg) {
        self.emit("mov r0, #0");
        self.emit(&format!("mov{} r0, #1", cc));
        self.emit("mov r1, #0");
        self.store_r0_r1(lo(d));
    }

    /// Returns the condition of a comparison whose flags the next branch uses.
    fn inst(&mut self, inst: &Inst, f: &Func, lazy: &HashMap<Reg, Origin>, ctx: &Ctx)
            -> Result<Option<&'static str>, NunnError> {
        use Inst::*;
        let ty = |r: Reg| f.regs[r];
        let w = |r: Reg| if f.regs[r] == IrTy::F64 { A::F(r) } else { A::W(r) };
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
                IrTy::F64 => self.call_set(*d, "gn_v_float", &[A::F(*s)]),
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
                    self.vst("d0", lo(*d));
                } else {
                    self.call("gn_v_to_i64", &[A::P(*s)]);
                    self.store_r0_r1(lo(*d));
                }
            }
            IntToF64(d, s) => {
                self.call("gn_i64_to_f64", &[A::W(*s)]);
                self.vst("d0", lo(*d));
            }
            BinI(d, op, a, b, line) => match *op {
                "+" | "-" => {
                    let (x, y) = if *op == "+" { ("adds", "adcs") } else { ("subs", "sbcs") };
                    self.load64(lo(*a), "r0", "r1");
                    self.load64(lo(*b), "r2", "r3");
                    self.emit(&format!("{} r0, r0, r2", x));
                    self.emit(&format!("{} r1, r1, r3", y));
                    self.guard("vc", *line, BIG, BIG_HINT);
                    self.store_r0_r1(lo(*d));
                }
                "*" | "%" => {
                    let func = if *op == "*" { "gn_mul64" } else { "gn_mod64" };
                    self.call(func, &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
                    self.store_r0_r1(lo(*d));
                }
                func => {
                    self.call(&format!("gn_{}", func), &[A::W(*a), A::W(*b), A::Imm64(*line as i64)]);
                    self.store_r0_r1(lo(*d));
                }
            },
            BinF(d, op, a, b, line) => match *op {
                "+" | "-" | "*" | "/" => {
                    if *op == "/" {
                        self.zero_check(lo(*b), *line);
                    }
                    let ins = match *op { "+" => "vadd.f64", "-" => "vsub.f64", "*" => "vmul.f64", _ => "vdiv.f64" };
                    self.vld("d0", lo(*a));
                    self.vld("d1", lo(*b));
                    self.emit(&format!("{} d0, d0, d1", ins));
                    self.vst("d0", lo(*d));
                }
                "%" | "^" => {
                    if *op == "%" {
                        self.zero_check(lo(*b), *line);
                        self.call("gn_fmod", &[A::F(*a), A::F(*b)]);
                    } else {
                        self.call("gn_pow", &[A::F(*a), A::F(*b), A::Imm64(*line as i64)]);
                    }
                    self.vst("d0", lo(*d));
                }
                other => return Err(unsupported(format!("the decimal operator {}", other))),
            },
            CmpI(d, op, a, b) | CmpB(d, op, a, b) => {
                let cc = self.compare64(op, *a, *b);
                if self.fused.contains(d) {
                    return Ok(Some(cc)); // the branch after it uses the flags
                }
                self.set_flag(cc, *d);
            }
            CmpF(d, op, a, b) => {
                self.vld("d0", lo(*a));
                self.vld("d1", lo(*b));
                self.emit("vcmp.f64 d0, d1");
                self.emit("vmrs APSR_nzcv, fpscr");
                // each is false when either side is nan, except !=
                let cc = match *op { "<" => "mi", "<=" => "ls", ">" => "gt", ">=" => "ge", "==" => "eq", _ => "ne" };
                self.set_flag(cc, *d);
            }
            Not(d, s) => {
                self.ld("r0", lo(*s));
                self.emit("eor r0, r0, #1");
                self.emit("mov r1, #0");
                self.store_r0_r1(lo(*d));
            }
            NegI(d, s, line) => {
                self.load64(lo(*s), "r2", "r3");
                self.emit("mov r0, #0");
                self.emit("mov r1, #0");
                self.emit("subs r0, r0, r2");
                self.emit("sbcs r1, r1, r3");
                self.guard("vc", *line, BIG, BIG_HINT);
                self.store_r0_r1(lo(*d));
            }
            NegF(d, s) => {
                self.load64(lo(*s), "r0", "r1");
                self.emit("eor r1, r1, #0x80000000");
                self.store_r0_r1(lo(*d));
            }
            BinV(d, op, a, b, line) => {
                self.call_set(*d, "gn_v_binop", &[A::Str(op.to_string()), A::P(*a), A::P(*b), A::Imm64(*line as i64)])
            }
            NegV(d, s, line) => self.call_set(*d, "gn_v_neg", &[A::P(*s), A::Imm64(*line as i64)]),
            Truthy(d, s, line) => {
                self.call("gn_v_truthy", &[A::P(*s), A::Imm64(*line as i64)]);
                self.store_r0_r1(lo(*d));
            }
            MakeList(d, xs) => {
                self.scratch_array(xs, ctx, f, lazy)?;
                self.call_set(*d, "gn_v_list", &[A::Imm64(xs.len() as i64), A::Addr(ctx.scratch)]);
            }
            Range(d, a, b, line) => self.call_set(*d, "gn_v_range", &[A::P(*a), A::P(*b), A::Imm64(*line as i64)]),
            Items(d, s, line) => self.call_set(*d, "gn_v_items", &[A::P(*s), A::Imm64(*line as i64)]),
            Len(d, s) => {
                self.call("gn_v_len", &[A::P(*s)]);
                self.store_r0_r1(lo(*d));
            }
            Index(d, a, i, line) if ty(*i) == IrTy::I64 => {
                let args = [A::P(*a), A::W(*i), A::Imm64(*line as i64)];
                let func = typed("gn_v_at", ty(*d));
                if ty(*d) == IrTy::Val {
                    self.call_set(*d, &func, &args);
                } else {
                    self.call(&func, &args);
                    self.store_r0_r1(lo(*d));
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
                        self.st("r0", ctx.scratch + 4 * i as i64);
                    }
                }
                self.lab("ip", "gn_call_line");
                self.imm("lr", *line as u32);
                self.emit("str lr, [ip]");
                self.emit("mov lr, #0");
                self.emit("str lr, [ip, #4]");
                let list: Vec<A> = args.iter().enumerate().map(|(i, a)| {
                    if ty(*a) == IrTy::Val { A::Fr32(ctx.scratch + 4 * i as i64) } else { w(*a) }
                }).collect();
                self.call(&format!("gn_f{}", fi), &list);
                match self.m.funcs[*fi].ret {
                    IrTy::F64 => self.vst("d0", lo(*d)),
                    IrTy::Val => self.set_val(*d),
                    _ => self.store_r0_r1(lo(*d)),
                }
            }
            GlobalGet(d, g, line) => {
                let gl = &self.m.globals[*g];
                let (msg, hint) = (format!("'{}' has not been declared", gl.name),
                                   format!("declare it first: let {} = ...", gl.name));
                let val = gl.ty == IrTy::Val;
                self.lab("ip", &format!("gn_ginit{}", g));
                self.emit("ldr lr, [ip]");
                self.emit("cmp lr, #0");
                self.guard("ne", *line, &msg, &hint);
                self.lab("ip", &format!("gn_g{}", g));
                if val {
                    self.emit("ldr r0, [ip]");
                    self.call_set(*d, "gn_v_clone", &[A::R0]);
                } else {
                    self.emit("ldr r0, [ip]");
                    self.emit("ldr r1, [ip, #4]");
                    self.store_r0_r1(lo(*d));
                }
            }
            GlobalSet(g, s) => {
                if self.m.globals[*g].ty == IrTy::Val {
                    self.call("gn_v_clone", &[A::P(*s)]);
                    self.lab("ip", &format!("gn_g{}", g));
                    self.emit("ldr r1, [ip]");
                    self.emit("str r0, [ip]");
                    self.emit("mov r0, r1");
                    self.emit("bl gn_v_drop");
                } else {
                    self.load64(lo(*s), "r0", "r1");
                    self.lab("ip", &format!("gn_g{}", g));
                    self.emit("str r0, [ip]");
                    self.emit("str r1, [ip, #4]");
                }
                self.lab("ip", &format!("gn_ginit{}", g));
                self.emit("mov lr, #1");
                self.emit("str lr, [ip]");
            }
            Import(init) => {
                let done = self.next_label();
                self.lab("ip", &format!("gn_imported{}", init));
                self.emit("ldr lr, [ip]");
                self.emit("cmp lr, #0");
                self.emit(&format!("bne {}", done));
                self.emit("mov lr, #1");
                self.emit("str lr, [ip]");
                self.lab("r2", "gn_cur_file");
                self.emit("ldr r0, [r2]");
                self.st("r0", ctx.saved_file);
                self.lab("r0", &format!("gn_file{}", init));
                self.emit("str r0, [r2]");
                self.emit(&format!("bl gn_f{}", init));
                self.ld("r0", ctx.saved_file);
                self.lab("r2", "gn_cur_file");
                self.emit("str r0, [r2]");
                self.here(&done);
            }
            LoopGuard(g, line) => {
                self.load64(lo(*g), "r0", "r1");
                self.emit("adds r0, r0, #1");
                self.emit("adc r1, r1, #0");
                self.store_r0_r1(lo(*g));
                let (stop, ok) = (self.next_label(), self.next_label());
                self.emit("cmp r1, #0");
                self.emit(&format!("bne {}", stop));
                self.imm("lr", 10_000_000);
                self.emit("cmp r0, lr");
                self.emit(&format!("bls {}", ok));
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
                    self.ld("lr", lo(*c));
                    self.emit("cmp lr, #0");
                    self.emit(&format!("beq {}", skip));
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
                self.store_r0_r1(lo(*d));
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
    /// boxed result (see x86.rs). r4 keeps the argument array.
    fn boxed_entry(&mut self, id: usize, f: &Func) {
        let n = f.params.len() as i64;
        let local = |i: i64| -(16 + 8 * i);
        let locals = 16 + 8 * n;
        let outgoing = 32.max(8 * n + 16);
        let frame = (locals + outgoing + 7) / 8 * 8;
        let _ = writeln!(self.out, "\n    .type gn_b{id}, %function\n    .p2align 2\ngn_b{id}:  @ {} as a value", f.name, id = id);
        self.emit("push {r4, r5, fp, lr}");
        self.emit("mov fp, sp");
        self.imm("ip", frame as u32);
        self.emit("sub sp, sp, ip");
        self.emit("mov r4, r0");
        self.st("r2", -8);
        self.st("r3", -4);
        for (i, p) in f.params.iter().enumerate() {
            let i = i as i64;
            self.emit(&format!("ldr r0, [r4, #{}]", i * 4));
            match f.regs[*p] {
                IrTy::Val => {
                    self.emit("bl gn_v_clone");
                    self.st("r0", local(i));
                }
                IrTy::F64 => {
                    self.emit("bl gn_v_to_f64");
                    self.vst("d0", local(i));
                }
                _ => {
                    self.emit("bl gn_v_to_i64");
                    self.store_r0_r1(local(i));
                }
            }
        }
        self.ld("r0", -8);
        self.ld("r1", -4);
        self.lab("ip", "gn_call_line");
        self.emit("str r0, [ip]");
        self.emit("str r1, [ip, #4]");
        let list: Vec<A> = f.params.iter().enumerate().map(|(i, p)| match f.regs[*p] {
            IrTy::Val => A::Fr32(local(i as i64)),
            IrTy::F64 => A::FrF(local(i as i64)),
            _ => A::Fr64(local(i as i64)),
        }).collect();
        self.call(&format!("gn_f{}", id), &list);
        match f.ret {
            IrTy::Val => {}
            IrTy::I64 => self.emit("bl gn_v_int"),
            IrTy::Bool => self.emit("bl gn_v_bool"),
            IrTy::F64 => self.emit("bl gn_v_float"),
        }
        self.emit("mov sp, fp");
        self.emit("pop {r4, r5, fp, pc}");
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
                    self.remainder_flags(ctx);
                    self.guard("eq", line, &format!("{} should be int but got f64", who), "");
                    self.store_r0_r1(lo(d));
                } else {
                    self.quotient_f64(*a, *b, ctx);
                    self.vst("d0", lo(d));
                }
            }
            _ => return Err(unsupported(format!("{}() (a value only known while running)", f.name))),
        }
        Ok(())
    }

    /// Z set when the remainder of the last int_divide is 0 (keeps r0:r1)
    fn remainder_flags(&mut self, ctx: &Ctx) {
        self.load64(ctx.tmp, "r2", "r3");
        self.emit("orrs r2, r2, r3");
    }

    /// d0 = a / b, each whole number first rounded to a decimal
    fn quotient_f64(&mut self, a: Reg, b: Reg, ctx: &Ctx) {
        self.call("gn_i64_to_f64", &[A::W(a)]);
        self.vst("d0", ctx.tmp2);
        self.call("gn_i64_to_f64", &[A::W(b)]);
        self.emit("vmov.f64 d1, d0");
        self.vld("d0", ctx.tmp2);
        self.emit("vdiv.f64 d0, d0, d1");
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
                Some(Origin::Boxed(r, IrTy::F64)) => self.call("gn_print_f64", &[A::F(r)]),
                Some(Origin::IntDiv(x, y, dl)) => {
                    let (exact, done) = (self.next_label(), self.next_label());
                    self.int_divide(x, y, dl, ctx);
                    self.remainder_flags(ctx);
                    self.emit(&format!("beq {}", exact));
                    self.quotient_f64(x, y, ctx);
                    self.emit("bl gn_print_f64");
                    self.emit(&format!("b {}", done));
                    self.here(&exact);
                    self.emit("bl gn_print_i64");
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
    fn math(&mut self, d: Reg, name: &str, args: &[Reg], line: usize, lazy: &HashMap<Reg, Origin>, _ctx: &Ctx)
            -> Result<(), NunnError> {
        let Some(Origin::Boxed(src, t)) = lazy.get(&args[0]).cloned() else {
            return Err(unsupported(format!("{}() with this value", name)));
        };
        if name == "floor" || name == "ceil" {
            if t == IrTy::I64 {
                self.copy64(lo(src), lo(d));
            } else {
                self.call(if name == "floor" { "gn_floor" } else { "gn_ceil" }, &[A::F(src), A::Imm64(line as i64)]);
                self.store_r0_r1(lo(d));
            }
            return Ok(());
        }
        if t == IrTy::I64 {
            self.call("gn_i64_to_f64", &[A::W(src)]);
        } else {
            self.vld("d0", lo(src));
        }
        match name {
            "sqrt" => {
                self.emit("vcmp.f64 d0, #0");
                self.emit("vmrs APSR_nzcv, fpscr");
                self.guard("pl", line, "sqrt() could not use those values (math domain error)", "");
                self.emit("vsqrt.f64 d0, d0");
                self.vst("d0", lo(d));
            }
            "log" | "sin" | "cos" | "tan" | "exp" => {
                if name == "log" {
                    self.emit("vcmp.f64 d0, #0");
                    self.emit("vmrs APSR_nzcv, fpscr");
                    self.guard("hi", line, "log() could not use those values (math domain error)", "");
                }
                self.emit(&format!("bl {}", name));
                self.vst("d0", lo(d));
            }
            _ => return Err(unsupported(format!("the built-in {}()", name))),
        }
        Ok(())
    }

    /// r0:r1 = a / b, the remainder in ctx.tmp (gn_div64 in nunn_rt.c).
    fn int_divide(&mut self, a: Reg, b: Reg, line: usize, ctx: &Ctx) {
        self.call("gn_div64", &[A::W(a), A::W(b), A::Imm64(line as i64), A::Addr(ctx.tmp)]);
    }

    fn zero_check(&mut self, divisor: i64, line: usize) {
        self.vld("d1", divisor);
        self.emit("vcmp.f64 d1, #0");
        self.emit("vmrs APSR_nzcv, fpscr");
        self.guard("ne", line, "division by zero", "check the divisor is not 0 before dividing");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aapcs_vfp_places() {
        use Kind::*;
        // gn_task_enter(name, budget, bline, latency, lline, power)
        let l = classify(&[Word, Word, Int64, Word, Int64, Word]);
        assert!(matches!(l[..], [Loc::Core(0), Loc::Core(1), Loc::Pair(2), Loc::Stack(0), Loc::Stack(8), Loc::Stack(16)]));
        // gn_v_convert(v, dims, label, scale, line)
        let l = classify(&[Word, Word, Word, Float, Int64]);
        assert!(matches!(l[..], [Loc::Core(0), Loc::Core(1), Loc::Core(2), Loc::Vfp(0), Loc::Stack(0)]));
        // gn_v_record_type(name, n, names, types)
        let l = classify(&[Word, Int64, Word, Word]);
        assert!(matches!(l[..], [Loc::Core(0), Loc::Pair(2), Loc::Stack(0), Loc::Stack(4)]));
    }
}
