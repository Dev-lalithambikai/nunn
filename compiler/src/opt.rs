//! The Nunn IR optimiser: small, safe rewrites that never change what a program
//! prints or which mistake it reports.
//!
//! 1. Copy coalescing: `%t = op ...; %v = %t` with %t used nowhere else becomes
//!    `%v = op ...` (lowering writes every expression to a temporary first).
//! 2. Constant folding inside each block: operations on known constants are worked
//!    out now, unless they could fail (a whole-number overflow, a division by 0),
//!    and a branch on a known true/false becomes a jump.
//! 3. Global constant propagation through SSA form (ssa.rs): constants and branches
//!    that are decided on every path, across blocks and loops.
//! 4. Dead code: instructions without effects whose result is never used go, and
//!    blocks no path reaches are emptied.
//!
//! The IR itself is not in SSA form (a variable is one register written many times);
//! steps 1, 2 and 4 use facts that hold anyway (use counts over the whole function,
//! constants known since the start of the current block), and step 3 builds SSA form
//! for its analysis and writes the result back into ordinary registers.

use crate::ir::*;
use std::collections::HashMap;

pub fn optimise(m: &mut Module) {
    for f in &mut m.funcs {
        optimise_func(f);
    }
}

pub fn optimise_func(f: &mut Func) {
    // NUNN_NO_SSA=1 leaves out step 3, to compare
    let ssa = std::env::var("NUNN_NO_SSA").is_err();
    for _ in 0..4 {
        let mut changed = coalesce(f);
        changed |= fold(f);
        if ssa {
            changed |= crate::ssa::propagate(f);
        }
        changed |= dead_code(f);
        if !changed {
            break;
        }
    }
    unreachable_blocks(f);
    // a `val` register nothing uses any more need not be cleared and dropped by each call
    let (uses, defs) = counts(f);
    for (r, t) in f.regs.iter_mut().enumerate() {
        if *t == IrTy::Val && !uses.contains_key(&r) && !defs.contains_key(&r) {
            *t = IrTy::I64;
        }
    }
}

/// Registers an instruction reads.
pub fn reads(i: &Inst) -> Vec<Reg> {
    use Inst::*;
    let field = |k: &Option<Container>| match k {
        Some(Container { field_of: Some((o, _)), .. }) => vec![*o],
        _ => vec![],
    };
    match i {
        Copy(_, s) | Own(_, s) | Box(_, s) | Unbox(_, s, _, _) | IntToF64(_, s) | Not(_, s) | NegI(_, s, _)
        | NegF(_, s) | NegV(_, s, _) | Truthy(_, s, _) | Items(_, s, _) | Len(_, s) | CheckType(s, _, _)
        | GlobalSet(_, s) | CheckKey(s, _) | Convert(_, s, _, _, _, _) | GetField(_, s, _, _) | CheckConv(_, s, _, _)
        | NewCell(_, s) | CellGet(_, s) => vec![*s],
        BinI(_, _, a, b, _) | BinF(_, _, a, b, _) | CmpI(_, _, a, b) | CmpF(_, _, a, b) | CmpB(_, _, a, b)
        | BinV(_, _, a, b, _) | Range(_, a, b, _) | Index(_, a, b, _) | Remove(a, b, _) | SetField(a, _, b, _)
        | NewKey(_, a, b) | CellSet(a, b) => vec![*a, *b],
        SetIndex(a, b, c, k, _) => [vec![*a, *b, *c], field(k)].concat(),
        Push(a, b, k, _) => [vec![*a, *b], field(k)].concat(),
        MakeList(_, xs) | MakeRec(_, _, xs) | Call(_, _, xs, _) | CallBuiltin(_, _, xs, _) | Closure(_, _, xs) => {
            xs.clone()
        }
        CallVal(_, f, xs, _) => [xs.clone(), vec![*f]].concat(),
        LoopGuard(g, _) => vec![*g],
        Charge(k, c, _) => {
            let mut v: Vec<Reg> = k.reg().into_iter().chain(*c).collect();
            if let ChargeKind::Span(a, b) = k {
                v.extend([*a, *b]);
            }
            v
        }
        TaskEnter(_, b, l, _) => b.iter().chain(l.iter()).map(|(r, _)| *r).collect(),
        _ => vec![],
    }
}

/// The register an instruction writes, if any.
pub fn writes(i: &Inst) -> Option<Reg> {
    use Inst::*;
    match i {
        ConstI(d, _) | ConstF(d, _) | ConstB(d, _) | ConstV(d, _) | Copy(d, _) | Own(d, _) | Box(d, _)
        | Unbox(d, _, _, _) | IntToF64(d, _) | BinI(d, ..) | BinF(d, ..) | CmpI(d, ..) | CmpF(d, ..) | CmpB(d, ..)
        | Not(d, _) | NegI(d, ..) | NegF(d, _) | BinV(d, ..) | NegV(d, ..) | Truthy(d, ..) | MakeList(d, _)
        | Range(d, ..) | Items(d, ..) | Len(d, _) | Index(d, ..) | GlobalGet(d, ..) | Call(d, ..)
        | CallBuiltin(d, ..) | CallVal(d, ..) | FnRef(d, _) | NewMap(d) | MakeRec(d, ..) | GetField(d, ..)
        | Convert(d, ..) | NewKey(d, ..) | CheckConv(d, ..) | NewCell(d, _) | CellGet(d, _) | Closure(d, ..) => Some(*d),
        LoopGuard(g, _) => Some(*g),
        _ => None,
    }
}

fn set_dest(i: &mut Inst, to: Reg) {
    use Inst::*;
    match i {
        ConstI(d, _) | ConstF(d, _) | ConstB(d, _) | ConstV(d, _) | Copy(d, _) | Own(d, _) | Box(d, _)
        | Unbox(d, _, _, _) | IntToF64(d, _) | BinI(d, ..) | BinF(d, ..) | CmpI(d, ..) | CmpF(d, ..) | CmpB(d, ..)
        | Not(d, _) | NegI(d, ..) | NegF(d, _) | BinV(d, ..) | NegV(d, ..) | Truthy(d, ..) | MakeList(d, _)
        | Range(d, ..) | Items(d, ..) | Len(d, _) | Index(d, ..) | GlobalGet(d, ..) | Call(d, ..)
        | CallBuiltin(d, ..) | CallVal(d, ..) | FnRef(d, _) | NewMap(d) | MakeRec(d, ..) | GetField(d, ..)
        | Convert(d, ..) | NewKey(d, ..) | CheckConv(d, ..) | NewCell(d, _) | CellGet(d, _) | Closure(d, ..) => *d = to,
        _ => {}
    }
}

/// How often each register is read or written, terminators and parameters included.
fn counts(f: &Func) -> (HashMap<Reg, usize>, HashMap<Reg, usize>) {
    let (mut uses, mut defs) = (HashMap::new(), HashMap::new());
    for p in &f.params {
        *defs.entry(*p).or_insert(0) += 1;
    }
    for b in &f.blocks {
        for i in &b.insts {
            for r in reads(i) {
                *uses.entry(r).or_insert(0) += 1;
            }
            if let Some(d) = writes(i) {
                *defs.entry(d).or_insert(0) += 1;
            }
        }
        match &b.term {
            Term::Br(c, _, _) => *uses.entry(*c).or_insert(0) += 1,
            Term::Ret(Some(r)) => *uses.entry(*r).or_insert(0) += 1,
            _ => {}
        }
    }
    (uses, defs)
}

/// `%t = op ...; %v = %t` -> `%v = op ...` when %t is read only by that copy.
fn coalesce(f: &mut Func) -> bool {
    let (uses, defs) = counts(f);
    let mut changed = false;
    for b in &mut f.blocks {
        let mut k = 1;
        while k < b.insts.len() {
            if let Inst::Copy(v, t) = b.insts[k] {
                let prev = &b.insts[k - 1];
                let fits = writes(prev) == Some(t)
                    && uses.get(&t) == Some(&1)
                    && defs.get(&t) == Some(&1)
                    && f.regs[t] == f.regs[v]
                    && !f.params.contains(&t)
                    // the old value of %v may still be needed by the operation itself
                    && !reads(prev).contains(&v)
                    && !matches!(prev, Inst::LoopGuard(..));
                if fits {
                    let mut new = b.insts[k - 1].clone();
                    set_dest(&mut new, v);
                    b.insts[k - 1] = new;
                    b.insts.remove(k);
                    changed = true;
                    continue;
                }
            }
            k += 1;
        }
    }
    changed
}

#[derive(Clone, Copy)]
enum K {
    I(i64),
    F(f64),
    B(bool),
}

/// Constants known since the start of each block, folded into the operations on them.
fn fold(f: &mut Func) -> bool {
    let mut changed = false;
    for b in &mut f.blocks {
        let mut known: HashMap<Reg, K> = HashMap::new();
        for inst in &mut b.insts {
            use Inst::*;
            let ki = |r: &Reg, known: &HashMap<Reg, K>| match known.get(r) {
                Some(K::I(v)) => Some(*v),
                _ => None,
            };
            let kf = |r: &Reg, known: &HashMap<Reg, K>| match known.get(r) {
                Some(K::F(v)) => Some(*v),
                _ => None,
            };
            let kb = |r: &Reg, known: &HashMap<Reg, K>| match known.get(r) {
                Some(K::B(v)) => Some(*v),
                _ => None,
            };
            let new = match &*inst {
                BinI(d, op, a, c, _) => match (ki(a, &known), ki(c, &known)) {
                    (Some(x), Some(y)) => {
                        let r = match *op {
                            "+" => x.checked_add(y),
                            "-" => x.checked_sub(y),
                            "*" => x.checked_mul(y),
                            _ => None, // % can fail on 0; leave it to run time
                        };
                        r.map(|v| ConstI(*d, v))
                    }
                    _ => None,
                },
                BinF(d, op, a, c, _) if ["+", "-", "*"].contains(op) => match (kf(a, &known), kf(c, &known)) {
                    (Some(x), Some(y)) => Some(ConstF(*d, match *op {
                        "+" => x + y,
                        "-" => x - y,
                        _ => x * y,
                    })),
                    _ => None,
                },
                CmpI(d, op, a, c) => match (ki(a, &known), ki(c, &known)) {
                    (Some(x), Some(y)) => Some(ConstB(*d, cmp(op, x.partial_cmp(&y)))),
                    _ => None,
                },
                CmpF(d, op, a, c) => match (kf(a, &known), kf(c, &known)) {
                    (Some(x), Some(y)) => Some(ConstB(*d, match *op {
                        "==" => x == y,
                        "!=" => x != y,
                        "<" => x < y,
                        "<=" => x <= y,
                        ">" => x > y,
                        _ => x >= y,
                    })),
                    _ => None,
                },
                Not(d, s) => kb(s, &known).map(|v| ConstB(*d, !v)),
                IntToF64(d, s) => ki(s, &known).map(|v| ConstF(*d, v as f64)),
                NegF(d, s) => kf(s, &known).map(|v| ConstF(*d, -v)),
                NegI(d, s, _) => ki(s, &known).and_then(|v| v.checked_neg()).map(|v| ConstI(*d, v)),
                Copy(d, s) => match known.get(s) {
                    Some(K::I(v)) => Some(ConstI(*d, *v)),
                    Some(K::F(v)) => Some(ConstF(*d, *v)),
                    Some(K::B(v)) => Some(ConstB(*d, *v)),
                    None => None,
                },
                _ => None,
            };
            if let Some(n) = new {
                *inst = n;
                changed = true;
            }
            // what is known after this instruction
            if let Some(d) = writes(inst) {
                match &*inst {
                    ConstI(_, v) => known.insert(d, K::I(*v)),
                    ConstF(_, v) => known.insert(d, K::F(*v)),
                    ConstB(_, v) => known.insert(d, K::B(*v)),
                    _ => known.remove(&d),
                };
            }
        }
        if let Term::Br(c, t, e) = b.term {
            if let Some(K::B(v)) = known.get(&c) {
                b.term = Term::Jmp(if *v { t } else { e });
                changed = true;
            }
        }
    }
    changed
}

fn cmp(op: &str, o: Option<std::cmp::Ordering>) -> bool {
    use std::cmp::Ordering::*;
    let o = o.unwrap_or(Equal);
    match op {
        "==" => o == Equal,
        "!=" => o != Equal,
        "<" => o == Less,
        "<=" => o != Greater,
        ">" => o == Greater,
        _ => o != Less,
    }
}

/// Instructions that do nothing but compute their result (no mistakes, no output).
fn pure(i: &Inst) -> bool {
    use Inst::*;
    match i {
        ConstI(..) | ConstF(..) | ConstB(..) | ConstV(..) | Copy(..) | Box(..) | IntToF64(..) | CmpI(..) | CmpF(..)
        | CmpB(..) | Not(..) | NegF(..) | FnRef(..) | Closure(..) | MakeList(..) | NewMap(..) | NewCell(..)
        | CellGet(..) | Len(..) | NewKey(..) => true,
        BinF(_, op, ..) => ["+", "-", "*"].contains(op),
        _ => false,
    }
}

fn dead_code(f: &mut Func) -> bool {
    let mut changed = false;
    loop {
        let (uses, _) = counts(f);
        let mut removed = false;
        for b in &mut f.blocks {
            let before = b.insts.len();
            b.insts.retain(|i| !(pure(i) && writes(i).is_some_and(|d| !uses.contains_key(&d) && !f.params.contains(&d))));
            removed |= b.insts.len() != before;
        }
        if !removed {
            return changed;
        }
        changed = true;
    }
}

fn unreachable_blocks(f: &mut Func) {
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if b >= seen.len() || seen[b] {
            continue;
        }
        seen[b] = true;
        match &f.blocks[b].term {
            Term::Jmp(t) => stack.push(*t),
            Term::Br(_, t, e) => {
                stack.push(*t);
                stack.push(*e);
            }
            Term::Ret(_) => {}
        }
    }
    for (b, block) in f.blocks.iter_mut().enumerate() {
        if !seen[b] {
            block.insts.clear();
            block.term = Term::Ret(None);
        }
    }
}
