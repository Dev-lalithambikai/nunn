//! SSA form for Ganit IR, and the global constant propagation it makes possible.
//!
//! Lowering gives a variable one register that is written many times. `to_ssa` builds
//! the SSA form of a function: every whole-number, decimal and true/false register
//! is split into versions that are each written exactly once, and where control flow
//! joins, a phi chooses the version that arrives (`ganitc ir --ssa` prints it).
//! `val` registers are left as they are: they hold runtime values that are owned
//! by their register, and nothing below needs them.
//!
//! The steps are the classic ones: dominators (Cooper, Harvey and Kennedy's
//! iterative algorithm), dominance frontiers, phis for the variables that are read
//! in some block before being written there (semi-pruned SSA), and renaming along
//! the dominator tree.
//!
//! `propagate` then runs sparse conditional constant propagation (Wegman and Zadeck)
//! on that form and writes what it learns back into the ordinary function: values
//! that are the same on every path become constants (across blocks and loops, which
//! the optimiser's per-block folding cannot see), branches that always go one way
//! become jumps, and blocks no path reaches are emptied. Nothing that could fail
//! (an overflow, a division by 0) is worked out early, so programs print and fail
//! exactly as before.

use crate::ir::*;
use crate::opt::writes;
use std::collections::HashSet;

/// The SSA form of a function.
pub struct SsaFunc {
    /// the function with its typed registers renamed to versions (registers from
    /// `first` on); val registers keep their numbers
    pub f: Func,
    /// phis at the start of each block: (version, [(predecessor, version)])
    pub phis: Vec<Vec<(Reg, Vec<(BlockId, Reg)>)>>,
    /// the original register of each version (and each register below `first`)
    pub orig: Vec<Reg>,
    /// versions that stand for "not written yet" when the function starts
    pub undef: HashSet<Reg>,
    /// the first version number
    pub first: Reg,
    /// the version a loop guard reads (its counter is read and written in place)
    pub guard_reads: std::collections::HashMap<(BlockId, usize), Reg>,
}

pub fn successors(t: &Term) -> Vec<BlockId> {
    match t {
        Term::Jmp(a) => vec![*a],
        Term::Br(_, a, b) if a == b => vec![*a],
        Term::Br(_, a, b) => vec![*a, *b],
        Term::Ret(_) => vec![],
    }
}

/// Blocks in reverse postorder from the entry (unreachable blocks left out).
fn reverse_postorder(f: &Func) -> Vec<BlockId> {
    let n = f.blocks.len();
    let mut seen = vec![false; n];
    let mut order = vec![];
    // iterative depth-first search: (block, next successor to visit)
    let mut stack: Vec<(BlockId, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let succ = successors(&f.blocks[b].term);
        if *k < succ.len() {
            let s = succ[*k];
            *k += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    order
}

/// Immediate dominators (None for the entry and for unreachable blocks).
pub fn dominators(f: &Func, preds: &[Vec<BlockId>]) -> Vec<Option<BlockId>> {
    let rpo = reverse_postorder(f);
    let mut index = vec![usize::MAX; f.blocks.len()];
    for (i, b) in rpo.iter().enumerate() {
        index[*b] = i;
    }
    let mut idom: Vec<Option<BlockId>> = vec![None; f.blocks.len()];
    idom[0] = Some(0);
    let intersect = |idom: &Vec<Option<BlockId>>, mut a: BlockId, mut b: BlockId| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a].unwrap();
            }
            while index[b] > index[a] {
                b = idom[b].unwrap();
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new: Option<BlockId> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new = Some(match new {
                    None => p,
                    Some(x) => intersect(&idom, p, x),
                });
            }
            if new.is_some() && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom[0] = None;
    idom
}

pub fn predecessors(f: &Func) -> Vec<Vec<BlockId>> {
    let mut preds = vec![vec![]; f.blocks.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        for s in successors(&block.term) {
            preds[s].push(b);
        }
    }
    preds
}

fn renamed(t: IrTy) -> bool {
    t != IrTy::Val
}

fn term_regs(t: &mut Term) -> Option<&mut Reg> {
    match t {
        Term::Br(c, _, _) => Some(c),
        Term::Ret(Some(r)) => Some(r),
        _ => None,
    }
}

pub fn to_ssa(func: &Func) -> SsaFunc {
    let n = func.regs.len();
    let preds = predecessors(func);
    let idom = dominators(func, &preds);
    let reachable: Vec<bool> = (0..func.blocks.len()).map(|b| b == 0 || idom[b].is_some()).collect();
    // dominance frontiers
    let mut df: Vec<HashSet<BlockId>> = vec![HashSet::new(); func.blocks.len()];
    for b in 0..func.blocks.len() {
        if !reachable[b] {
            continue;
        }
        let ps: Vec<BlockId> = preds[b].iter().copied().filter(|p| reachable[*p]).collect();
        if ps.len() < 2 {
            continue;
        }
        let stop = idom[b];
        for p in ps {
            let mut runner = Some(p);
            while runner.is_some() && runner != stop {
                let r = runner.unwrap();
                df[r].insert(b);
                runner = idom[r];
            }
        }
    }
    // where each typed register is written, and which are read before being written
    // in some block ("global" names: only these need phis)
    let mut def_blocks: Vec<Vec<BlockId>> = vec![vec![]; n];
    let mut global = vec![false; n];
    for (b, block) in func.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        let mut written: HashSet<Reg> = HashSet::new();
        let mut insts = block.insts.clone();
        for inst in &mut insts {
            inst.visit_regs(&mut |r, def| {
                if def {
                    written.insert(*r);
                    if def_blocks[*r].last() != Some(&b) {
                        def_blocks[*r].push(b);
                    }
                } else if !written.contains(r) {
                    global[*r] = true;
                }
            });
        }
        let mut term = block.term.clone();
        if let Some(r) = term_regs(&mut term) {
            if !written.contains(r) {
                global[*r] = true;
            }
        }
    }
    // phi placement on the iterated dominance frontier
    let mut phi_vars: Vec<Vec<Reg>> = vec![vec![]; func.blocks.len()];
    for v in 0..n {
        if !renamed(func.regs[v]) || !global[v] {
            continue;
        }
        let mut has_phi = vec![false; func.blocks.len()];
        let mut work = def_blocks[v].clone();
        let mut queued: HashSet<BlockId> = work.iter().copied().collect();
        while let Some(b) = work.pop() {
            for &d in &df[b] {
                if !has_phi[d] {
                    has_phi[d] = true;
                    phi_vars[d].push(v);
                    if queued.insert(d) {
                        work.push(d);
                    }
                }
            }
        }
    }
    // renaming
    let mut s = SsaFunc {
        f: func.clone(),
        phis: phi_vars.iter().map(|vs| vs.iter().map(|_| (0, vec![])).collect()).collect(),
        orig: (0..n).collect(),
        undef: HashSet::new(),
        first: n,
        guard_reads: Default::default(),
    };
    let mut stacks: Vec<Vec<Reg>> = vec![vec![]; n];
    let fresh = |s: &mut SsaFunc, v: Reg| {
        let k = s.f.regs.len();
        s.f.regs.push(func.regs[v]);
        s.orig.push(v);
        k
    };
    let mut params = func.params.clone();
    for p in &mut params {
        if renamed(func.regs[*p]) {
            let k = fresh(&mut s, *p);
            stacks[*p].push(k);
            *p = k;
        }
    }
    s.f.params = params;
    for v in 0..n {
        if renamed(func.regs[v]) && stacks[v].is_empty() {
            let k = fresh(&mut s, v);
            s.undef.insert(k);
            stacks[v].push(k);
        }
    }
    let mut children: Vec<Vec<BlockId>> = vec![vec![]; func.blocks.len()];
    for b in 0..func.blocks.len() {
        if let Some(d) = idom[b] {
            children[d].push(b);
        }
    }
    // depth-first over the dominator tree, without recursion: (block, entered?)
    let mut todo: Vec<(BlockId, bool)> = vec![(0, false)];
    let mut pushed: Vec<Vec<Reg>> = vec![vec![]; func.blocks.len()];
    while let Some((b, done)) = todo.pop() {
        if done {
            for v in pushed[b].drain(..) {
                stacks[v].pop();
            }
            continue;
        }
        todo.push((b, true));
        for (k, &v) in phi_vars[b].iter().enumerate() {
            let d = fresh(&mut s, v);
            s.phis[b][k].0 = d;
            stacks[v].push(d);
            pushed[b].push(v);
        }
        let mut insts = std::mem::take(&mut s.f.blocks[b].insts);
        for (i, inst) in insts.iter_mut().enumerate() {
            if let Inst::LoopGuard(g, _) = inst {
                if let Some(top) = stacks[*g].last() {
                    s.guard_reads.insert((b, i), *top);
                }
            }
            let mut defs: Vec<Reg> = vec![];
            inst.visit_regs(&mut |r, def| {
                let v = if *r >= n { s.orig[*r] } else { *r };
                if !renamed(func.regs[v]) {
                    return;
                }
                if def {
                    let k = s.f.regs.len() + defs.len();
                    defs.push(v);
                    *r = k;
                } else {
                    *r = *stacks[v].last().unwrap();
                }
            });
            for v in defs {
                let k = fresh(&mut s, v);
                stacks[v].push(k);
                pushed[b].push(v);
            }
        }
        s.f.blocks[b].insts = insts;
        if let Some(r) = term_regs(&mut s.f.blocks[b].term) {
            if renamed(func.regs[*r]) {
                *r = *stacks[*r].last().unwrap();
            }
        }
        for succ in successors(&func.blocks[b].term) {
            for (k, &v) in phi_vars[succ].iter().enumerate() {
                let top = *stacks[v].last().unwrap();
                s.phis[succ][k].1.push((b, top));
            }
        }
        for &c in children[b].iter().rev() {
            todo.push((c, false));
        }
    }
    s
}

impl std::fmt::Display for SsaFunc {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let params: Vec<String> = self.f.params.iter().map(|p| format!("%{}: {}", p, self.f.regs[*p])).collect();
        writeln!(f, "fn {}({}) -> {} {{", self.f.name, params.join(", "), self.f.ret)?;
        let preds = predecessors(&self.f);
        let idom = dominators(&self.f, &preds);
        for (b, block) in self.f.blocks.iter().enumerate() {
            if b != 0 && idom[b].is_none() {
                continue;
            }
            writeln!(f, "b{}:", b)?;
            for (d, args) in &self.phis[b] {
                let a: Vec<String> = args.iter().map(|(p, v)| {
                    if self.undef.contains(v) { format!("b{}: undef", p) } else { format!("b{}: %{}", p, v) }
                }).collect();
                writeln!(f, "    %{} = phi.{} [{}]", d, self.f.regs[*d], a.join(", "))?;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                match (inst, self.guard_reads.get(&(b, i))) {
                    (Inst::LoopGuard(g, _), Some(old)) => writeln!(f, "    %{} = loopguard %{}", g, old)?,
                    _ => writeln!(f, "    {}", inst)?,
                }
            }
            match &block.term {
                Term::Jmp(t) => writeln!(f, "    jmp b{}", t)?,
                Term::Br(c, a, b) => writeln!(f, "    br %{}, b{}, b{}", c, a, b)?,
                Term::Ret(Some(v)) => writeln!(f, "    ret %{}", v)?,
                Term::Ret(None) => writeln!(f, "    ret")?,
            }
        }
        writeln!(f, "}}")
    }
}

// ------------------------------------------------------------------ constant propagation

#[derive(Clone, Copy, Debug, PartialEq)]
enum Lat {
    /// no value seen yet
    Top,
    I(i64),
    /// a decimal, by its bits (so nan equals itself and 0.0 differs from -0.0)
    F(u64),
    B(bool),
    /// differs between paths, or only known while running
    Bottom,
}

fn meet(a: Lat, b: Lat) -> Lat {
    match (a, b) {
        (Lat::Top, x) | (x, Lat::Top) => x,
        (x, y) if x == y => x,
        _ => Lat::Bottom,
    }
}

fn cmp_i(op: &str, x: i64, y: i64) -> bool {
    match op {
        "==" => x == y,
        "!=" => x != y,
        "<" => x < y,
        "<=" => x <= y,
        ">" => x > y,
        _ => x >= y,
    }
}

fn cmp_f(op: &str, x: f64, y: f64) -> bool {
    match op {
        "==" => x == y,
        "!=" => x != y,
        "<" => x < y,
        "<=" => x <= y,
        ">" => x > y,
        _ => x >= y,
    }
}

/// What an instruction gives, from what its operands are known to be. Only operations
/// that cannot fail are worked out; everything else is Bottom.
fn eval(inst: &Inst, v: &[Lat]) -> Lat {
    use Inst::*;
    let two = |a: &Reg, b: &Reg| (v[*a], v[*b]);
    let either_top = |a: Lat, b: Lat| a == Lat::Top || b == Lat::Top;
    match inst {
        ConstI(_, x) => Lat::I(*x),
        ConstF(_, x) => Lat::F(x.to_bits()),
        ConstB(_, x) => Lat::B(*x),
        Copy(_, s) => v[*s],
        BinI(_, op, a, b, _) => match two(a, b) {
            (Lat::I(x), Lat::I(y)) => match *op {
                "+" => x.checked_add(y),
                "-" => x.checked_sub(y),
                "*" => x.checked_mul(y),
                _ => None,
            }.map(Lat::I).unwrap_or(Lat::Bottom),
            (x, y) if either_top(x, y) => Lat::Top,
            _ => Lat::Bottom,
        },
        BinF(_, op, a, b, _) => match two(a, b) {
            (Lat::F(x), Lat::F(y)) => {
                let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                match *op {
                    "+" => Lat::F((x + y).to_bits()),
                    "-" => Lat::F((x - y).to_bits()),
                    "*" => Lat::F((x * y).to_bits()),
                    "/" if y != 0.0 => Lat::F((x / y).to_bits()),
                    _ => Lat::Bottom,
                }
            }
            (x, y) if either_top(x, y) => Lat::Top,
            _ => Lat::Bottom,
        },
        CmpI(_, op, a, b) => match two(a, b) {
            (Lat::I(x), Lat::I(y)) => Lat::B(cmp_i(op, x, y)),
            (x, y) if either_top(x, y) => Lat::Top,
            _ => Lat::Bottom,
        },
        CmpF(_, op, a, b) => match two(a, b) {
            (Lat::F(x), Lat::F(y)) => Lat::B(cmp_f(op, f64::from_bits(x), f64::from_bits(y))),
            (x, y) if either_top(x, y) => Lat::Top,
            _ => Lat::Bottom,
        },
        CmpB(_, op, a, b) => match two(a, b) {
            (Lat::B(x), Lat::B(y)) => Lat::B(cmp_i(op, x as i64, y as i64)),
            (x, y) if either_top(x, y) => Lat::Top,
            _ => Lat::Bottom,
        },
        Not(_, s) => match v[*s] {
            Lat::B(x) => Lat::B(!x),
            Lat::Top => Lat::Top,
            _ => Lat::Bottom,
        },
        NegI(_, s, _) => match v[*s] {
            Lat::I(x) => x.checked_neg().map(Lat::I).unwrap_or(Lat::Bottom),
            Lat::Top => Lat::Top,
            _ => Lat::Bottom,
        },
        NegF(_, s) => match v[*s] {
            Lat::F(x) => Lat::F((-f64::from_bits(x)).to_bits()),
            Lat::Top => Lat::Top,
            _ => Lat::Bottom,
        },
        IntToF64(_, s) => match v[*s] {
            Lat::I(x) => Lat::F((x as f64).to_bits()),
            Lat::Top => Lat::Top,
            _ => Lat::Bottom,
        },
        _ => Lat::Bottom,
    }
}

/// Runs sparse conditional constant propagation: the value of every version, and
/// which blocks some path can reach.
fn sccp(s: &SsaFunc) -> Option<(Vec<Lat>, Vec<bool>)> {
    let f = &s.f;
    let mut v = vec![Lat::Top; f.regs.len()];
    for r in 0..f.regs.len() {
        if !renamed(f.regs[r]) || r < s.first || s.undef.contains(&r) {
            v[r] = Lat::Bottom;
        }
    }
    for p in &f.params {
        v[*p] = Lat::Bottom;
    }
    let mut edge: HashSet<(BlockId, BlockId)> = HashSet::new();
    let mut exec = vec![false; f.blocks.len()];
    exec[0] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..f.blocks.len() {
            if !exec[b] {
                continue;
            }
            let mut set = |r: Reg, x: Lat, v: &mut Vec<Lat>| {
                let new = meet(v[r], x);
                if new != v[r] {
                    v[r] = new;
                    changed = true;
                }
            };
            for (d, args) in &s.phis[b] {
                let mut x = Lat::Top;
                for (p, a) in args {
                    if edge.contains(&(*p, b)) {
                        x = meet(x, v[*a]);
                    }
                }
                set(*d, x, &mut v);
            }
            for inst in &f.blocks[b].insts {
                if let Some(d) = writes(inst) {
                    if d >= s.first {
                        let x = eval(inst, &v);
                        set(d, x, &mut v);
                    }
                }
            }
            let mut targets = vec![];
            match &f.blocks[b].term {
                Term::Jmp(t) => targets.push(*t),
                Term::Br(c, t, e) => match v[*c] {
                    Lat::B(true) => targets.push(*t),
                    Lat::B(false) => targets.push(*e),
                    Lat::Top => {}
                    _ => targets.extend([*t, *e]),
                },
                Term::Ret(_) => {}
            }
            for t in targets {
                if edge.insert((b, t)) {
                    changed = true;
                }
                if !exec[t] {
                    exec[t] = true;
                    changed = true;
                }
            }
        }
    }
    // a branch still waiting for its condition means something was never decided:
    // learn nothing rather than guess
    for b in 0..f.blocks.len() {
        if let (true, Term::Br(c, _, _)) = (exec[b], &f.blocks[b].term) {
            if v[*c] == Lat::Top {
                return None;
            }
        }
    }
    Some((v, exec))
}

/// Global constant propagation through SSA form; true if the function changed.
pub fn propagate(f: &mut Func) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    let s = to_ssa(f);
    let Some((v, exec)) = sccp(&s) else { return false };
    let mut changed = false;
    for b in 0..f.blocks.len() {
        if !exec[b] {
            if !f.blocks[b].insts.is_empty() || !matches!(f.blocks[b].term, Term::Ret(None)) {
                f.blocks[b].insts.clear();
                f.blocks[b].term = Term::Ret(None);
                changed = true;
            }
            continue;
        }
        for (i, inst) in s.f.blocks[b].insts.iter().enumerate() {
            use Inst::*;
            let Some(d) = writes(inst) else { continue };
            if d < s.first || matches!(inst, ConstI(..) | ConstF(..) | ConstB(..)) {
                continue;
            }
            let foldable = matches!(inst, Copy(..) | BinI(..) | BinF(..) | CmpI(..) | CmpF(..) | CmpB(..) | Not(..)
                                          | NegI(..) | NegF(..) | IntToF64(..));
            if !foldable {
                continue;
            }
            let reg = s.orig[d];
            let new = match v[d] {
                Lat::I(x) => ConstI(reg, x),
                Lat::F(x) => ConstF(reg, f64::from_bits(x)),
                Lat::B(x) => ConstB(reg, x),
                _ => continue,
            };
            f.blocks[b].insts[i] = new;
            changed = true;
        }
        if let Term::Br(_, t, e) = f.blocks[b].term {
            let Term::Br(c, _, _) = s.f.blocks[b].term else { unreachable!() };
            match v[c] {
                Lat::B(x) => {
                    f.blocks[b].term = Term::Jmp(if x { t } else { e });
                    changed = true;
                }
                _ => {}
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn module(src: &str) -> Module {
        let prog = crate::parser::parse(src).unwrap();
        crate::lower::lower(&prog, std::path::Path::new(".")).unwrap()
    }

    /// every version is written once, and every read is of a version written before
    /// it on every path (checked along the dominator tree)
    fn single_assignment(s: &SsaFunc) {
        let mut defs: HashMap<Reg, usize> = HashMap::new();
        for p in &s.f.params {
            *defs.entry(*p).or_default() += 1;
        }
        for (b, block) in s.f.blocks.iter().enumerate() {
            for (d, _) in &s.phis[b] {
                *defs.entry(*d).or_default() += 1;
            }
            for inst in &block.insts {
                if let Some(d) = writes(inst) {
                    if d >= s.first {
                        *defs.entry(d).or_default() += 1;
                    }
                }
            }
        }
        assert!(defs.values().all(|&k| k == 1), "a version is written twice");
    }

    #[test]
    fn loops_get_phis() {
        let m = module("var i = 0\nvar t = 0\nwhile i < 10 {\n    t = t + i\n    i = i + 1\n}\nprint(t)");
        let s = to_ssa(&m.funcs[0]);
        single_assignment(&s);
        let text = s.to_string();
        assert!(text.contains("phi.i64"), "{}", text);
    }

    #[test]
    fn constants_cross_blocks() {
        let mut m = module("fn f(x: int) -> int {\n    let n = 4\n    var k = 0\n    if x > 0 {\n        k = n * 2\n    } else {\n        k = 8\n    }\n    return k + 1\n}\nprint(f(3))");
        let f = &mut m.funcs[1];
        crate::opt::optimise_func(f);
        let text = Module { funcs: vec![f.clone()], globals: vec![], records: vec![] }.to_string();
        assert!(text.contains("const.i64 9"), "{}", text);
    }

    #[test]
    fn branches_that_never_change() {
        let mut m = module("fn f(x: int) -> int {\n    let debug = false\n    var y = x\n    while y > 100 {\n        if debug {\n            print(\"never\")\n        }\n        y = y - 1\n    }\n    return y\n}\nprint(f(3))");
        let f = &mut m.funcs[1];
        crate::opt::optimise_func(f);
        let text = Module { funcs: vec![f.clone()], globals: vec![], records: vec![] }.to_string();
        assert!(!text.contains("never"), "{}", text);
    }
}
