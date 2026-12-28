//! The runtime library: values whose type is only known while the program runs,
//! and the operations on them. It follows interpreter/nunn.py exactly (same
//! results, same printing, same error messages), so compiled programs behave like
//! interpreted ones. The IR machine (vm.rs) uses it today; native code will call it.

use crate::error::NunnError;
use crate::types::{ddiv, describe, dmul, dpow, Dims, ZERO};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Set once the program makes a vector store: from then on `owned` copies values that
/// hold one at once.
pub static STORES_MADE: AtomicBool = AtomicBool::new(false);

/// What all the items of a list are. Each kind but Other says that nothing in the list can
/// change without the list itself changing.
#[derive(Clone, Copy, PartialEq)]
enum Items {
    Ints,
    Numbers,
    Texts,
    /// numbers, texts, true, false and none, mixed
    Plain,
    Other,
}

thread_local! {
    /// The kinds of the last long lists looked at. list_mut() moves the items of a list
    /// that has a Weak somewhere else before it changes them, so what a Weak still points
    /// to is what was looked at.
    static LOOKED_AT: RefCell<[(std::rc::Weak<Vec<Value>>, Items); 64]> =
        const { RefCell::new([const { (std::rc::Weak::new(), Items::Other) }; 64]) };
}

/// What kind of items a list has. Going through a long list each time it is given to a
/// function would cost as much as the work done with it: the answer is remembered.
fn items_kind(l: &Rc<Vec<Value>>) -> Items {
    let look = || {
        let kind = |v: &Value| match v {
            Value::Int(_) => Items::Ints,
            Value::Float(_) => Items::Numbers,
            Value::Text(_) => Items::Texts,
            Value::Bool(_) | Value::None => Items::Plain,
            _ => Items::Other,
        };
        let mut all = l.first().map_or(Items::Plain, kind);
        for v in l.iter() {
            all = match (all, kind(v)) {
                (_, Items::Other) | (Items::Other, _) => return Items::Other,
                (a, b) if a == b => a,
                (Items::Ints | Items::Numbers, Items::Ints | Items::Numbers) => Items::Numbers,
                _ => Items::Plain,
            };
        }
        all
    };
    if l.len() < 64 {
        return look();
    }
    LOOKED_AT.with(|known| {
        let place = &mut known.borrow_mut()[Rc::as_ptr(l) as usize / 16 % 64];
        if place.0.strong_count() == 0 || !std::ptr::eq(place.0.as_ptr(), Rc::as_ptr(l)) {
            let kind = look();
            if kind == Items::Other {
                return kind;
            }
            *place = (Rc::downgrade(l), kind);
        }
        place.1
    })
}

/// The items of a list, ready to change: copied first if another list shares them.
pub fn list_mut(l: &RefCell<Rc<Vec<Value>>>) -> std::cell::RefMut<'_, Vec<Value>> {
    std::cell::RefMut::map(l.borrow_mut(), Rc::make_mut)
}
pub fn map_mut(m: &RefCell<Rc<MapData>>) -> std::cell::RefMut<'_, MapData> {
    std::cell::RefMut::map(m.borrow_mut(), Rc::make_mut)
}

/// A map's entries in the order they were added (as Python's dict keeps them), with a
/// hash index from each key to its place, so finding a key does not walk the entries
/// (a tokenizer's vocabulary has a quarter of a million). Reading the entries goes
/// through Deref; changes go through set() and remove_at(), which keep the index.
#[derive(Clone, Debug, Default)]
pub struct MapData {
    items: Vec<(Value, Value)>,
    /// Each entry's number, counting up in the order they were added, and which entry a key
    /// has: taking an entry out moves the others, but their numbers stay (both are empty in a
    /// small map).
    ids: Vec<usize>,
    index: std::collections::HashMap<MapKey, usize>,
}

/// Maps of up to this many entries are searched entry by entry (no index to build).
const SMALL_MAP: usize = 8;

/// A key as the index knows it: equal keys (as Python's == sees them: 1 and 1.0
/// are one key) give the same MapKey.
#[derive(Clone, Debug, PartialEq, Eq)]
enum MapKey {
    Text(Rc<str>),
    Int(i64),
    Float(u64),
}

impl std::hash::Hash for MapKey {
    /// One write for each key (the derived way hashes the kind and an end mark too).
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match self {
            MapKey::Text(t) => h.write(t.as_bytes()),
            MapKey::Int(i) => h.write_i64(*i),
            MapKey::Float(f) => h.write_u64(*f),
        }
    }
}

fn map_key(k: &Value) -> Option<MapKey> {
    match k {
        Value::Text(t) => Some(MapKey::Text(t.clone())),
        Value::Int(i) => Some(MapKey::Int(*i)),
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Some(MapKey::Int(*f as i64)),
        Value::Float(f) => Some(MapKey::Float(f.to_bits())),
        _ => None,
    }
}

impl MapData {
    pub fn new(items: Vec<(Value, Value)>) -> MapData {
        let mut m = MapData { items, ..Default::default() };
        m.reindex();
        m
    }
    fn reindex(&mut self) {
        self.index.clear();
        self.ids.clear();
        if self.items.len() <= SMALL_MAP {
            return;
        }
        self.ids.extend(0..self.items.len());
        for (i, (k, _)) in self.items.iter().enumerate() {
            if let Some(key) = map_key(k) {
                self.index.entry(key).or_insert(i);   // the first of equal keys, as a search finds
            }
        }
    }
    /// Where key k is (None: not in the map).
    pub fn pos(&self, k: &Value) -> Option<usize> {
        if matches!(k, Value::Bool(_)) {
            return None;   // true equals 1, but is not a key
        }
        if self.items.len() <= SMALL_MAP {
            return self.items.iter().position(|(x, _)| x == k);
        }
        match map_key(k) {
            Some(key) => self.index.get(&key).and_then(|id| self.ids.binary_search(id).ok()).filter(|p| self.items[*p].0 == *k),
            None => self.items.iter().position(|(x, _)| x == k),
        }
    }
    pub fn get(&self, k: &Value) -> Option<&Value> {
        self.pos(k).map(|p| &self.items[p].1)
    }
    pub fn get_mut(&mut self, k: &Value) -> Option<&mut Value> {
        self.pos(k).map(|p| &mut self.items[p].1)
    }
    pub fn contains(&self, k: &Value) -> bool {
        self.pos(k).is_some()
    }
    /// m[k] = v: replaces k's value, or adds k at the end.
    pub fn set(&mut self, k: Value, v: Value) {
        match self.pos(&k) {
            Some(p) => self.items[p].1 = v,
            None => {
                self.items.push((k, v));
                if self.items.len() == SMALL_MAP + 1 {
                    self.reindex();
                } else if self.items.len() > SMALL_MAP + 1 {
                    let id = self.ids.last().unwrap() + 1;
                    self.ids.push(id);
                    if let Some(key) = map_key(&self.items.last().unwrap().0) {
                        self.index.insert(key, id);
                    }
                }
            }
        }
    }
    pub fn remove_at(&mut self, p: usize) {
        let (k, _) = self.items.remove(p);
        if self.items.len() <= SMALL_MAP {
            return self.reindex();
        }
        self.ids.remove(p);
        if let Some(key) = map_key(&k) {
            self.index.remove(&key);
        }
    }
}

impl std::ops::Deref for MapData {
    type Target = Vec<(Value, Value)>;
    fn deref(&self) -> &Vec<(Value, Value)> {
        &self.items
    }
}
pub fn fields_mut(r: &RecVal) -> std::cell::RefMut<'_, Vec<(Rc<str>, Value)>> {
    std::cell::RefMut::map(r.fields.borrow_mut(), Rc::make_mut)
}

/// A number with a physical dimension, as units.Quantity: `value` is in SI base
/// units; `label` and `scale` remember the unit it was written in (km: 1000).
#[derive(Debug, Clone, PartialEq)]
pub struct Qty {
    pub value: f64,
    pub dims: Dims,
    pub label: Option<Rc<str>>,
    pub scale: f64,
}

#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(Rc<str>),
    /// Lists are shared while a value is passed along, and copied when it is bound
    /// to a name (value semantics): see `owned`.
    /// The items are shared too until one side changes them (copy on write): see `owned`.
    List(Rc<RefCell<Rc<Vec<Value>>>>),
    Fn(usize),
    Builtin(&'static str),
    Qty(Rc<Qty>),
    /// Keys in the order they were added, like the interpreter's dict.
    Map(Rc<RefCell<Rc<MapData>>>),
    Rec(Rc<RecVal>),
    /// Tensors are shared while passed along and copied on binding, like lists.
    Tensor(Rc<RefCell<crate::tensor::Tensor>>),
    /// Images and audio never change, so they are shared freely.
    Image(Rc<crate::media::Image>),
    Audio(Rc<crate::media::Audio>),
    /// A vector store changes in place with add(), and is copied on binding.
    Store(Rc<RefCell<crate::store::Store>>),
    /// A variable shared between a function and the functions nested in it.
    Cell(Rc<RefCell<Value>>),
    /// A nested function as a value: its number and the cells it shares.
    Closure(usize, Rc<Vec<Value>>),
}

/// A record value: its type's number and name, and its fields in order.
#[derive(Debug)]
pub struct RecVal {
    pub rtype: usize,
    pub name: Rc<str>,
    pub fields: RefCell<Rc<Vec<(Rc<str>, Value)>>>,
}

pub type RtResult<T> = Result<T, NunnError>;

pub fn err(msg: impl Into<String>, line: usize) -> NunnError {
    NunnError::new(msg, line)
}

impl Value {
    pub fn text(s: &str) -> Value {
        Value::Text(Rc::from(s))
    }
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(Rc::new(items))))
    }
    pub fn map(items: Vec<(Value, Value)>) -> Value {
        Value::Map(Rc::new(RefCell::new(Rc::new(MapData::new(items)))))
    }

    /// The interpreter's type_name().
    pub fn type_name(&self) -> String {
        match self {
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "f64",
            Value::Text(_) => "text",
            Value::List(_) => "list",
            Value::Fn(_) => "fn",
            Value::Builtin("push" | "remove" | "add") => "text",
            Value::Builtin(_) => "fn",
            Value::Qty(q) => return describe(&q.dims),
            Value::Map(_) => "map",
            Value::Rec(r) => return r.name.to_string(),
            Value::Tensor(_) => "tensor",
            Value::Image(_) => "image",
            Value::Audio(_) => "audio",
            Value::Store(_) => "store",
            Value::Cell(c) => return c.borrow().type_name(),
            Value::Closure(..) => "fn",
        }
        .to_string()
    }

    /// Quantity(value, dims, label, scale)
    pub fn qty(value: f64, dims: Dims, label: Option<Rc<str>>, scale: f64) -> Value {
        Value::Qty(Rc::new(Qty { value, dims, label, scale }))
    }

    /// Quantity.make: when all units cancel, a plain number again.
    pub fn make_qty(value: f64, dims: Dims, label: Option<Rc<str>>, scale: f64) -> Value {
        if dims == ZERO && label.is_none() {
            return Value::Float(value);
        }
        Value::qty(value, dims, label, scale)
    }

    /// A copy that shares nothing with the original: binding a value never aliases.
    pub fn owned(&self) -> Value {
        if STORES_MADE.load(Ordering::Relaxed) && self.holds_store() {
            return self.deep_copy();
        }
        // copy on write: a new list, map or record that shares its items until one of
        // them is changed (`unshared`, `index_mut`); the items inside are separated
        // the same way when they are reached for a change
        match self {
            Value::List(l) => Value::List(Rc::new(RefCell::new(l.borrow().clone()))),
            Value::Map(m) => Value::Map(Rc::new(RefCell::new(m.borrow().clone()))),
            Value::Rec(r) => Value::Rec(Rc::new(RecVal {
                rtype: r.rtype,
                name: r.name.clone(),
                fields: RefCell::new(r.fields.borrow().clone()),
            })),
            Value::Tensor(t) => Value::Tensor(Rc::new(RefCell::new(t.borrow().copy()))),
            v => v.clone(),
        }
    }

    /// Whether there is a vector store in this value, however deep.
    fn holds_store(&self) -> bool {
        match self {
            Value::Store(_) => true,
            Value::List(l) => items_kind(&l.borrow()) == Items::Other && l.borrow().iter().any(|v| v.holds_store()),
            Value::Map(m) => m.borrow().iter().any(|(_, v)| v.holds_store()),
            Value::Rec(r) => r.fields.borrow().iter().any(|(_, v)| v.holds_store()),
            _ => false,
        }
    }

    /// A copy made at once, all the way down. Used when it holds a vector store: copying a
    /// store reseeds its graph, so the copy must be made when the value is bound, on the
    /// side that is bound, never later on whichever side changes first.
    pub fn deep_copy(&self) -> Value {
        match self {
            Value::List(l) => Value::list(l.borrow().iter().map(|v| v.deep_copy()).collect()),
            Value::Map(m) => Value::map(m.borrow().iter().map(|(k, v)| (k.clone(), v.deep_copy())).collect()),
            Value::Rec(r) => Value::Rec(Rc::new(RecVal {
                rtype: r.rtype,
                name: r.name.clone(),
                fields: RefCell::new(Rc::new(r.fields.borrow().iter().map(|(k, v)| (k.clone(), v.deep_copy())).collect())),
            })),
            Value::Tensor(t) => Value::Tensor(Rc::new(RefCell::new(t.borrow().copy()))),
            Value::Store(st) => Value::Store(Rc::new(RefCell::new(st.borrow().copy()))),
            v => v.clone(),
        }
    }

    /// Whether a list, map, record, tensor or store is reachable from somewhere else
    /// too (another variable's items), so changing it in place would be seen there.
    fn shared(&self) -> bool {
        match self {
            Value::List(l) => Rc::strong_count(l) > 1,
            Value::Map(m) => Rc::strong_count(m) > 1,
            Value::Rec(r) => Rc::strong_count(r) > 1,
            Value::Tensor(t) => Rc::strong_count(t) > 1,
            Value::Store(s) => Rc::strong_count(s) > 1,
            _ => false,
        }
    }

    pub fn is_num(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Value::Int(i) => *i as f64,
            Value::Float(f) => *f,
            Value::Bool(b) => *b as i64 as f64,
            _ => f64::NAN,
        }
    }
}

/// A whole number against a decimal, exactly (as a decimal, a whole number past 2^53
/// would be rounded first). None when the decimal is not a number.
fn cmp_int_float(i: i64, f: f64) -> Option<std::cmp::Ordering> {
    const TOP: f64 = 9223372036854775808.0; // 2^63
    if f.is_nan() {
        None
    } else if f >= TOP {
        Some(std::cmp::Ordering::Less)
    } else if f < -TOP {
        Some(std::cmp::Ordering::Greater)
    } else {
        let t = f.trunc();
        Some(i.cmp(&(t as i64)).then(t.partial_cmp(&f)?))
    }
}

/// math.isclose(rel_tol=1e-12, abs_tol=1e-300): when two quantities are ==.
fn close(a: f64, b: f64) -> bool {
    a == b || ((a - b).abs() <= (1e-12 * a.abs().max(b.abs())).max(1e-300) && a.is_finite() && b.is_finite())
}

impl PartialEq for Value {
    /// Python's ==: 1 == 1.0, lists item by item, different kinds are unequal.
    fn eq(&self, o: &Value) -> bool {
        use Value::*;
        match (self, o) {
            (None, None) => true,
            (Bool(a), Bool(b)) => a == b,
            (Int(a), Int(b)) => a == b,
            (Int(a), Float(b)) | (Float(b), Int(a)) => cmp_int_float(*a, *b) == Some(std::cmp::Ordering::Equal),
            (Bool(_) | Int(_) | Float(_), Bool(_) | Int(_) | Float(_)) => self.as_f64() == o.as_f64(),
            (Text(a), Text(b)) => a == b,
            (List(a), List(b)) => *a.borrow() == *b.borrow(),
            (Fn(a), Fn(b)) => a == b,
            (Builtin(a), Builtin(b)) => a == b,
            // math.isclose(rel_tol=1e-12, abs_tol=1e-300)
            // dicts are equal whatever the order; records need the same type
            (Map(a), Map(b)) => {
                let (a, b) = (a.borrow(), b.borrow());
                a.len() == b.len() && a.iter().all(|(k, v)| b.get(k) == Some(v))
            }
            (Rec(a), Rec(b)) => {
                a.rtype == b.rtype && {
                    let (x, y) = (a.fields.borrow(), b.fields.borrow());
                    x.len() == y.len() && x.iter().all(|(k, v)| y.iter().any(|(k2, v2)| k == k2 && v == v2))
                }
            }
            (Tensor(a), Tensor(b)) => crate::tensor::equal(&a.borrow(), &b.borrow()),
            (Image(a), Image(b)) => a == b,
            (Audio(a), Audio(b)) => b.equal(a),
            (Store(a), Store(b)) => a.borrow().equal(&b.borrow()),
            (Closure(f, a), Closure(g, b)) => f == g && Rc::ptr_eq(a, b),
            (Qty(a), Qty(b)) => {
                a.dims == b.dims && close(a.value, b.value)
            }
            _ => false,
        }
    }
}

// ------------------------------------------------------------------ printing

/// Python's format(v, ".{prec}g").
pub fn format_g(v: f64, prec: usize) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{:.*e}", prec - 1, v);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= prec as i32 {
        format!("{}e{}{:02}", strip(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let decimals = (prec as i32 - 1 - exp).max(0) as usize;
        strip(&format!("{:.*}", decimals, v))
    }
}

/// The interpreter's show(): how print() writes a value.
pub fn show(v: &Value) -> String {
    match v {
        Value::None => "none".into(),
        Value::Bool(b) => if *b { "true".into() } else { "false".into() },
        Value::Int(i) => i.to_string(),
        Value::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format_g(*f, 10)
            }
        }
        Value::Text(s) => s.to_string(),
        Value::List(l) => format!("[{}]", l.borrow().iter().map(show_inner).collect::<Vec<_>>().join(", ")),
        Value::Fn(f) => fn_text(*f),
        Value::Builtin(n) => format!("<built-in {}>", n),
        Value::Qty(q) => format!("{} {}", show(&amount(q)), unit_text(q)),
        Value::Map(m) => format!("{{{}}}", m.borrow().iter()
            .map(|(k, v)| format!("{}: {}", show_inner(k), show_inner(v))).collect::<Vec<_>>().join(", ")),
        Value::Rec(r) => format!("{}({})", r.name, r.fields.borrow().iter()
            .map(|(k, v)| format!("{}: {}", k, show_inner(v))).collect::<Vec<_>>().join(", ")),
        Value::Tensor(t) => crate::tensor::show_tensor(&t.borrow()),
        Value::Image(i) => i.describe(),
        Value::Audio(a) => a.describe(),
        Value::Store(st) => st.borrow().describe(),
        Value::Cell(c) => show(&c.borrow()),
        Value::Closure(f, _) => fn_text(*f),
    }
}

thread_local! {
    /// Each compiled function's name and whether it is a task, for printing them.
    static FN_NAMES: RefCell<Vec<(String, bool)>> = const { RefCell::new(Vec::new()) };
}

pub fn set_fn_names(names: Vec<(String, bool)>) {
    FN_NAMES.with(|n| *n.borrow_mut() = names);
}

/// How print() shows function number f: <fn name> or <task name>.
fn fn_text(f: usize) -> String {
    FN_NAMES.with(|n| match n.borrow().get(f) {
        Some((name, true)) => format!("<task {}>", name),
        Some((name, false)) => format!("<fn {}>", name),
        None => "<fn>".to_string(),
    })
}

/// Python's str() of a map key, for "did you mean" suggestions.
fn key_text(k: &Value) -> String {
    match k {
        Value::Float(f) => crate::lexer::py_float(*f),
        other => show(other),
    }
}

pub fn check_key(k: &Value, line: usize) -> RtResult<()> {
    match k {
        Value::Text(_) | Value::Int(_) | Value::Float(_) => Ok(()),
        other => Err(err(format!("a map key must be text or a number, not {}", other.type_name()), line)),
    }
}

fn missing_key(m: &[(Value, Value)], k: &Value, line: usize) -> NunnError {
    let texts: Vec<String> = m.iter().map(|(x, _)| key_text(x)).collect();
    let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
    let hint = match crate::similar::closest(&key_text(k), &refs, 0.6) {
        Some(c) => {
            // the last key with that text, as a dict built from the keys would keep
            let key = m.iter().rev().find(|(x, _)| key_text(x) == c).map(|(x, _)| x.clone()).unwrap();
            format!("did you mean {}?", show_inner(&key))
        }
        None => "check first with has(map, key)".into(),
    };
    err(format!("{} is not in the map", show_inner(k)), line).hint(hint)
}

/// Bytes a value occupies, in the model the compiler will use (heap_size).
pub fn heap_size(v: &Value) -> usize {
    let nested = |x: &Value| {
        matches!(x, Value::List(_) | Value::Text(_) | Value::Map(_) | Value::Rec(_) | Value::Tensor(_) | Value::Image(_)
                 | Value::Audio(_) | Value::Store(_))
    };
    match v {
        Value::Map(m) => {
            let m = m.borrow();
            48 + 16 * m.len() + m.iter().flat_map(|(k, x)| [k, x]).filter(|x| nested(x)).map(heap_size).sum::<usize>()
        }
        Value::Rec(r) => {
            let f = r.fields.borrow();
            24 + 8 * f.len() + f.iter().map(|(_, x)| x).filter(|x| nested(x)).map(heap_size).sum::<usize>()
        }
        Value::List(l) => {
            let l = l.borrow();
            24 + 8 * l.len()
                + l.iter().filter(|x| matches!(x, Value::List(_) | Value::Text(_))).map(heap_size).sum::<usize>()
        }
        Value::Text(s) => 24 + s.len(),
        Value::Tensor(t) => t.borrow().nbytes() + 64,
        Value::Image(i) => i.nbytes() + 64,
        Value::Audio(a) => a.nbytes() + 64,
        Value::Store(st) => st.borrow().nbytes() + 64,
        _ => 0,
    }
}

pub fn value_size(v: &Value) -> usize {
    match v {
        Value::List(_) | Value::Text(_) | Value::Map(_) | Value::Rec(_) | Value::Tensor(_) | Value::Image(_)
        | Value::Audio(_) | Value::Store(_) => heap_size(v),
        Value::Qty(_) => 16,
        Value::None => 0,
        _ => 8,
    }
}

/// field_of: a record's field.
pub fn field(v: &Value, name: &str, line: usize) -> RtResult<Value> {
    match v {
        Value::Tensor(t) => crate::tensor::field(&t.borrow(), name).map_err(|e| terr(e, line)),
        Value::Image(_) | Value::Audio(_) => crate::media::field(v, name).unwrap().map_err(|e| terr(e, line)),
        Value::Store(st) => crate::store::field(&st.borrow(), name).map_err(|e| terr(e, line)),
        Value::Rec(r) => {
            let f = r.fields.borrow();
            if let Some((_, x)) = f.iter().find(|(k, _)| &**k == name) {
                return Ok(x.clone());
            }
            let names: Vec<&str> = f.iter().map(|(k, _)| &**k).collect();
            let hint = match crate::similar::closest(name, &names, 0.6) {
                Some(c) => format!("did you mean '{}'?", c),
                None => format!("fields: {}", names.join(", ")),
            };
            Err(err(format!("{} has no field '{}'", r.name, name), line).hint(hint))
        }
        other => Err(err(format!("a {} has no fields", other.type_name()), line)
            .hint(crate::habits::habit(&format!(".{}", name)).unwrap_or("only records and modules have fields"))),
    }
}

pub fn set_field(v: &Value, name: &str, x: Value, line: usize) -> RtResult<()> {
    if let Value::Rec(r) = v {
        let place = r.fields.borrow().iter().position(|(k, _)| &**k == name);
        if let Some(i) = place {
            fields_mut(r)[i].1 = x;
            return Ok(());
        }
    }
    field(v, name, line).map(|_| ())
}

/// The number as shown, in the quantity's own unit.
pub fn amount(q: &Qty) -> Value {
    if q.label.is_none() {
        return Value::Float(q.value);
    }
    let a = q.value / q.scale;
    if q.scale != 1.0 && a.abs() < 9007199254740992.0 {
        // 7 cm is kept as 0.07 m, and 0.07 / 0.01 is 7.000000000000001: a whole number
        // within the rounding of those two steps is the number that was meant
        let whole = a.round_ties_even();
        if (a - whole).abs() <= 4.5e-16 * whole.abs() {
            return Value::Float(whole);
        }
    }
    Value::Float(a)
}

pub fn unit_text(q: &Qty) -> String {
    if let Some(l) = &q.label {
        return l.to_string();
    }
    if let Some((_, n)) = crate::units::DISPLAY.iter().find(|(d, _)| *d == q.dims) {
        return n.to_string();
    }
    crate::types::base_formula(&q.dims)
}

/// The spaces trim(), words(), int() and float() leave out: Unicode's, and the four
/// separators U+001C to U+001F, as in the interpreter.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// A text that may hold a number, without spaces around it and with the digits of the nine
/// scripts from Devanagari to Malayalam (128 apart in Unicode) and of Urdu as 0 to 9.
fn digits(t: &str) -> String {
    let digit = |c: char| match c as u32 {
        n @ 0x966..=0xD6F if (n - 0x966) % 128 < 10 => char::from(b'0' + ((n - 0x966) % 128) as u8),
        n @ 0x6F0..=0x6F9 => char::from(b'0' + (n - 0x6F0) as u8),
        _ => c,
    };
    trim(t).chars().map(digit).collect()
}

pub fn trim(t: &str) -> &str {
    t.trim_matches(is_space)
}

/// Inside a list, text is shown with its quotes.
pub fn show_inner(v: &Value) -> String {
    match v {
        Value::Text(s) => format!("\"{}\"", s.replace('"', "\\\"")),
        v => show(v),
    }
}

// ------------------------------------------------------------------ operators

fn need_num(v: &Value, op: &str, line: usize) -> RtResult<()> {
    if v.is_num() {
        Ok(())
    } else {
        Err(err(format!("'{}' needs numbers, but got {}", op, v.type_name()), line))
    }
}

fn zero_div(line: usize) -> NunnError {
    err("division by zero", line).hint("check the divisor is not 0 before dividing")
}

fn too_big(line: usize) -> NunnError {
    err("this whole number is too big for 64 bits", line)
        .hint("compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values")
}

/// A whole decimal as a whole number, for int(), round(), floor() and ceil().
fn whole(f: f64, name: &str, line: usize) -> RtResult<Value> {
    if !f.is_finite() {
        let what = if f.is_nan() { "not-a-number" } else { "infinity" };
        return Err(err(format!("{}(): {} cannot become a whole number", name, what), line));
    }
    if !(-9223372036854775808.0..9223372036854775808.0).contains(&f) {
        return Err(too_big(line));
    }
    Ok(Value::Int(f as i64))
}

/// Python's round(x, n) for n other than 0: the nearest decimal with n digits after the point
/// (n < 0: tens, hundreds...), from x's exact value; halves go to the even digit.
fn round_digits(x: f64, n: i64) -> f64 {
    if x == 0.0 || !x.is_finite() || n > 1100 {
        return x;
    }
    if n >= 0 {
        return format!("{:.*}", n as usize, x).parse().unwrap_or(x);
    }
    // the power of ten of the first digit, plus n, is how many digits after the first stay
    let e: i64 = format!("{:e}", x).split('e').nth(1).and_then(|e| e.parse().ok()).unwrap_or(0);
    let r = if e + n >= 0 {
        format!("{:.*e}", (e + n) as usize, x).parse().unwrap_or(x)
    } else if e + n == -1 && x.abs() > format!("5e{}", e).parse().unwrap_or(f64::MAX) {
        format!("1e{}", e + 1).parse().unwrap_or(f64::INFINITY)
    } else {
        0.0
    };
    r.abs().copysign(x)
}

/// round(x, n) for a whole number and n < 0.
fn round_int(x: i64, n: i64) -> Option<i64> {
    let p = 10i128.checked_pow(n.unsigned_abs().min(30) as u32)?;
    let (q, r) = ((x as i128).div_euclid(p), (x as i128).rem_euclid(p));
    let up = 2 * r > p || (2 * r == p && q % 2 != 0);
    i64::try_from((q + up as i128) * p).ok()
}

/// a ^ b on decimals: what is not a real number is a mistake, as sqrt(-1) is.
pub fn power(a: f64, b: f64, line: usize) -> RtResult<f64> {
    if a == 0.0 && b < 0.0 {
        return Err(zero_div(line));
    }
    let r = a.powf(b);
    if r.is_nan() && !a.is_nan() && !b.is_nan() {
        return Err(err("a negative number can only be raised to whole-number powers", line)
            .hint("the result would not be a real number"));
    }
    Ok(r)
}

/// Python's % on floats: the result takes the sign of the divisor.
pub fn py_fmod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r == 0.0 { r.copysign(b) } else if (r < 0.0) != (b < 0.0) { r + b } else { r }
}

pub fn int_op(op: &str, a: i64, b: i64, line: usize) -> RtResult<i64> {
    match op {
        "+" => a.checked_add(b).ok_or_else(|| too_big(line)),
        "-" => a.checked_sub(b).ok_or_else(|| too_big(line)),
        "*" => a.checked_mul(b).ok_or_else(|| too_big(line)),
        "%" => {
            if b == 0 {
                return Err(zero_div(line));
            }
            let r = a.wrapping_rem(b);
            Ok(if r != 0 && (r < 0) != (b < 0) { r + b } else { r })
        }
        "floor_div" | "int_div" => whole_div(op == "floor_div", a, b, line),
        _ => bit_op(op, a, b, line),
    }
}

/// floor(a / b), or int(a / b), of two whole numbers.
#[inline]
pub fn whole_div(floor: bool, a: i64, b: i64, line: usize) -> RtResult<i64> {
    const EXACT: std::ops::Range<i64> = -(1 << 53) + 1..1 << 53;
    if b != 0 && EXACT.contains(&a) && EXACT.contains(&b) {
        // both are decimals exactly, and a quotient that is not whole is further from the
        // next whole number than a decimal's rounding: the machine's division gives the same
        return Ok(a / b - (floor && a % b != 0 && (a ^ b) < 0) as i64);
    }
    // what the operator and the built-in say one after the other
    let q = binop("/", &Value::Int(a), &Value::Int(b), line)?;
    match call_builtin(if floor { "floor" } else { "int" }, &[q], line, &mut String::new())? {
        Value::Int(i) => Ok(i),
        _ => unreachable!("floor() and int() give whole numbers"),
    }
}

/// The bit built-ins with two values, on machine words.
#[inline]
pub fn bit_op(name: &str, a: i64, b: i64, line: usize) -> RtResult<i64> {
    Ok(match name {
        "bit_and" => a & b,
        "bit_or" => a | b,
        "bit_xor" => a ^ b,
        "shift_left" => ((a as u64) << shift(name, &Value::Int(b), line)?) as i64,
        "shift_right" => ((a as u64) >> shift(name, &Value::Int(b), line)?) as i64,
        "wrap_add" => a.wrapping_add(b),
        "wrap_mul" => a.wrapping_mul(b),
        _ => unreachable!("bit_op {}", name),
    })
}

pub fn float_op(op: &str, a: f64, b: f64, line: usize) -> RtResult<f64> {
    Ok(match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => {
            if b == 0.0 {
                return Err(zero_div(line));
            }
            a / b
        }
        "%" => {
            if b == 0.0 {
                return Err(zero_div(line));
            }
            py_fmod(a, b)
        }
        "^" => power(a, b, line)?,
        _ => unreachable!("float_op {}", op),
    })
}

/// Two texts as one, made in one piece.
pub fn join_texts(a: &str, b: &str) -> Value {
    let mut both = Rc::<[u8]>::new_uninit_slice(a.len() + b.len());
    let room = Rc::get_mut(&mut both).expect("nobody else has it yet").as_mut_ptr() as *mut u8;
    // both parts are written, a.len() + b.len() bytes, and texts one after the other are UTF-8
    unsafe {
        std::ptr::copy_nonoverlapping(a.as_ptr(), room, a.len());
        std::ptr::copy_nonoverlapping(b.as_ptr(), room.add(a.len()), b.len());
        Value::Text(Rc::from_raw(Rc::into_raw(both.assume_init()) as *const str))
    }
}

/// The operators on two plain numbers or two texts, when nothing can go wrong; `op` is
/// the operator's first two bytes (the second is 0 in "+"). None: ask binop().
#[inline]
pub fn quick_binop(op: [u8; 2], a: &Value, b: &Value) -> Option<Value> {
    let (x, y) = match (a, b) {
        (Value::Int(x), Value::Int(y)) => {
            let (x, y) = (*x, *y);
            return Some(match &op {
                b"+\0" => Value::Int(x.checked_add(y)?),
                b"-\0" => Value::Int(x.checked_sub(y)?),
                b"*\0" => Value::Int(x.checked_mul(y)?),
                b"%\0" if y > 0 => Value::Int(x.rem_euclid(y)),
                b"/\0" if y > 0 => if x % y == 0 { Value::Int(x / y) } else { Value::Float(x as f64 / y as f64) },
                b"<\0" => Value::Bool(x < y),
                b"<=" => Value::Bool(x <= y),
                b">\0" => Value::Bool(x > y),
                b">=" => Value::Bool(x >= y),
                b"==" => Value::Bool(x == y),
                b"!=" => Value::Bool(x != y),
                _ => return None,
            });
        }
        (Value::Float(x), Value::Float(y)) => (*x, *y),
        // (a whole number past 2^53 changes when it becomes a decimal)
        (Value::Int(x), Value::Float(y)) if x.unsigned_abs() <= 1 << 53 => (*x as f64, *y),
        (Value::Float(x), Value::Int(y)) if y.unsigned_abs() <= 1 << 53 => (*x, *y as f64),
        (Value::Text(x), Value::Text(y)) => {
            return match &op {
                b"+\0" => Some(join_texts(x, y)),
                b"==" => Some(Value::Bool(x == y)),
                b"!=" => Some(Value::Bool(x != y)),
                _ => None,
            }
        }
        _ => return None,
    };
    Some(match &op {
        b"+\0" => Value::Float(x + y),
        b"-\0" => Value::Float(x - y),
        b"*\0" => Value::Float(x * y),
        b"/\0" if y != 0.0 => Value::Float(x / y),
        b"<\0" => Value::Bool(x < y),
        b"<=" => Value::Bool(x <= y),
        b">\0" => Value::Bool(x > y),
        b">=" => Value::Bool(x >= y),
        b"==" => Value::Bool(x == y),
        b"!=" => Value::Bool(x != y),
        _ => return None,
    })
}

/// The interpreter's binop() for the values the compiler supports.
pub fn binop(op: &str, a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    let c = op.as_bytes();
    if let Some(v) = quick_binop([c[0], c.get(1).copied().unwrap_or(0)], a, b) {
        return Ok(v);
    }
    if op == "==" {
        return Ok(Value::Bool(a == b));
    }
    if op == "!=" {
        return Ok(Value::Bool(a != b));
    }
    if matches!(a, Value::Tensor(_)) || matches!(b, Value::Tensor(_)) {
        return tensor_op(op, a, b, line);
    }
    if matches!(a, Value::Image(_) | Value::Audio(_)) || matches!(b, Value::Image(_) | Value::Audio(_)) {
        if let ("+", Value::Audio(x), Value::Audio(y)) = (op, a, b) {
            return crate::media::join_audio(x, y).map_err(|e| terr(e, line));
        }
        return Err(err(format!("'{}' does not work on {} and {}", op, a.type_name(), b.type_name()), line)
            .hint("audio clips join with +; use mix(a, b) to play them together"));
    }
    let mut op = op;
    if op == "·" {
        if let (Value::List(x), Value::List(y)) = (a, b) {
            let (x, y) = (x.borrow(), y.borrow());
            if x.len() != y.len() {
                return Err(err(format!("vectors must be the same length for · (got {} and {})", x.len(), y.len()), line));
            }
            let mut total = Value::Int(0);
            for (p, q) in x.iter().zip(y.iter()) {
                let prod = binop("*", p, q, line)?;
                total = binop("+", &total, &prod, line)?;
            }
            return Ok(total);
        }
        op = "*";
    }
    if matches!(a, Value::List(_)) || matches!(b, Value::List(_)) {
        if let (Value::List(x), Value::List(y)) = (a, b) {
            let (x, y) = (x.borrow(), y.borrow());
            if op == "+" && x.len() != y.len() {
                return Err(err(format!("cannot add vectors of length {} and {}", x.len(), y.len()), line)
                    .hint("lists add item by item, like vectors; to put one after the other, push() its items in a loop"));
            }
            let items: RtResult<Vec<Value>> = x.iter().zip(y.iter()).map(|(p, q)| binop(op, p, q, line)).collect();
            return Ok(Value::list(items?));
        }
        if let Value::List(x) = a {
            let items: RtResult<Vec<Value>> = x.borrow().iter().map(|p| binop(op, p, b, line)).collect();
            return Ok(Value::list(items?));
        }
        if let Value::List(y) = b {
            let items: RtResult<Vec<Value>> = y.borrow().iter().map(|q| binop(op, a, q, line)).collect();
            return Ok(Value::list(items?));
        }
    }
    if op == "+" && (matches!(a, Value::Text(_)) || matches!(b, Value::Text(_))) {
        return Ok(Value::text(&(show(a) + &show(b))));
    }
    if matches!(a, Value::Qty(_)) || matches!(b, Value::Qty(_)) {
        return quantity_op(op, a, b, line);
    }
    let cmp = ["<", "<=", ">", ">="].contains(&op);
    if cmp && matches!(a, Value::Bool(_)) && !matches!(b, Value::Bool(_)) {
        return Err(err("comparisons cannot be chained like a < b < c", line).hint("write it as a < b and b < c"));
    }
    need_num(a, op, line)?;
    need_num(b, op, line)?;
    if cmp {
        let (x, y) = (a.as_f64(), b.as_f64());
        let r = match (a, b) {
            (Value::Int(p), Value::Int(q)) => match op {
                "<" => p < q,
                "<=" => p <= q,
                ">" => p > q,
                _ => p >= q,
            },
            (Value::Int(p), Value::Float(q)) => ordered(op, cmp_int_float(*p, *q)),
            (Value::Float(p), Value::Int(q)) => ordered(op, cmp_int_float(*q, *p).map(|o| o.reverse())),
            _ => match op {
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                _ => x >= y,
            },
        };
        return Ok(Value::Bool(r));
    }
    match (a, b, op) {
        (Value::Int(x), Value::Int(y), "+" | "-" | "*" | "%") => Ok(Value::Int(int_op(op, *x, *y, line)?)),
        (Value::Int(x), Value::Int(y), "/") => {
            if *y == 0 {
                return Err(zero_div(line));
            }
            // whole when it divides exactly, as in the interpreter
            if x.wrapping_rem(*y) == 0 {
                x.checked_div(*y).map(Value::Int).ok_or_else(|| too_big(line))
            } else { Ok(Value::Float(*x as f64 / *y as f64)) }
        }
        (Value::Int(x), Value::Int(y), "^") => {
            if *y >= 0 {
                // the powers of 1, -1 and 0 fit whatever the exponent: only odd or even counts
                let y = if (-1..=1).contains(x) { (*y).min(2 + y % 2) } else { *y };
                let e = u32::try_from(y).map_err(|_| too_big(line))?;
                x.checked_pow(e).map(Value::Int).ok_or_else(|| too_big(line))
            } else {
                Ok(Value::Float(power(*x as f64, *y as f64, line)?))
            }
        }
        _ => Ok(Value::Float(float_op(op, a.as_f64(), b.as_f64(), line)?)),
    }
}

fn ordered(op: &str, o: Option<std::cmp::Ordering>) -> bool {
    o.is_some_and(|o| match op {
        "<" => o.is_lt(),
        "<=" => o.is_le(),
        ">" => o.is_gt(),
        _ => o.is_ge(),
    })
}

fn unit_error(msg: String, line: usize) -> NunnError {
    err(msg, line).hint("both sides must measure the same kind of thing")
}

/// _same(): the other side must have the same dimension (0 is allowed for + and -).
fn same(q: &Qty, other: &Value, op: &str, line: usize) -> RtResult<f64> {
    let (dims, v) = match other {
        Value::Qty(o) => (o.dims, o.value),
        o => (ZERO, o.as_f64()),
    };
    if dims != q.dims {
        if !matches!(other, Value::Qty(_)) && v == 0.0 && (op == "+" || op == "-") {
            return Ok(0.0);
        }
        let what = if "<>=".contains(op) { "compare".to_string() } else { format!("use '{}' on", op) };
        return Err(unit_error(format!("cannot {} {} and {}", what, describe(&q.dims), describe(&dims)), line));
    }
    Ok(v)
}

/// The interpreter's quantity_op, with Python's reflected operators (3 + 5 kg runs
/// as (5 kg).__radd__(3)).
fn quantity_op(op: &str, a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    for v in [a, b] {
        if !matches!(v, Value::Qty(_)) {
            need_num(v, op, line)?;
        }
    }
    let with = |q: &Qty, value: f64| Value::qty(value, q.dims, q.label.clone(), q.scale);
    match (a, b, op) {
        (Value::Qty(q), _, "+") => Ok(with(q, q.value + same(q, b, "+", line)?)),
        (_, Value::Qty(q), "+") => Ok(with(q, q.value + same(q, a, "+", line)?)),
        (Value::Qty(q), _, "-") => Ok(with(q, q.value - same(q, b, "-", line)?)),
        (_, Value::Qty(q), "-") => Ok(with(q, -q.value + same(q, a, "+", line)?)),
        (Value::Qty(x), Value::Qty(y), "*") => Ok(Value::make_qty(x.value * y.value, dmul(&x.dims, &y.dims), None, 1.0)),
        (Value::Qty(q), n, "*") | (n, Value::Qty(q), "*") => Ok(with(q, q.value * n.as_f64())),
        (Value::Qty(x), Value::Qty(y), "/") => {
            if y.value == 0.0 {
                return Err(zero_div(line));
            }
            Ok(Value::make_qty(x.value / y.value, ddiv(&x.dims, &y.dims), None, 1.0))
        }
        (Value::Qty(q), n, "/") => {
            if n.as_f64() == 0.0 {
                return Err(zero_div(line));
            }
            Ok(with(q, q.value / n.as_f64()))
        }
        (n, Value::Qty(q), "/") => {
            if q.value == 0.0 {
                return Err(zero_div(line));
            }
            Ok(Value::make_qty(n.as_f64() / q.value, dpow(&q.dims, -1), None, 1.0))
        }
        (Value::Qty(_), Value::Qty(_), "^") => Err(err("a power must be a plain number, not a quantity with units", line)),
        (Value::Qty(q), n, "^") => {
            let n = n.as_f64();
            if n != n.trunc() {
                return Err(err("quantities with units can only be raised to whole-number powers", line)
                    .hint("use sqrt() for square roots"));
            }
            Ok(Value::make_qty(power(q.value, n, line)?, dpow(&q.dims, n as i32), None, 1.0))
        }
        (Value::Qty(q), _, "<" | "<=" | ">" | ">=") => {
            let o = same(q, b, if op.starts_with('<') { "<" } else { ">" }, line)?;
            Ok(Value::Bool(match op {
                // quantities that are == are neither < nor > (decision 302)
                "<" => q.value < o && !close(q.value, o),
                "<=" => q.value <= o || close(q.value, o),
                ">" => q.value > o && !close(q.value, o),
                _ => q.value >= o || close(q.value, o),
            }))
        }
        (_, Value::Qty(q), "<" | "<=" | ">" | ">=") => {
            // a < q runs as q > a
            let o = same(q, a, if op.starts_with('<') { ">" } else { "<" }, line)?;
            Ok(Value::Bool(match op {
                "<" => o < q.value && !close(q.value, o),
                "<=" => o <= q.value || close(q.value, o),
                ">" => o > q.value && !close(q.value, o),
                _ => o >= q.value || close(q.value, o),
            }))
        }
        _ => Err(err(format!("'{}' does not work on quantities with units", op), line)),
    }
}

/// speed to km/h
pub fn convert(v: &Value, dims: Dims, label: &str, scale: f64, line: usize) -> RtResult<Value> {
    match v {
        Value::Qty(q) => {
            if q.dims != dims {
                return Err(err(format!("cannot convert {} to {}", describe(&q.dims), describe(&dims)), line));
            }
            Ok(Value::qty(q.value, dims, Some(Rc::from(label)), scale))
        }
        other => Err(err(format!("cannot convert a {} to {}", other.type_name(), label), line)
            .hint("only quantities with units can be converted")),
    }
}

pub fn truthy(v: &Value, line: usize) -> RtResult<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(err(format!("a condition must be true or false, not {}", other.type_name()), line)
            .hint("compare it, e.g. x > 0 or x == 0")),
    }
}

/// A tensor mistake as a Nunn error.
pub fn terr(e: crate::tensor::TErr, line: usize) -> NunnError {
    let g = err(e.0, line);
    match e.1 {
        Some(h) => g.hint(h),
        None => g,
    }
}

/// An operator with a tensor on one side (tensor_op in the interpreter).
fn tensor_op(op: &str, a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    for v in [a, b] {
        if let Value::Qty(_) = v {
            return Err(err("tensors with units are not supported yet", line)
                .hint("use value() to take the plain number first"));
        }
        if !matches!(v, Value::Tensor(_) | Value::Int(_) | Value::Float(_)) {
            let e = err(format!("cannot use '{}' on a tensor and a {}", op, v.type_name()), line);
            return Err(if matches!(v, Value::List(_)) { e.hint("turn a list into a tensor with tensor([...])") } else { e });
        }
    }
    if ["<", "<=", ">", ">="].contains(&op) {
        return Err(err(format!("tensors cannot be compared with '{}'", op), line)
            .hint("compare a single value, e.g. max(t) > 1, or use =="));
    }
    let r = match (op, a, b) {
        ("·", Value::Tensor(x), Value::Tensor(y)) => crate::tensor::matmul(&x.borrow(), &y.borrow()),
        ("·", _, _) => crate::tensor::elementwise("*", a, b),
        _ => crate::tensor::elementwise(op, a, b),
    };
    r.map_err(|e| terr(e, line))
}

pub fn negate(v: &Value, line: usize) -> RtResult<Value> {
    match v {
        Value::Tensor(t) => crate::tensor::negate(&t.borrow()).map_err(|e| terr(e, line)),
        Value::Int(i) => i.checked_neg().map(Value::Int).ok_or_else(|| too_big(line)),
        Value::Float(f) => Ok(Value::Float(-f)),
        Value::Qty(q) => Ok(Value::qty(-q.value, q.dims, q.label.clone(), q.scale)),
        Value::List(l) => {
            let items: RtResult<Vec<Value>> = l.borrow().iter().map(|x| negate(x, line)).collect();
            Ok(Value::list(items?))
        }
        other => Err(err(format!("'-' needs numbers, but got {}", other.type_name()), line)),
    }
}

// ------------------------------------------------------------------ lists

/// Writes to the output, or ends the program: quietly when nobody reads any more (`| head`).
pub fn put_out(s: &str) {
    use std::io::{ErrorKind, Write};
    let mut o = std::io::stdout().lock();
    if let Err(e) = o.write_all(s.as_bytes()).and_then(|_| o.flush()) {
        if e.kind() == ErrorKind::BrokenPipe {
            std::process::exit(141); // 128 + SIGPIPE, as a shell shows it
        }
        eprintln!("Error: the output could not be written\n  Hint: is the disk full?");
        std::process::exit(1);
    }
}

pub fn check_index(len: usize, idx: &Value, line: usize) -> RtResult<usize> {
    let Value::Int(i) = idx else {
        let e = err("list positions must be whole numbers", line);
        return Err(if matches!(idx, Value::List(_)) { e.hint("to copy a part, push() the items you want in a loop") } else { e });
    };
    let n = len as i64;
    if !(-n <= *i && *i < n) {
        return Err(err(format!("position {} is outside the list (it has {} items)", i, len), line).hint(
            if n == 0 { "it is empty: look at len(...) first".to_string() }
            else { format!("positions start at 0, so the last one is {}", n - 1) }));
    }
    Ok(if *i < 0 { (*i + n) as usize } else { *i as usize })
}

pub fn index(v: &Value, idx: &Value, line: usize) -> RtResult<Value> {
    match v {
        Value::Tensor(t) => crate::tensor::index(&t.borrow(), idx).map_err(|e| terr(e, line)),
        Value::Map(m) => {
            let m = m.borrow();
            match m.get(idx) {
                Some(x) => Ok(x.clone()),
                None => Err(missing_key(&m, idx, line)),
            }
        }
        Value::List(l) => {
            let l = l.borrow();
            let i = check_index(l.len(), idx, line)?;
            Ok(l[i].clone())
        }
        Value::Text(s) => {
            // ASCII text (most programs) is indexed by byte; other text by character
            if one_byte_chars(s) {
                let i = check_index(s.len(), idx, line)?;
                return Ok(char_text(s.as_bytes()[i] as char));
            }
            if let Value::Int(k) = idx {
                if *k >= 0 {
                    if let Some(c) = s.chars().nth(*k as usize) {
                        return Ok(Value::text(c.encode_utf8(&mut [0u8; 4])));
                    }
                }
            }
            let chars: Vec<char> = s.chars().collect();
            let i = check_index(chars.len(), idx, line)?;
            Ok(Value::text(&chars[i].to_string()))
        }
        other => Err(err(format!("cannot index into a {}", other.type_name()), line)),
    }
}

pub fn set_index(v: &Value, idx: &Value, item: Value, line: usize) -> RtResult<()> {
    match v {
        Value::Tensor(t) => {
            if let Value::Tensor(x) = &item {
                if Rc::ptr_eq(t, x) {
                    let copy = item.owned();
                    return crate::tensor::set_index(&mut t.borrow_mut(), idx, &copy).map_err(|e| terr(e, line));
                }
            }
            crate::tensor::set_index(&mut t.borrow_mut(), idx, &item).map_err(|e| terr(e, line))
        }
        Value::Map(m) => {
            check_key(idx, line)?;
            map_mut(m).set(idx.clone(), item);
            Ok(())
        }
        Value::List(l) => {
            let n = l.borrow().len();
            let i = check_index(n, idx, line)?;
            list_mut(l)[i] = item;
            Ok(())
        }
        Value::Text(_) => Err(err("text cannot change in place", line)
            .hint("make a new one, e.g. with replace(), or keep a list of its characters")),
        other => Err(err(format!("cannot index into a {}", other.type_name()), line)),
    }
}

/// Separates a list, map, record, tensor or store held in some other value's items
/// from the copies that share it, so it can be changed in place.
fn unshare(v: &mut Value) {
    if v.shared() {
        *v = v.owned();
    }
}

/// obj[idx], reached to change something inside it (`obj[idx][j] = v`,
/// `push(obj[idx], v)`): obj's items are separated from any copy sharing them, and so
/// is the item, so the change is seen through obj and nowhere else. Other values
/// (tensors, whose rows are views) are indexed as usual.
pub fn index_mut(v: &Value, idx: &Value, line: usize) -> RtResult<Value> {
    let item = index(v, idx, line)?; // the same mistakes as reading it
    match v {
        Value::List(l) => {
            drop(item);
            let i = check_index(l.borrow().len(), idx, line)?;
            let mut items = list_mut(l);
            unshare(&mut items[i]);
            Ok(items[i].clone())
        }
        Value::Map(m) => {
            drop(item);
            let mut entries = map_mut(m);
            match entries.get_mut(idx) {
                Some(slot) => {
                    unshare(slot);
                    Ok(slot.clone())
                }
                None => Err(err("a key read a moment ago is missing", line)),
            }
        }
        _ => Ok(item),
    }
}

/// obj.name, reached to change something inside it: like `index_mut`.
pub fn field_mut(v: &Value, name: &str, line: usize) -> RtResult<Value> {
    let item = field(v, name, line)?;
    if let Value::Rec(r) = v {
        drop(item);
        let mut fields = fields_mut(r);
        if let Some(slot) = fields.iter_mut().find(|(k, _)| &**k == name) {
            unshare(&mut slot.1);
            return Ok(slot.1.clone());
        }
        return Err(err("a field read a moment ago is missing", line));
    }
    Ok(item)
}

thread_local! {
    /// One shared text for each ASCII character, so indexing and looping over text
    /// (what lexers do) need not make a new one each time.
    static ASCII_TEXT: Vec<Rc<str>> = (0u8..128).map(|b| Rc::from((b as char).to_string().as_str())).collect();
}

/// A one-character text.
pub fn char_text(c: char) -> Value {
    if c.is_ascii() {
        return Value::Text(ASCII_TEXT.with(|t| t[c as usize].clone()));
    }
    Value::text(c.encode_utf8(&mut [0u8; 4]))
}

/// What a for loop goes through, as a list: a list's own items are shared, not
/// copied (copy on write keeps them as they were if the loop changes the list).
pub fn items_value(v: &Value, line: usize) -> RtResult<Value> {
    match v {
        Value::List(l) => Ok(Value::List(Rc::new(RefCell::new(l.borrow().clone())))),
        _ => Ok(Value::list(items(v, line)?)),
    }
}

/// What a for loop goes through.
pub fn items(v: &Value, line: usize) -> RtResult<Vec<Value>> {
    match v {
        Value::List(l) => Ok(l.borrow().to_vec()),
        Value::Text(s) => Ok(s.chars().map(char_text).collect()),
        Value::Map(m) => Ok(m.borrow().iter().map(|(k, _)| k.clone()).collect()),
        Value::Tensor(t) => {
            let t = t.borrow();
            let n = t.shape.first().copied().unwrap_or(0);
            (0..n as i64).map(|i| crate::tensor::index(&t, &Value::Int(i)).map_err(|e| terr(e, line))).collect()
        }
        other => Err(err(format!("cannot loop over a {}", other.type_name()), line)
            .hint("loop over a list, text or range like 1..10")),
    }
}

pub fn range(a: &Value, b: &Value, line: usize) -> RtResult<Value> {
    let whole = |v: &Value| match v {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    };
    match (whole(a), whole(b)) {
        (Some(x), Some(y)) => {
            let n = (y as i128 - x as i128 + 1).max(0);
            let mut list = Vec::new();
            // checked here: a list too long for the memory must be a mistake, not a crash
            if usize::try_from(n).map_or(true, |n| list.try_reserve_exact(n).is_err()) {
                return Err(err(format!("this list would have {} items, more than the memory holds", n), line)
                    .hint("a loop over the range itself needs no list: for i in 1..n { ... }"));
            }
            list.extend((x..=y).map(Value::Int));
            Ok(Value::list(list))
        }
        _ => Err(err("ranges need whole numbers, like 1..10", line)),
    }
}

// ------------------------------------------------------------------ declared types

fn type_text(t: &str) -> String {
    t.replace(',', ", ")
}

/// The interpreter's check_type, for the types compiled programs use.
pub fn check_type(v: &Value, typ: &str, name: &str, line: usize, who: Option<String>) -> RtResult<()> {
    check_conv(v, typ, name, line, who).map(|_| ())
}

/// Whether v surely passes the check for a declared type, without the words a message
/// would need. False means: look closer (check_conv).
pub fn fits(v: &Value, typ: &str) -> bool {
    match (v, typ) {
        (Value::Int(_), "int" | "f64" | "f32") | (Value::Float(_), "f64" | "f32") | (Value::Text(_), "text")
        | (Value::Bool(_), "bool") | (Value::List(_), "list") | (Value::Map(_), "map") => true,
        (Value::Map(m), _) => map_types(typ).is_some_and(|(kt, vt)| m.borrow().iter().all(|(k, x)| fits(k, kt) && fits(x, vt))),
        (Value::List(l), _) => item_type(typ).is_some_and(|t| match (items_kind(&l.borrow()), t) {
            _ if l.borrow().is_empty() => true,
            (Items::Ints, "int" | "f64" | "f32") | (Items::Numbers, "f64" | "f32") | (Items::Texts, "text") => true,
            (Items::Ints | Items::Numbers | Items::Texts, _) => false,
            _ => l.borrow().iter().all(|x| fits(x, t)),
        }),
        (Value::Rec(r), _) => {
            &*r.name == typ && crate::types::kind_dims(typ).is_none() && !["Tensor", "Matrix", "Vector"].contains(&typ)
        }
        _ => false,
    }
}

/// The type of a list type's items: list<map<text,int>> -> map<text,int>.
pub fn item_type(typ: &str) -> Option<&str> {
    typ.strip_prefix("list<")?.strip_suffix('>')
}

/// The types of a map type's keys and values: map<text,list<int>> -> text, list<int>.
/// (A key is text or a number, so its type has no comma.)
pub fn map_types(typ: &str) -> Option<(&str, &str)> {
    let (k, v) = typ.strip_prefix("map<")?.strip_suffix('>')?.split_once(',')?;
    (!k.contains('<')).then_some((k, v))
}

thread_local! {
    /// The last long text found to have only ASCII characters. Being kept here, no other
    /// text can take its place in memory, so its address says that it is this one.
    static LAST_ASCII: RefCell<Rc<str>> = RefCell::new(Rc::from(""));
}

/// Whether every character of the text is one byte. A program going through a long text
/// by position asks for every character: the last text is remembered.
fn one_byte_chars(s: &Rc<str>) -> bool {
    if s.len() < 64 {
        return s.is_ascii();
    }
    LAST_ASCII.with(|last| {
        if Rc::ptr_eq(s, &last.borrow()) {
            return true;
        }
        let ascii = s.is_ascii();
        if ascii {
            *last.borrow_mut() = s.clone();
        }
        ascii
    })
}

/// check_type, giving back the value as it is stored when that differs: a tensor
/// declared Matrix<f32, ...> is stored as f32.
pub fn check_conv(v: &Value, typ: &str, name: &str, line: usize, who: Option<String>) -> RtResult<Option<Value>> {
    if fits(v, typ) {
        return Ok(None);
    }
    let decl = who.is_none();
    let who = who.unwrap_or_else(|| format!("'{}'", name));
    let (base, args) = crate::types::split_type(typ);
    let tensor_type = ["Tensor", "Matrix", "Vector"].contains(&base);
    if tensor_type || matches!(v, Value::Tensor(_)) {
        let Value::Tensor(t) = v else {
            return Err(err(format!("{} should be a {} but this is a {}", who, base, v.type_name()), line)
                .hint("make one with tensor([...]), zeros(...) or ones(...)"));
        };
        if !tensor_type {
            return Err(err(format!("{} should be {} but this is a tensor", who, type_text(typ)), line));
        }
        let r = crate::tensor::check_shape(&t.borrow(), base, &args);
        return match r {
            Ok(c) => Ok(c.map(crate::tensor::wrap)),
            Err((m, h)) => Err(terr((format!("{}: {}", who, m), h), line)),
        };
    }
    if let Some(want) = crate::types::kind_dims(base) {
        let got = match v {
            Value::Qty(q) => Some(q.dims),
            v if v.is_num() => Some(ZERO),
            _ => None,
        };
        if got == Some(want) {
            return Ok(None);
        }
        let what = match got {
            Some(d) => describe(&d),
            None => format!("a {}", v.type_name()),
        };
        return Err(err(format!("{} should be a {} but this is {}", who, base.to_lowercase(), what), line)
            .hint(if decl { "check the units on the right-hand side" } else { "check the units of the value" }));
    }
    if let (Value::Qty(q), "int" | "f64" | "f32") = (v, base) {
        let kind = crate::types::capitalize(&describe(&q.dims));
        return Err(err(format!("{} should be a plain {} but this is a {}", who, base, describe(&q.dims)), line)
            .hint(if decl {
                format!("declare it as let {}: {} = ...", name, kind)
            } else {
                format!("pass a plain number, or change the type to {}", kind)
            }));
    }
    let ok = match base {
        "int" => matches!(v, Value::Int(_)),
        "f64" | "f32" => v.is_num(),
        "text" => matches!(v, Value::Text(_)),
        "bool" => matches!(v, Value::Bool(_)),
        "list" => matches!(v, Value::List(_)),
        "map" => matches!(v, Value::Map(_)),
        b if b.chars().next().is_some_and(|c| c.is_uppercase()) => {
            let got = v.type_name();
            if got != b {
                return Err(err(format!("{} should be a {} but this is a {}", who, b, got), line));
            }
            true
        }
        _ => true,
    };
    if !ok {
        return Err(err(format!("{} should be {} but got {}", who, type_text(typ), v.type_name()), line));
    }
    if let (Value::List(l), "list", [item]) = (v, base, args.as_slice()) {
        for (i, x) in l.borrow().iter().enumerate() {
            check_type(x, item, &format!("{}[{}]", name, i), line, Some(format!("item {} of {}", i, who)))?;
        }
    }
    if let (Value::Map(m), "map", [kt, vt]) = (v, base, args.as_slice()) {
        for (k, x) in m.borrow().iter() {
            check_type(k, kt, name, line, Some(format!("the key {} in {}", show_inner(k), who)))?;
            check_type(x, vt, name, line, Some(format!("the value for {} in {}", show_inner(k), who)))?;
        }
    }
    Ok(None)
}

// ------------------------------------------------------------------ built-ins

/// The built-ins compiled programs can call so far.
pub const BUILTINS: &[&str] = &[
    "print", "len", "abs", "min", "max", "sum", "sqrt", "round", "floor", "ceil", "text", "int", "float", "type",
    "sin", "cos", "tan", "log", "exp", "mean", "norm", "dot", "join", "words", "lower", "upper", "value", "unit",
    "has", "keys", "values", "sizeof", "read", "exists", "split", "lines", "replace", "find", "trim",
    "char_kind", "code", "char", "args", "files", "folders", "delete", "sleep", "from_json", "bits", "from_bits", "memory_used", "power_mode", "tensor", "zeros", "ones", "eye", "reshape", "quantize", "dequantize", "transpose", "hadamard", "conv", "pool", "concat", "permute", "take",
    "relu", "softmax", "argmax", "rand", "seed", "write", "image", "gray", "resize", "crop", "flip", "pixels", "tone",
    "silence", "volume", "mix", "loudness", "samples", "chunks", "tokens", "store", "vectors", "search", "embed",
    "get", "add", "listen", "connect", "accept", "waiting", "send", "receive", "close", "threads",
    "bit_and", "bit_or", "bit_xor", "bit_not", "shift_left", "shift_right", "wrap_add", "wrap_mul", "file_sha512", "random_bytes",
    "peer", "clock", "execute", "send_bytes", "receive_bytes",
];

/// A 64-bit word for the bit built-ins (bit_and, shift_left, wrap_add, ...).
fn word(name: &str, v: &Value, line: usize) -> RtResult<i64> {
    match v {
        Value::Int(i) => Ok(*i),
        other => Err(err(format!("{}(): this needs a whole number, not a {}", name, other.type_name()), line)),
    }
}

/// A shift of 0 to 63 bits.
fn shift(name: &str, v: &Value, line: usize) -> RtResult<i64> {
    match v {
        Value::Int(i) if (0..=63).contains(i) => Ok(*i),
        Value::Int(_) => Err(err(format!("{}(): the shift must be 0 to 63", name), line).hint("a 64-bit word has bits 0 to 63")),
        other => Err(err(format!("{}(): the shift needs a whole number, not a {}", name, other.type_name()), line)),
    }
}

/// Built-ins on vector stores; None when `name` is not one of them.
fn store_builtin(name: &str, args: &[Value], line: usize) -> RtResult<Option<Value>> {
    use crate::store as S;
    let fail = |e: S::SErr| terr((format!("{}(): {}", name, e.0), e.1), line);
    let bad = || err(format!("{}() could not use those values", name), line);
    let arg = |i: usize, d: Value| args.get(i).cloned().unwrap_or(d);
    let need = |v: &Value| -> RtResult<Rc<RefCell<S::Store>>> {
        match v {
            Value::Store(st) => Ok(st.clone()),
            other => Err(fail((format!("this needs a store, not a {}", other.type_name()),
                               Some("make one with store() or vectors(\"folder/\")".into())))),
        }
    };
    Ok(Some(match name {
        "store" if args.len() <= 1 => {
            Value::Store(Rc::new(RefCell::new(S::Store::new(&arg(0, Value::Int(256))).map_err(fail)?)))
        }
        "vectors" if (1..=4).contains(&args.len()) => {
            let root = ROOT.lock().unwrap().clone();
            let root = std::path::PathBuf::from(if root.is_empty() { "." } else { &root });
            let st = S::from_folder(&root, &args[0], &arg(1, Value::Int(64)), &arg(2, Value::None),
                                    &arg(3, Value::Int(256))).map_err(fail)?;
            Value::Store(Rc::new(RefCell::new(st)))
        }
        "search" if (2..=6).contains(&args.len()) => {
            let st = need(&args[0])?;
            let st = st.borrow();
            st.search(&args[1], &arg(2, Value::Int(5)), &arg(3, Value::None), &arg(4, Value::text("hybrid")),
                      &arg(5, Value::None)).map_err(fail)?
        }
        "embed" if (1..=2).contains(&args.len()) => {
            let dim = match arg(1, Value::Int(256)) {
                Value::Int(d) if d >= 0 => d as usize,
                _ => return Err(bad()),
            };
            let x = S::embed(&args[0], dim).map_err(fail)?;
            crate::tensor::wrap(crate::tensor::Tensor::from_floats(crate::tensor::DType::F32, vec![x.len()],
                                                                   x.iter().map(|v| *v as f64).collect()))
        }
        "get" if args.len() == 2 => {
            let st = need(&args[0])?;
            let v = st.borrow().get(&args[1]).map_err(fail)?;
            v
        }
        "add" if args.len() == 4 => {
            let Value::Store(st) = &args[0] else {
                return Err(err(format!("add() needs a store, not a {}", args[0].type_name()), line)
                    .hint("make one with: var docs = store()"));
            };
            let before = st.borrow().nbytes();
            let i = st.borrow_mut().add(&args[1], &args[2], &args[3]).map_err(fail)?;
            let after = st.borrow().nbytes();
            charge(after.saturating_sub(before), line)?;
            Value::Int(i as i64)
        }
        "store" | "vectors" | "search" | "embed" | "get" | "add" => return Err(bad()),
        "len" if matches!(args, [Value::Store(_)]) => {
            let Value::Store(st) = &args[0] else { unreachable!() };
            let n = st.borrow().len();
            Value::Int(n as i64)
        }
        _ => return Ok(None),
    }))
}

/// Built-ins on tensors; None when the call is not about tensors.
fn tensor_builtin(name: &str, args: &[Value], line: usize) -> RtResult<Option<Value>> {
    use crate::tensor as T;
    let fail = |e: T::TErr| terr((format!("{}(): {}", name, e.0), e.1), line);
    let bad = || err(format!("{}() could not use those values", name), line);
    let need = |v: &Value| -> RtResult<Rc<RefCell<T::Tensor>>> {
        match v {
            Value::Tensor(t) => Ok(t.clone()),
            _ => Err(fail(("this needs a tensor; make one with tensor([...])".into(), None))),
        }
    };
    let one_tensor = match args {
        [Value::Tensor(t)] => Some(t.clone()),
        _ => None,
    };
    Ok(Some(match name {
        "sum" | "mean" | "max" | "min" | "norm" | "argmax" if one_tensor.is_some() => {
            T::reduce(name, &one_tensor.unwrap().borrow()).map_err(fail)?
        }
        "sqrt" | "exp" | "log" | "abs" | "relu" | "softmax" if one_tensor.is_some() => {
            T::apply(name, &one_tensor.unwrap().borrow()).map_err(fail)?
        }
        "relu" | "softmax" => return Err(fail((format!("{}() works on tensors", name), None))),
        "argmax" => match args {
            [Value::List(l)] => {
                let l = l.borrow();
                let mut best = 0;
                for i in 1..l.len() {
                    if let Value::Bool(true) = binop(">", &l[i], &l[best], line)? {
                        best = i;
                    }
                }
                if l.is_empty() {
                    return Err(bad());
                }
                // not-a-number counts as largest, as in max() and on tensors
                if l.iter().all(|x| x.is_num() || matches!(x, Value::Bool(_))) {
                    best = l.iter().position(|x| x.as_f64().is_nan()).unwrap_or(best);
                }
                Value::Int(best as i64)
            }
            _ => return Err(bad()),
        },
        "len" if one_tensor.is_some() => Value::Int(one_tensor.unwrap().borrow().shape.first().copied().unwrap_or(0) as i64),
        "tensor" => match args {
            [v] => T::wrap(T::from_value(v, None).map_err(fail)?),
            [v, d] => T::wrap(T::from_value(v, Some(d)).map_err(fail)?),
            _ => return Err(bad()),
        },
        "zeros" | "ones" | "eye" | "rand" => T::wrap(T::make(name, args).map_err(fail)?),
        "seed" => match args {
            [Value::Int(n)] if *n >= 0 => {
                crate::ziggurat::seed(*n as u64);
                Value::None
            }
            [_] => return Err(fail(("this needs a whole number of 0 or more".into(), Some("e.g. seed(42)".into())))),
            _ => return Err(bad()),
        },
        "reshape" | "quantize" => match args {
            [t, x] => {
                let t = need(t)?;
                let t = t.borrow();
                if name == "reshape" { T::reshape(&t, x) } else { T::quantize(&t, x) }.map_err(fail)?
            }
            [t, x, per_row] if name == "quantize" => {
                let t = need(t)?;
                let t = t.borrow();
                T::quantize_rows(&t, x, per_row).map_err(fail)?
            }
            [t] => {
                need(t)?;
                return Err(bad());
            }
            _ => return Err(bad()),
        },
        "permute" => match args {
            [t, p] => {
                let t = need(t)?;
                let t = t.borrow();
                T::permute(&t, p).map_err(fail)?
            }
            _ => return Err(bad()),
        },
        "take" => match args {
            [t, i, a] => {
                let t = need(t)?;
                let t = t.borrow();
                T::take(&t, i, a).map_err(fail)?
            }
            _ => return Err(bad()),
        },
        "concat" => match args {
            [ts, axis] => T::concat(ts, axis).map_err(fail)?,
            _ => return Err(bad()),
        },
        "conv" => match args {
            [x, w, s, p, d, g] => {
                let (x, w) = (need(x)?, need(w)?);
                let (x, w) = (x.borrow(), w.borrow());
                T::conv(&x, &w, s, p, d, g).map_err(fail)?
            }
            _ => return Err(bad()),
        },
        "pool" => match args {
            [x, kind, k, s, p] => {
                let x = need(x)?;
                let x = x.borrow();
                T::pool(&x, kind, k, s, p).map_err(fail)?
            }
            _ => return Err(bad()),
        },
        "hadamard" => match args {
            [t, n] => {
                let t = need(t)?;
                let t = t.borrow();
                T::hadamard(&t, n).map_err(fail)?
            }
            _ => return Err(bad()),
        },
        "dequantize" | "transpose" => match args {
            [t] => {
                let t = need(t)?;
                let t = t.borrow();
                if name == "dequantize" { T::dequantize(&t) } else { T::transpose(&t) }
            }
            _ => return Err(bad()),
        },
        _ => return Ok(None),
    }))
}

/// The program's folder: file paths start here, as in the interpreter.
static ROOT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

static PROGRAM_ARGS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The words after the program's name on the command line, for args().
pub fn set_args(args: Vec<String>) {
    *PROGRAM_ARGS.lock().unwrap() = args;
}

pub fn set_root(path: &str) {
    *ROOT.lock().unwrap() = path.to_string();
}

fn file_path(name: &str, p: &Value, line: usize) -> RtResult<std::path::PathBuf> {
    match p {
        Value::Text(t) => {
            let root = ROOT.lock().unwrap().clone();
            Ok(std::path::Path::new(if root.is_empty() { "." } else { &root }).join(&**t))
        }
        _ => Err(err(format!("{}(): a file path must be text, e.g. \"notes.txt\"", name), line)),
    }
}

/// The sum, with the part each addition rounds away kept apart and added at the end
/// (Neumaier), so that [1e16, 1, -1e16] gives 1.
fn exact_sum(v: &[f64]) -> f64 {
    let (mut s, mut lost) = (0.0f64, 0.0f64);
    for &x in v {
        let t = s + x;
        lost += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        s = t;
    }
    if lost.is_finite() { s + lost } else { s }
}

/// norm(): √∑x². When the squares leave f64's range they are taken of x / the largest.
pub fn root_of_squares(v: &[f64], sum: impl Fn(&[f64]) -> f64) -> f64 {
    let s = sum(&v.iter().map(|x| x * x).collect::<Vec<_>>());
    let top = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if (s.is_infinite() || s < 1e-280) && top > 0.0 && top.is_finite() {
        return top * sum(&v.iter().map(|x| (x / top) * (x / top)).collect::<Vec<_>>()).sqrt();
    }
    s.sqrt()
}

fn nums(items: &[Value], name: &str, line: usize) -> RtResult<Vec<f64>> {
    items
        .iter()
        .map(|v| if v.is_num() { Ok(v.as_f64()) } else {
            Err(err(format!("{}() could not use those values", name), line))
        })
        .collect()
}

// ------------------------------------------------------------------ sockets
//
// Local (Unix) sockets, as in the interpreter: a socket is a whole number counting up
// from 1 in each run; messages are lines (send() writes one, receive() reads one, ""
// once the other side has closed).

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
// Rust's standard library has no local sockets on Windows: these stand in so the code below
// reads the same, but none is ever made there (listen() and connect() say so)
#[cfg(windows)]
use std::net::{TcpListener as UnixListener, TcpStream as UnixStream};

enum Sock {
    Server(Listener, Vec<Stream>, Option<std::path::PathBuf>),
    Conn(Stream, Vec<u8>),
}

/// A connection: a local (Unix) socket, or TCP to the owner's own network (decision 131).
enum Stream {
    U(UnixStream),
    T(std::net::TcpStream),
}

impl Stream {
    fn set_nonblocking(&self, on: bool) -> std::io::Result<()> {
        match self {
            Stream::U(c) => c.set_nonblocking(on),
            Stream::T(c) => c.set_nonblocking(on),
        }
    }
}

impl std::io::Read for Stream {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::U(c) => c.read(b),
            Stream::T(c) => c.read(b),
        }
    }
}

impl std::io::Write for Stream {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::U(c) => c.write(b),
            Stream::T(c) => c.write(b),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::U(c) => c.flush(),
            Stream::T(c) => c.flush(),
        }
    }
}

enum Listener {
    #[cfg_attr(windows, allow(dead_code))]
    U(UnixListener),
    T(std::net::TcpListener),
}

impl Listener {
    fn set_nonblocking(&self, on: bool) -> std::io::Result<()> {
        match self {
            Listener::U(l) => l.set_nonblocking(on),
            Listener::T(l) => l.set_nonblocking(on),
        }
    }
    fn accept(&self) -> std::io::Result<Stream> {
        match self {
            // a program on this machine that asks and then never reads its answer must not
            // hold the server for ever (decision 190): see send_within()
            Listener::U(l) => l.accept().map(|(c, _)| {
                let _ = c.set_write_timeout(Some(std::time::Duration::from_secs(NET_WAIT)));
                Stream::U(c)
            }),
            Listener::T(l) => l.accept().map(|(c, _)| Stream::T(c)),
        }
    }
}

/// Seconds a net: connection waits for the other side before giving up, and an accepted
/// local one for its reader.
const NET_WAIT: u64 = 30;

/// Writes all the bytes; false when the other side has gone or, on a connection with a
/// time limit, when it has not taken them all NET_WAIT seconds after the first.
fn send_within(c: &mut Stream, bytes: &[u8]) -> bool {
    use std::io::Write;
    let limited = match c {
        Stream::U(c) => c.write_timeout(),
        Stream::T(c) => c.write_timeout(),
    }
    .map_or(false, |t| t.is_some());
    let start = std::time::Instant::now();
    let mut left = bytes;
    while !left.is_empty() {
        if limited && start.elapsed().as_secs() >= NET_WAIT {
            return false;
        }
        match c.write(left) {
            Ok(0) => return false,
            Ok(k) => left = &left[k..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

/// "net:HOST:PORT" -> (host, port) for a connection out to any machine (decision 153):
/// HOST a DNS name (letters, digits, '-' and '.') or an IPv4 address, PORT 1-65535; None
/// when p is not a net: address. The same rules as the interpreter's _net_addr.
fn net_addr(p: &str) -> Option<Result<(String, u16), String>> {
    let rest = p.strip_prefix("net:")?;
    let bad = || Some(Err(format!("{} is not a host name and port", p)));
    let (host, port) = match rest.rfind(':') {
        Some(i) => (&rest[..i], &rest[i + 1..]),
        None => return bad(),
    };
    let host = host.to_ascii_lowercase();
    let ok = (1..=253).contains(&host.len())
        && host.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'.')
        && !host.starts_with('.') && !host.starts_with('-') && !host.contains("..")
        && (1..=5).contains(&port.len()) && port.bytes().all(|c| c.is_ascii_digit()) && !port.starts_with('0');
    if !ok {
        return bad();
    }
    match port.parse::<u32>() {
        Ok(n) if n <= 65535 => Some(Ok((host, n as u16))),
        _ => bad(),
    }
}

/// "tcp:HOST:PORT" for the owner's own network (decision 131): HOST an IPv4 address on
/// this machine (127.x) or a private network (10.x, 172.16-31.x, 192.168.x), PORT
/// 1-65535. None when the text is not a tcp: address; Err(message) when it is a bad one.
fn tcp_addr(p: &str) -> Option<Result<std::net::SocketAddrV4, String>> {
    let rest = p.strip_prefix("tcp:")?;
    let bad = || Err(format!("{} is not an address on this machine or the owner's own network", p));
    let Some((host, port)) = rest.rsplit_once(':') else { return Some(bad()) };
    let parts: Vec<&str> = host.split('.').collect();
    // plain decimal only: ASCII digits, no leading zero (the C library would read "010"
    // as octal, 8), no signs or spaces; as the interpreter checks it
    let num = |x: &str, max: u32, digits: usize| -> Option<u32> {
        let b = x.as_bytes();
        if b.is_empty() || b.len() > digits || !b.iter().all(|c| c.is_ascii_digit()) || (b.len() > 1 && b[0] == b'0') {
            return None;
        }
        x.parse::<u32>().ok().filter(|v| *v <= max)
    };
    if parts.len() != 4 || parts.iter().any(|x| num(x, 255, 3).is_none()) {
        return Some(bad());
    }
    let Some(port) = num(port, 65535, 5).filter(|v| *v >= 1) else { return Some(bad()) };
    let o: Vec<u8> = parts.iter().map(|x| num(x, 255, 3).unwrap() as u8).collect();
    let ok = o[0] == 127 || o[0] == 10 || (o[0] == 172 && (16..=31).contains(&o[1])) || (o[0] == 192 && o[1] == 168);
    if !ok {
        return Some(bad());
    }
    Some(Ok(std::net::SocketAddrV4::new(std::net::Ipv4Addr::new(o[0], o[1], o[2], o[3]), port as u16)))
}

struct Sockets {
    count: i64,
    open: Vec<(i64, Sock)>,
}

static SOCKETS: std::sync::Mutex<Sockets> = std::sync::Mutex::new(Sockets { count: 0, open: Vec::new() });

#[cfg(unix)]
extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
    #[cfg(not(target_os = "macos"))]
    fn getsockopt(fd: i32, level: i32, name: i32, value: *mut u8, len: *mut u32) -> i32;
    #[cfg(target_os = "macos")]
    fn getpeereid(fd: i32, uid: *mut u32, gid: *mut u32) -> i32;
}

/// Lets a local socket hold as many unread bytes as Linux does: macOS gives 8 KB, and a
/// program that is its own reader would wait for itself after a long line.
#[cfg(unix)]
fn roomy(_socket: &impl std::os::unix::io::AsRawFd) {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn setsockopt(fd: i32, level: i32, name: i32, value: *const i32, len: u32) -> i32;
        }
        for name in [0x1001, 0x1002] {
            setsockopt(_socket.as_raw_fd(), 0xffff, name, &212992, 4); // SO_SNDBUF, SO_RCVBUF
        }
    }
}

/// Writing to a closed connection is a mistake the program sees, not a signal that ends it
/// (Windows has no such signal).
fn ignore_sigpipe() {
    #[cfg(unix)]
    unsafe {
        signal(13, 1); // SIGPIPE, SIG_IGN
    }
}

/// The user the other side of a local socket runs as, from the kernel; None when it has gone.
#[cfg(all(unix, not(target_os = "macos")))]
fn peer_uid(c: &UnixStream) -> Option<u32> {
    use std::os::unix::io::AsRawFd;
    let mut cred = [0u8; 12]; // SO_PEERCRED: pid, uid, gid
    let mut len = 12u32;
    let r = unsafe { getsockopt(c.as_raw_fd(), 1, 17, cred.as_mut_ptr(), &mut len) };
    (r == 0 && len == 12).then(|| u32::from_ne_bytes([cred[4], cred[5], cred[6], cred[7]]))
}

#[cfg(target_os = "macos")]
fn peer_uid(c: &UnixStream) -> Option<u32> {
    use std::os::unix::io::AsRawFd;
    let (mut uid, mut gid) = (0u32, 0u32);
    (unsafe { getpeereid(c.as_raw_fd(), &mut uid, &mut gid) } == 0).then_some(uid)
}

#[cfg(windows)]
fn peer_uid(_: &UnixStream) -> Option<u32> {
    None
}

/// A new, empty file next to `path` that nobody else made (create_new refuses a name
/// that exists, symbolic links included), for write() to fill and rename.
fn fresh_temp(path: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    loop {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let tmp = dir.join(format!(".{}.{}-{}-{}.tmp", name, std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed), nanos));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(_) => return Ok(tmp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

/// The 32 bytes of a key for sealed files (a list of whole numbers 0 to 255).
fn seal_key(name: &str, ext: &str, k: &Value, line: usize) -> RtResult<[u8; 32]> {
    if ["gguf", "onnx", "pth", "pt", "ppm", "pgm", "jpg", "jpeg", "gif", "bmp", "webp"].contains(&ext) {
        return Err(err(format!("{}(): a key seals text, PNG images, WAV audio and .safetensors files", name), line)
            .hint("models are signed, not sealed"));
    }
    let bad = || err(format!("{}(): a key is a list of 32 bytes (whole numbers 0 to 255)", name), line)
        .hint("make one with random_bytes(32) and keep it secret");
    let Value::List(l) = k else { return Err(bad()) };
    let items = l.borrow();
    if items.len() != 32 {
        return Err(bad());
    }
    let mut key = [0u8; 32];
    for (i, v) in items.iter().enumerate() {
        match v {
            Value::Int(b) if (0..=255).contains(b) => key[i] = *b as u8,
            _ => return Err(bad()),
        }
    }
    Ok(key)
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

/// Random bytes from the operating system.
#[cfg(windows)]
fn urandom(b: &mut [u8]) -> std::io::Result<()> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(alg: *mut u8, buf: *mut u8, len: u32, flags: u32) -> i32;
    }
    // 2: BCRYPT_USE_SYSTEM_PREFERRED_RNG; anything but 0 is a failure. At most 1 MiB is asked.
    match unsafe { BCryptGenRandom(std::ptr::null_mut(), b.as_mut_ptr(), b.len() as u32, 2) } {
        0 => Ok(()),
        e => Err(std::io::Error::other(format!("BCryptGenRandom gave {:#x}", e))),
    }
}

/// Random bytes from the operating system.
#[cfg(not(windows))]
fn urandom(b: &mut [u8]) -> std::io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(b))
}

fn is_sealed_file(path: &std::path::Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 8];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && crate::aead::is_sealed(&head)
}

/// read(path, key: k): the whole file is checked before anything of it is used, so a
/// program never sees part of a file, or a file that was changed, renamed or sealed with
/// another key.
fn read_sealed(p: &Value, path: &std::path::Path, ext: &str, key: &[u8; 32], quantize: Option<u8>, line: usize)
               -> RtResult<Value> {
    if path.is_dir() {
        return Err(err(format!("read(): {} is a folder", show(p)), line));
    }
    let data = std::fs::read(path).map_err(|e| err(format!("read() could not use those values ({})", why(&e)), line))?;
    let plain = match crate::aead::open(&file_name(path), key, &data) {
        Ok(b) => b,
        Err(crate::aead::OpenError::NotSealed) => return Err(err("read(): this file is not sealed", line)
            .hint("it was written without a key; read it without one")),
        Err(crate::aead::OpenError::UnknownCipher) => return Err(err("read(): this file is sealed with a cipher this version does not know", line)),
        Err(crate::aead::OpenError::Refused) => return Err(err("read(): this file cannot be opened with this key", line)
            .hint("the key is wrong, or the file was changed or renamed since it was sealed")),
    };
    let shown = match p { Value::Text(t) => t.to_string(), _ => show(p) };
    let fail = |e: crate::media::MErr| terr((format!("read(): {}", e.0), e.1), line);
    Ok(match ext {
        "safetensors" => crate::weights::read_from(&mut std::io::Cursor::new(&plain), plain.len() as u64, &shown, quantize)
            .map_err(fail)?,
        "wav" => Value::Audio(Rc::new(crate::media::read_wav(&plain).map_err(fail)?)),
        "png" => Value::Image(Rc::new(crate::media::read_png(&plain).map_err(fail)?)),
        _ => Value::text(&String::from_utf8_lossy(&plain)),
    })
}

/// When the program started, for clock().
pub fn start_time() -> std::time::Instant {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *START.get_or_init(std::time::Instant::now)
}

/// The longest line receive() gives at once (1 MiB); a longer one comes in pieces, so one
/// connection cannot make a program hold an endless line in memory.
const MAX_LINE: usize = 1 << 20;

fn socket_builtin(name: &str, args: &[Value], line: usize) -> RtResult<Option<Value>> {
    use std::io::Read;
    if !matches!(name, "listen" | "connect" | "accept" | "waiting" | "send" | "receive" | "close" | "peer"
                       | "send_bytes" | "receive_bytes") {
        return Ok(None);
    }
    let fail = |msg: String, hint: Option<&str>| {
        let e = err(format!("{}(): {}", name, msg), line);
        match hint {
            Some(h) => e.hint(h),
            None => e,
        }
    };
    let bad = || err(format!("{}() could not use those values", name), line);
    let want = if matches!(name, "send" | "send_bytes" | "receive_bytes") { 2 } else { 1 };
    if args.len() != want {
        return Err(bad());
    }
    let mut st = SOCKETS.lock().unwrap();
    let add = |st: &mut Sockets, s: Sock| {
        st.count += 1;
        let n = st.count;
        st.open.push((n, s));
        Value::Int(n)
    };
    if name == "listen" || name == "connect" {
        let p = show(&args[0]);
        if let (Value::Text(t), "connect") = (&args[0], name) {
            if let Some(hp) = net_addr(t) {
                // out to any machine (decision 153: the Data Gate's way to the internet)
                ignore_sigpipe();
                let (host, port) = hp.map_err(|m| fail(m, Some("use net:HOST:PORT, e.g. net:example.org:443")))?;
                use std::net::ToSocketAddrs;
                let addrs: Vec<std::net::SocketAddr> = (host.as_str(), port).to_socket_addrs().map(|a| a.collect()).unwrap_or_default();
                for a in addrs {
                    if let Ok(c) = std::net::TcpStream::connect_timeout(&a, std::time::Duration::from_secs(10)) {
                        let _ = c.set_read_timeout(Some(std::time::Duration::from_secs(NET_WAIT)));
                        let _ = c.set_write_timeout(Some(std::time::Duration::from_secs(NET_WAIT)));
                        return Ok(Some(add(&mut st, Sock::Conn(Stream::T(c), Vec::new()))));
                    }
                }
                // a net: address that does not answer is no mistake of the program's: 0
                return Ok(Some(Value::Int(0)));
            }
        }
        if let Value::Text(t) = &args[0] {
            if let Some(a) = tcp_addr(t) {
                ignore_sigpipe();
                let a = match a {
                    Ok(a) => a,
                    Err(m) => return Err(fail(m, Some("use tcp:HOST:PORT with HOST 127.x, 10.x, 172.16-31.x or 192.168.x"))),
                };
                if name == "listen" {
                    // (std's TcpListener sets SO_REUSEADDR, as the interpreter does)
                    return match std::net::TcpListener::bind(a) {
                        Ok(l) => Ok(Some(add(&mut st, Sock::Server(Listener::T(l), Vec::new(), None)))),
                        Err(_) => Err(fail(format!("could not listen at {}", p),
                                           Some("the address must be this machine's and the port free"))),
                    };
                }
                return match std::net::TcpStream::connect_timeout(&std::net::SocketAddr::V4(a), std::time::Duration::from_secs(10)) {
                    Ok(c) => Ok(Some(add(&mut st, Sock::Conn(Stream::T(c), Vec::new())))),
                    Err(_) => Err(fail(format!("nothing is listening at {}", p), Some("start the server with listen() first"))),
                };
            }
        }
        let path = file_path(name, &args[0], line)?;
        #[cfg(windows)]
        let _ = path;
        #[cfg(windows)]
        return Err(fail(format!("local sockets such as {} are not in Nunn for Windows yet", p),
                        Some("use an address on this machine, e.g. tcp:127.0.0.1:5000")));
        #[cfg(unix)]
        return if name == "listen" {
            use std::os::unix::fs::FileTypeExt;
            ignore_sigpipe();
            if let Ok(m) = std::fs::symlink_metadata(&path) {
                if m.file_type().is_socket() {
                    let _ = std::fs::remove_file(&path); // left over from an earlier run
                }
            }
            match UnixListener::bind(&path) {
                Ok(l) => {
                    roomy(&l); // the connections it accepts take it over
                    Ok(Some(add(&mut st, Sock::Server(Listener::U(l), Vec::new(), Some(path.clone())))))
                }
                Err(_) => Err(fail(format!("could not listen at {}", p),
                                   Some("the folder must exist and the path be shorter than 108 bytes"))),
            }
        } else {
            ignore_sigpipe();
            match UnixStream::connect(&path) {
                Ok(c) => {
                    roomy(&c);
                    Ok(Some(add(&mut st, Sock::Conn(Stream::U(c), Vec::new()))))
                }
                Err(_) => Err(fail(format!("nothing is listening at {}", p), Some("start the server with listen() first"))),
            }
        };
    }
    let n = match &args[0] {
        Value::Int(n) => *n,
        other => return Err(fail(format!("this needs a whole number, not a {}", other.type_name()), None)),
    };
    let at = st.open.iter().position(|(k, _)| *k == n);
    let kind_ok = |s: &Sock| match name {
        "accept" => matches!(s, Sock::Server(..)),
        "send" | "receive" | "peer" | "send_bytes" | "receive_bytes" => matches!(s, Sock::Conn(..)),
        _ => true,
    };
    let at = match at {
        Some(i) if kind_ok(&st.open[i].1) => i,
        _ => {
            return Err(match name {
                "accept" => fail(format!("{} is not a server", n), Some("use the number listen() gave")),
                "send" | "receive" | "peer" | "send_bytes" | "receive_bytes" => fail(format!("{} is not an open connection", n),
                                           Some("use the number connect() or accept() gave")),
                _ => fail(format!("{} is not open", n), Some("it may be closed already")),
            })
        }
    };
    match name {
        "peer" => {
            // the user the other side runs as
            let Sock::Conn(c, _) = &st.open[at].1 else { unreachable!() };
            let Stream::U(c) = c else {
                return Ok(Some(Value::Int(-1))); // another machine: no uid (pool.nn authenticates by key)
            };
            match peer_uid(c) {
                Some(uid) => Ok(Some(Value::Int(uid as i64))),
                None => Err(fail("the other side has gone".into(), Some("ask peer() right after accept()"))),
            }
        }
        "close" => {
            if let (_, Sock::Server(_, _, Some(path))) = st.open.remove(at) {
                let _ = std::fs::remove_file(path); // closing a server removes its socket file
            }
            Ok(Some(Value::None))
        }
        "waiting" if matches!(st.open[at].1, Sock::Conn(..)) => {
            // a whole line (or the end) has arrived, so receive() would not wait
            let Sock::Conn(c, buf) = &mut st.open[at].1 else { unreachable!() };
            if buf.contains(&b'\n') || buf.len() >= MAX_LINE {
                return Ok(Some(Value::Bool(true)));
            }
            let _ = c.set_nonblocking(true);
            let mut chunk = vec![0u8; 65536];
            let ready = loop {
                match c.read(&mut chunk) {
                    Ok(0) => break true,
                    Ok(k) => {
                        buf.extend_from_slice(&chunk[..k]);
                        if chunk[..k].contains(&b'\n') || buf.len() >= MAX_LINE {
                            break true;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break false,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => break false,
                    Err(_) => break true,
                }
            };
            let _ = c.set_nonblocking(false);
            Ok(Some(Value::Bool(ready)))
        }
        "accept" | "waiting" => {
            let Sock::Server(l, queue, _) = &mut st.open[at].1 else { unreachable!() };
            if name == "waiting" {
                if !queue.is_empty() {
                    return Ok(Some(Value::Bool(true)));
                }
                let _ = l.set_nonblocking(true);
                let got = l.accept();
                let _ = l.set_nonblocking(false);
                return Ok(Some(Value::Bool(match got {
                    Ok(c) => {
                        let _ = c.set_nonblocking(false);
                        queue.push(c);
                        true
                    }
                    Err(_) => false,
                })));
            }
            let c = if !queue.is_empty() {
                queue.remove(0)
            } else {
                loop {
                    match l.accept() {
                        Ok(c) => break c,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(err(format!("accept() could not use those values ({})", why(&e)), line)),
                    }
                }
            };
            let _ = c.set_nonblocking(false);
            Ok(Some(add(&mut st, Sock::Conn(c, Vec::new()))))
        }
        "send" => {
            let t = match &args[1] {
                Value::Text(t) => t.clone(),
                other => return Err(fail(format!("this needs text, not a {}", other.type_name()), None)),
            };
            if t.contains('\n') {
                return Err(fail("a line cannot hold a newline".into(), Some("send each line on its own")));
            }
            let Sock::Conn(c, _) = &mut st.open[at].1 else { unreachable!() };
            let mut bytes = t.as_bytes().to_vec();
            bytes.push(b'\n');
            // false when the other side has gone: a program serving others must not be
            // stopped by one that hangs up
            Ok(Some(Value::Bool(send_within(c, &bytes))))
        }
        "send_bytes" => {
            // the bytes as they are, no newline added; false when the other side has gone
            let bytes: Option<Vec<u8>> = match &args[1] {
                Value::List(l) => l.borrow().iter().map(|v| match v {
                    Value::Int(x) if (0..=255).contains(x) => Some(*x as u8),
                    _ => None,
                }).collect(),
                _ => None,
            };
            let Some(bytes) = bytes else {
                return Err(fail("this needs a list of bytes (whole numbers 0 to 255)".into(), None));
            };
            let Sock::Conn(c, _) = &mut st.open[at].1 else { unreachable!() };
            Ok(Some(Value::Bool(send_within(c, &bytes))))
        }
        "receive_bytes" => {
            // up to n bytes as they come, at least one; [] once the other side has closed
            // (or a net: connection has been silent NET_WAIT seconds)
            let most = match &args[1] {
                Value::Int(k) if (1..=MAX_LINE as i64).contains(k) => *k as usize,
                _ => return Err(fail("this needs a whole number of bytes from 1 to 1048576".into(), None)),
            };
            let Sock::Conn(c, buf) = &mut st.open[at].1 else { unreachable!() };
            let got: Vec<u8> = if !buf.is_empty() {
                let k = most.min(buf.len());
                let rest = buf.split_off(k);
                std::mem::replace(buf, rest)
            } else {
                let mut chunk = vec![0u8; most];
                let k = loop {
                    match c.read(&mut chunk) {
                        Ok(k) => break k,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break 0,
                    }
                };
                chunk.truncate(k);
                chunk
            };
            Ok(Some(Value::list(got.into_iter().map(|x| Value::Int(x as i64)).collect())))
        }
        _ => {
            // receive
            let Sock::Conn(c, buf) = &mut st.open[at].1 else { unreachable!() };
            let mut chunk = vec![0u8; 65536];
            loop {
                if let Some(i) = buf.iter().position(|b| *b == b'\n') {
                    let rest = buf.split_off(i + 1);
                    let line_bytes = std::mem::replace(buf, rest);
                    let s = String::from_utf8_lossy(&line_bytes[..i]).to_string();
                    return Ok(Some(Value::text(&s)));
                }
                if buf.len() >= MAX_LINE {
                    // a longer line is given in pieces of MAX_LINE bytes
                    let rest = buf.split_off(MAX_LINE);
                    let line_bytes = std::mem::replace(buf, rest);
                    return Ok(Some(Value::text(&String::from_utf8_lossy(&line_bytes))));
                }
                let got = match c.read(&mut chunk) {
                    Ok(k) => k,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => 0,
                };
                if got == 0 {
                    let s = String::from_utf8_lossy(buf).to_string();
                    buf.clear();
                    return Ok(Some(Value::text(&s)));
                }
                buf.extend_from_slice(&chunk[..got]);
            }
        }
    }
}

/// What a built-in's values may be, in Nunn's words and the same in the interpreter
/// (nunn.py, check_values; decision 230): a boolean is never a number.
fn check_values(name: &str, args: &[Value], line: usize) -> RtResult<()> {
    let fail = |msg: String, hint: Option<&str>| {
        let e = err(format!("{}(): {}", name, msg), line);
        Err(match hint {
            Some(h) => e.hint(h),
            None => e,
        })
    };
    let Some(v) = args.first() else { return Ok(()) };
    let one = args.len() == 1;
    let tensor = matches!(v, Value::Tensor(_));
    match name {
        "abs" | "sqrt" | "floor" | "ceil" | "round" | "sin" | "cos" | "tan" | "log" | "exp" => {
            let quantity = matches!(v, Value::Qty(_));
            if v.is_num() || quantity && matches!(name, "abs" | "sqrt")
                || tensor && matches!(name, "abs" | "sqrt" | "log" | "exp") {
                return Ok(());
            }
            fail(format!("this needs a number, not a {}", v.type_name()),
                 if quantity { Some("take the plain number with value(...)") } else { None })
        }
        "keys" | "values" if one && !matches!(v, Value::Map(_)) => {
            fail(format!("this needs a map, not a {}", v.type_name()), None)
        }
        "len" if one && !tensor && !matches!(v, Value::List(_) | Value::Map(_) | Value::Text(_) | Value::Store(_)) => {
            fail(format!("this needs a list, a map or text, not a {}", v.type_name()), None)
        }
        "int" | "float" if one && !v.is_num() && !matches!(v, Value::Bool(_) | Value::Text(_)) => {
            fail(format!("this needs a number or text, not a {}", v.type_name()), None)
        }
        "sum" | "mean" | "norm" | "argmax" if one && !tensor => {
            let Value::List(l) = v else {
                return fail(format!("this needs a list of numbers, not a {}", v.type_name()), None);
            };
            let l = l.borrow();
            let quantities = matches!(name, "sum" | "mean");
            for (i, x) in l.iter().enumerate() {
                if !x.is_num() && !(quantities && matches!(x, Value::Qty(_))) {
                    return fail(format!("item {} of the list is a {}, not a number", i, x.type_name()), None);
                }
            }
            if l.is_empty() && matches!(name, "mean" | "argmax") {
                return fail("the list is empty".into(), None);
            }
            Ok(())
        }
        "min" | "max" if !(one && tensor) => {
            let list;
            let items: &[Value] = match v {
                Value::List(l) if one => {
                    list = l.borrow();
                    &list
                }
                Value::Text(t) if one => return if t.is_empty() { fail("the text is empty".into(), None) } else { Ok(()) },
                _ if one => {
                    return fail(format!("this needs a list, or two values or more, not a {}", v.type_name()), None)
                }
                _ => args,
            };
            let Some(first) = items.first() else { return fail("the list is empty".into(), None) };
            for x in items {
                let text = matches!(x, Value::Text(_));
                if !(x.is_num() || text || matches!(x, Value::Qty(_))) {
                    return fail(format!("this needs numbers or text, not a {}", x.type_name()), None);
                }
                if text != matches!(first, Value::Text(_)) {
                    return fail(format!("cannot compare {} and {}", first.type_name(), x.type_name()), None);
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub fn call_builtin(name: &str, args: &[Value], line: usize, out: &mut String) -> RtResult<Value> {
    // the ones programs call most, before asking tensors, stores, sockets and media
    match (name, args) {
        ("len", [Value::List(l)]) => return Ok(Value::Int(l.borrow().len() as i64)),
        ("len", [Value::Text(s)]) if one_byte_chars(s) => return Ok(Value::Int(s.len() as i64)),
        ("has", [Value::Map(m), k]) => return Ok(Value::Bool(m.borrow().contains(k))),
        ("text", [Value::Text(_)]) => return Ok(args[0].clone()),
        ("text", [Value::Int(i)]) => return Ok(Value::text(&i.to_string())),
        _ => {}
    }
    match (name, args) {
        ("index_mut", [obj, idx]) => return index_mut(obj, idx, line),
        ("field_mut", [obj, Value::Text(f)]) => return field_mut(obj, f, line),
        _ => {}
    }
    check_values(name, args, line)?;
    if let Some(v) = tensor_builtin(name, args, line)? {
        return Ok(v);
    }
    if let Some(v) = store_builtin(name, args, line)? {
        return Ok(v);
    }
    if let Some(v) = socket_builtin(name, args, line)? {
        return Ok(v);
    }
    if let Some(r) = crate::media::builtin(name, args) {
        return r.map_err(|e| {
            // media mistakes are shown as "name(): ...", like the interpreter's
            if e.0 == format!("{}() could not use those values", name) {
                terr(e, line)
            } else {
                terr((format!("{}(): {}", name, e.0), e.1), line)
            }
        });
    }
    let bad = || err(format!("{}() could not use those values", name), line);
    let one = || -> RtResult<&Value> { if args.len() == 1 { Ok(&args[0]) } else { Err(bad()) } };
    let float = |f: f64| Value::Float(f);
    Ok(match name {
        "print" => {
            out.push_str(&args.iter().map(show).collect::<Vec<_>>().join(" "));
            out.push('\n');
            Value::None
        }
        "len" => match one()? {
            Value::List(l) => Value::Int(l.borrow().len() as i64),
            Value::Map(m) => Value::Int(m.borrow().len() as i64),
            Value::Text(s) => Value::Int(s.chars().count() as i64),
            _ => return Err(bad()),
        },
        "abs" => match one()? {
            Value::Qty(q) => Value::qty(q.value.abs(), q.dims, q.label.clone(), q.scale),
            Value::Int(i) => Value::Int(i.checked_abs().ok_or_else(|| too_big(line))?),
            Value::Float(f) => float(f.abs()),
            _ => return Err(bad()),
        },
        "min" | "max" => {
            let items: Vec<Value> = match args {
                [Value::List(l)] => l.borrow().to_vec(),
                // one text: its characters, as in Python
                [Value::Text(t)] => t.chars().map(|c| Value::text(&c.to_string())).collect(),
                _ => args.to_vec(),
            };
            if items.is_empty() {
                return Err(bad());
            }
            let mut best = items[0].clone();
            // not-a-number anywhere gives not-a-number, as on tensors
            if let (true, Some(x)) = (items.iter().all(|x| x.is_num()), items.iter().find(|x| matches!(x, Value::Float(f) if f.is_nan()))) {
                return Ok(x.clone());
            }
            for x in &items[1..] {
                // texts are ordered by Unicode code point (Rust's str order is the same)
                if let (Value::Text(a), Value::Text(b)) = (x, &best) {
                    if (name == "min" && a < b) || (name == "max" && a > b) {
                        best = x.clone();
                    }
                    continue;
                }
                let quantities = matches!(x, Value::Qty(_)) || matches!(best, Value::Qty(_));
                if !quantities && (!x.is_num() || !best.is_num()) {
                    return Err(bad());
                }
                let better = binop(if name == "min" { "<" } else { ">" }, x, &best, line).map_err(|e| prefixed(name, e))?;
                if better == Value::Bool(true) {
                    best = x.clone();
                }
            }
            best
        }
        "sum" => match one()? {
            Value::List(l) => {
                let l = l.borrow();
                if l.iter().any(|x| matches!(x, Value::Float(_))) && l.iter().all(|x| x.is_num()) {
                    return Ok(float(exact_sum(&l.iter().map(|x| x.as_f64()).collect::<Vec<_>>())));
                }
                let mut t = Value::Int(0);
                for x in l.iter() {
                    if !x.is_num() && !matches!(x, Value::Qty(_)) {
                        return Err(bad());
                    }
                    t = binop("+", &t, x, line).map_err(|e| prefixed(name, e))?;
                }
                t
            }
            _ => return Err(bad()),
        },
        "has" => match args {
            [Value::Map(m), k] => Value::Bool(m.borrow().contains(k)),
            [Value::List(l), k] => Value::Bool(l.borrow().iter().any(|x| x == k)),
            [Value::Text(t), Value::Text(k)] => Value::Bool(t.contains(&**k)),
            _ => return Err(bad()),
        },
        "keys" => match one()? {
            Value::Map(m) => Value::list(m.borrow().iter().map(|(k, _)| k.clone()).collect()),
            _ => return Err(bad()),
        },
        "values" => match one()? {
            Value::Map(m) => Value::list(m.borrow().iter().map(|(_, v)| v.clone()).collect()),
            _ => return Err(bad()),
        },
        "exists" => {
            let path = file_path(name, one()?, line)?;
            // "x/" and "x/." are there only when x is a folder, which Windows does not check
            let folder = cfg!(windows) && ["/", "/.", "\\", "\\."].iter().any(|end| show(&args[0]).ends_with(end));
            Value::Bool(if folder { path.is_dir() } else { path.exists() })
        }
        "files" | "folders" => {
            let p = one()?;
            let path = file_path(name, p, line)?;
            if !path.is_dir() {
                return Err(err(format!("{}(): folder not found: {}", name, show(p)), line)
                    .hint("paths start from the program's folder"));
            }
            let want_files = name == "files";
            let mut names: Vec<String> = std::fs::read_dir(&path)
                .map_err(|e| err(format!("{}() could not use those values ({})", name, why(&e)), line))?
                .filter_map(|e| e.ok())
                // symbolic links are left out, so a program walking a folder is never led
                // outside it (tests/attack/fuzz_service.py)
                .filter(|e| match e.file_type() {
                    Ok(t) => if want_files { t.is_file() } else { t.is_dir() },
                    Err(_) => false,
                })
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            names.sort();
            Value::list(names.iter().map(|n| Value::text(n)).collect())
        }
        "delete" => {
            let p = one()?;
            let path = file_path(name, p, line)?;
            if path.is_dir() {
                return Err(err(format!("delete(): {} is a folder", show(p)), line)
                    .hint("delete() removes files, not folders"));
            }
            if !path.exists() {
                return Err(err(format!("delete(): file not found: {}", show(p)), line)
                    .hint("paths start from the program's folder"));
            }
            std::fs::remove_file(&path)
                .map_err(|e| err(format!("delete() could not use those values ({})", why(&e)), line))?;
            Value::None
        }
        "bits" => match one()? {
            Value::Float(f) => Value::Int(f.to_bits() as i64),
            Value::Int(i) => Value::Int((*i as f64).to_bits() as i64),
            other => return Err(err(format!("bits(): this needs a number, not a {}", other.type_name()), line)),
        },
        "from_bits" => match one()? {
            Value::Int(i) => Value::Float(f64::from_bits(*i as u64)),
            other => return Err(err(format!("from_bits(): this needs a whole number, not a {}", other.type_name()), line)),
        },
        "from_json" => match one()? {
            Value::Text(t) => match crate::json::parse(t) {
                Some(v) => v,
                None => return Err(err(format!("from_json(): {}", crate::json::BAD), line).hint(crate::json::BAD_HINT)),
            },
            other => return Err(err(format!("from_json(): this needs text, not a {}", other.type_name()), line)),
        },
        "bit_and" | "bit_or" | "bit_xor" | "shift_left" | "shift_right" | "wrap_add" | "wrap_mul" => match args {
            [a, b] => {
                let a = word(name, a, line)?;
                let b = if name.starts_with("shift") { shift(name, b, line)? } else { word(name, b, line)? };
                Value::Int(bit_op(name, a, b, line)?)
            }
            _ => return Err(bad()),
        },
        "bit_not" => Value::Int(!word(name, one()?, line)?),
        "file_sha512" => {
            let p = one()?;
            let path = file_path(name, p, line)?;
            if !path.is_file() {
                return Err(err(format!("file_sha512(): file not found: {}", show(p)), line)
                    .hint("paths start from the program's folder"));
            }
            let digest = std::fs::File::open(&path)
                .and_then(|mut f| crate::sha512::of_reader(&mut f))
                .map_err(|e| err(format!("file_sha512() could not use those values ({})", why(&e)), line))?;
            Value::text(&digest.iter().map(|b| format!("{:02x}", b)).collect::<String>())
        }
        "execute" => {
            // execute(argv) or execute(argv, input): runs a program (no shell, no PATH
            // search) and gives [exit status, its output (standard output, then standard
            // error, each cut at 1 MiB)]; a signal is 128 + its number (decision 115)
            let usage = || err(if cfg!(windows) {
                "execute(): this needs a list of text starting with an absolute program path, e.g. execute([\"C:/Windows/System32/where.exe\", \"cmd\"])"
            } else {
                "execute(): this needs a list of text starting with an absolute program path, e.g. execute([\"/bin/ls\", \"/home\"])"
            }, line);
            if args.is_empty() || args.len() > 2 {
                return Err(bad());
            }
            let argv: Vec<String> = match &args[0] {
                Value::List(l) if !l.borrow().is_empty() && l.borrow().iter().all(|x| matches!(x, Value::Text(_))) => {
                    l.borrow().iter().map(show).collect()
                }
                _ => return Err(usage()),
            };
            if !std::path::Path::new(&argv[0]).is_absolute() || argv.iter().any(|a| a.contains('\0')) {
                return Err(usage());
            }
            let input = match args.get(1) {
                None => String::new(),
                Some(Value::Text(t)) => t.to_string(),
                Some(other) => return Err(err(format!("execute(): the input is text, not a {}", other.type_name()), line)),
            };
            use std::io::Write;
            use std::process::{Command, Stdio};
            // a missing program is an error on every machine; some emulators (qemu-user)
            // hide the failed start from Rust, so the file is checked first
            if std::fs::metadata(&argv[0]).is_err() {
                return Err(err(format!("execute(): could not start {}", argv[0]), line));
            }
            // (Windows' cmd.exe would take the /c of C:/Windows/System32/cmd.exe for an option)
            let program = if cfg!(windows) { argv[0].replace('/', "\\") } else { argv[0].clone() };
            let mut child = Command::new(program).args(&argv[1..])
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
                .spawn()
                .map_err(|_| err(format!("execute(): could not start {}", argv[0]), line))?;
            let mut stdin = child.stdin.take().unwrap();
            let feeder = std::thread::spawn(move || { let _ = stdin.write_all(input.as_bytes()); });
            let o = child.wait_with_output()
                .map_err(|e| err(format!("execute() could not use those values ({})", why(&e)), line))?;
            let _ = feeder.join();
            const CAP: usize = 1 << 20;
            let mut bytes = o.stdout[..o.stdout.len().min(CAP)].to_vec();
            bytes.extend_from_slice(&o.stderr[..o.stderr.len().min(CAP)]);
            let status = match o.status.code() {
                Some(c) => c as i64,
                #[cfg(unix)]
                None => 128 + std::os::unix::process::ExitStatusExt::signal(&o.status).unwrap_or(0) as i64,
                #[cfg(windows)]
                None => 128, // never: a Windows program always ends with a code
            };
            Value::list(vec![Value::Int(status), Value::text(&String::from_utf8_lossy(&bytes))])
        }
        "random_bytes" => match one()? {
            Value::Int(n) if (0..=1 << 20).contains(n) => {
                let mut b = vec![0u8; *n as usize];
                urandom(&mut b)
                    .map_err(|e| err(format!("random_bytes() could not use those values ({})", why(&e)), line))?;
                Value::list(b.into_iter().map(|x| Value::Int(x as i64)).collect())
            }
            Value::Int(_) => return Err(err("random_bytes(): this needs 0 to 1048576 bytes", line)),
            other => return Err(err(format!("random_bytes(): this needs a whole number, not a {}", other.type_name()), line)),
        },
        "threads" => match args {
            [] => Value::Int(crate::tensor::threads() as i64),
            [Value::Int(n)] if *n >= 1 => {
                crate::tensor::set_threads(*n as usize);
                Value::Int(*n)
            }
            [Value::Int(_)] => return Err(err("threads(): this needs a whole number of 1 or more", line)),
            [other] => return Err(err(format!("threads(): this needs a whole number, not a {}", other.type_name()), line)),
            _ => return Err(bad()),
        },
        "clock" => {
            if !args.is_empty() {
                return Err(bad());
            }
            Value::qty(start_time().elapsed().as_secs_f64(), crate::types::TIME, Some(Rc::from("s")), 1.0)
        }
        "sleep" => match one()? {
            Value::Qty(q) if q.dims == crate::types::TIME => {
                std::thread::sleep(std::time::Duration::from_secs_f64(q.value.max(0.0)));
                Value::None
            }
            _ => return Err(err("sleep(): this needs a time, e.g. sleep(200 ms)", line)),
        },
        "write" => {
            // write(path, value) or write(path, value, key: k), which seals the file
            let (p, v, key) = match args {
                [p, v] | [p, v, Value::None] => (p, v, None),
                [p, v, k] => (p, v, Some(k)),
                _ => return Err(bad()),
            };
            let path = file_path(name, p, line)?;
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            let key = match key {
                Some(k) => Some(seal_key(name, &ext, k, line)?),
                None => None,
            };
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if path.is_dir() {
                return Err(err(format!("write(): {} is a folder", show(p)), line));
            }
            if show(p).contains('\0') {
                return Err(err("write(): a file's name cannot hold char(0)", line));
            }
            if path.symlink_metadata().is_ok_and(|m| !m.is_file() && !m.is_symlink()) {
                // the new file would take its place
                return Err(err(format!("write(): {} is a device or socket, not a file", show(p)), line));
            }
            let fail = |e: crate::media::MErr| terr((format!("write(): {}", e.0), e.1), line);
            // the file's bytes are made in memory, so a sealed file's plain bytes never
            // reach the disk
            let mut data = if ext == "safetensors" {
                crate::weights::to_bytes(v).map_err(fail)?
            } else {
                match crate::media::media_bytes(&ext, v) {
                    Some(r) => r.map_err(fail)?,
                    None => match v {
                        Value::Text(t) => t.as_bytes().to_vec(),
                        _ => return Err(fail(("write() saves text, images or audio".into(),
                                              Some("turn other values into text first with text(value)".into())))),
                    },
                }
            };
            if let Some(key) = key {
                let mut nonce = [0u8; 12];
                urandom(&mut nonce).map_err(|e| err(format!("write() could not use those values ({})", why(&e)), line))?;
                data = crate::aead::seal(&file_name(&path), &key, &nonce, &data);
            }
            // written whole to a new file next to it, then renamed over the old one: never
            // through a symbolic link planted at the name, and readers never see half a file
            let tmp = fresh_temp(&path).map_err(|e| err(format!("write() could not use those values ({})", why(&e)), line))?;
            if let Err(e) = std::fs::write(&tmp, &data) {
                let _ = std::fs::remove_file(&tmp);
                return Err(err(format!("write(): cannot write this file ({})", why(&e)), line));
            }
            std::fs::rename(&tmp, &path).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                err(format!("write() could not use those values ({})", why(&e)), line)
            })?;
            Value::None
        }
        "read" => {
            // read(path), read(path, quantize: 8), read(path, key: k), read(path, sha512: h)
            let (args, expect) = match args {
                [p, q, k, Value::None] => (&[p.clone(), q.clone(), k.clone()][..], None),
                [p, q, k, Value::Text(h)] => match crate::sha512::from_hex(h) {
                    Some(h) => (&[p.clone(), q.clone(), k.clone()][..], Some(h)),
                    None => return Err(err("read(): sha512 must be the 128 hexadecimal digits of a SHA-512", line)
                        .hint("file_sha512(path) gives them")),
                },
                [_, _, _, _] => return Err(err("read(): sha512 must be the 128 hexadecimal digits of a SHA-512", line)
                    .hint("file_sha512(path) gives them")),
                _ => (args, None),
            };
            let (args, key) = match args {
                [p, q, Value::None] => (&[p.clone(), q.clone()][..], None),
                [p, q, k] => (&[p.clone(), q.clone()][..], Some(k)),
                _ => (args, None),
            };
            let (p, quantize) = match args {
                [p] => (p, None),
                [p, Value::None] => (p, None),
                [p, Value::Int(b @ (8 | 4 | 2))] => (p, Some(*b as u8)),
                [p, Value::Float(b)] if *b == 8.0 || *b == 4.0 || *b == 2.0 => (p, Some(*b as u8)),
                [_, _] => return Err(err("read(): quantize must be 8, 4 or 2 bits", line)
                    .hint("read(\"model.safetensors\", quantize: 8) keeps each weight in 1 byte")),
                _ => return Err(bad()),
            };
            let path = file_path(name, p, line)?;
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            let key = match key {
                Some(k) => Some(seal_key(name, &ext, k, line)?),
                None => None,
            };
            if !path.exists() {
                return Err(err(format!("read(): file not found: {}", show(p)), line)
                    .hint("paths start from the program's folder"));
            }
            if quantize.is_some() && ext != "safetensors" && ext != "gguf" {
                return Err(err("read(): quantize works only on .safetensors and .gguf files", line)
                    .hint("other files are read as they are"));
            }
            if let Some(key) = key {
                if expect.is_some() {
                    return Err(err("read(): a sealed file is checked by its key", line)
                        .hint("sha512: is for files that are not sealed"));
                }
                return read_sealed(p, &path, &ext, &key, quantize, line);
            }
            if path.is_file() && is_sealed_file(&path) {
                return Err(err("read(): this file is sealed", line)
                    .hint(format!("read it with its key: read(\"{}\", key: k)", match p { Value::Text(t) => t.to_string(), _ => show(p) })));
            }
            if ext == "safetensors" {
                let shown = match p { Value::Text(t) => t.to_string(), _ => show(p) };
                return crate::weights::read(&path, &shown, quantize, expect.as_ref()).map_err(|e| terr((format!("read(): {}", e.0), e.1), line));
            }
            if ext == "gguf" {
                let shown = match p { Value::Text(t) => t.to_string(), _ => show(p) };
                return crate::weights::read_gguf(&path, &shown, quantize, expect.as_ref()).map_err(|e| terr((format!("read(): {}", e.0), e.1), line));
            }
            if ext == "onnx" && quantize.is_none() {
                let shown = match p { Value::Text(t) => t.to_string(), _ => show(p) };
                return crate::weights::read_onnx(&path, &shown, expect.as_ref()).map_err(|e| terr((format!("read(): {}", e.0), e.1), line));
            }
            if (ext == "pth" || ext == "pt") && quantize.is_none() && path.is_file() {
                let shown = match p { Value::Text(t) => t.to_string(), _ => show(p) };
                return crate::weights::read_pth(&path, &shown, expect.as_ref()).map_err(|e| terr((format!("read(): {}", e.0), e.1), line));
            }
            if quantize.is_some() {
                return Err(err("read(): quantize works only on .safetensors and .gguf files", line)
                    .hint("other files are read as they are"));
            }
            if let Some(want) = expect {
                // the bytes are read once, hashed, and only those bytes are used
                if path.is_dir() {
                    return Err(err(format!("read(): {} is a folder", show(p)), line));
                }
                let data = std::fs::read(&path).map_err(|e| err(format!("read() could not use those values ({})", why(&e)), line))?;
                let mut h = crate::sha512::Hasher::default();
                h.update(&data);
                if h.finish() != want {
                    return Err(err(format!("read(): {}", crate::weights::NOT_CHECKED.0), line).hint(crate::weights::NOT_CHECKED.1));
                }
                let fail = |e: crate::media::MErr| terr((format!("read(): {}", e.0), e.1), line);
                return Ok(match ext.as_str() {
                    "wav" => Value::Audio(Rc::new(crate::media::read_wav(&data).map_err(fail)?)),
                    "png" => Value::Image(Rc::new(crate::media::read_png(&data).map_err(fail)?)),
                    "ppm" | "pgm" | "jpg" | "jpeg" | "gif" | "bmp" | "webp" => {
                        return Err(err("read(): sha512 works on .safetensors, .gguf, .onnx, .pth, .png, .wav and text files", line))
                    }
                    _ => Value::text(&String::from_utf8_lossy(&data)),
                });
            }
            if let Some(r) = crate::media::read_media(&path, &ext) {
                return r.map_err(|e| terr((format!("read(): {}", e.0), e.1), line));
            }
            if path.is_dir() {
                return Err(err(format!("read(): {} is a folder", show(p)), line));
            }
            // bytes that are not UTF-8 become "\u{FFFD}", as receive() and from_utf8 do, so a
            // broken file cannot stop a program that reads files it did not write
            match std::fs::read(&path) {
                Ok(b) => Value::text(&String::from_utf8_lossy(&b)),
                Err(e) => return Err(err(format!("read() could not use those values ({})", why(&e)), line)),
            }
        }
        "split" | "lines" | "replace" | "find" | "trim" => {
            let Some(Value::Text(t)) = args.first() else {
                if name == "trim" {
                    return Err(err("trim(): trim(text) removes spaces at both ends; trim(audio, start, end) cuts audio", line));
                }
                let got = args.first().map(|v| v.type_name()).unwrap_or_else(|| "nothing".into());
                return Err(err(format!("{}(): this needs text, not a {}", name, got), line));
            };
            match (name, &args[1..]) {
                ("lines", []) => Value::list(text_lines(t).iter().map(|l| Value::text(l)).collect()),
                ("trim", []) => Value::text(trim(t)),
                ("split", [Value::Text(sep)]) => {
                    if sep.is_empty() {
                        return Err(err("split(): what to split at must not be empty", line)
                            .hint("loop over the text for its characters"));
                    }
                    Value::list(t.split(&**sep).map(Value::text).collect())
                }
                ("split", []) => {
                    return Err(err("split(): this needs a text and what to split at", line)
                        .hint("split(line, \",\"); words(t) splits at spaces"));
                }
                ("split", [v]) => {
                    return Err(err(format!("split(): what to split at must be text, not a {}", v.type_name()), line)
                        .hint("words(t) splits at spaces"));
                }
                ("replace", [Value::Text(a), Value::Text(b)]) => Value::text(&t.replace(&**a, b)),
                ("find", [Value::Text(sub)]) => {
                    Value::Int(t.find(&**sub).map(|i| t[..i].chars().count() as i64).unwrap_or(-1))
                }
                ("trim", _) => {
                    return Err(err("trim(): trim(text) removes spaces at both ends; trim(audio, start, end) cuts audio", line));
                }
                _ => return Err(bad()),
            }
        }
        "char_kind" => match one()? {
            Value::Text(t) => {
                let mut cs = t.chars();
                match (cs.next(), cs.next()) {
                    (Some(c), None) => Value::text(crate::wordchars::char_kind(c)),
                    _ => {
                        return Err(err(
                            format!("char_kind(): this needs one character, not text of length {}", t.chars().count()),
                            line,
                        )
                        .hint("pick one out with text[i]"))
                    }
                }
            }
            other => return Err(err(format!("char_kind(): this needs text, not a {}", other.type_name()), line)),
        },
        "code" => match one()? {
            Value::Text(t) => {
                let mut cs = t.chars();
                match (cs.next(), cs.next()) {
                    (Some(c), None) => Value::Int(c as i64),
                    _ => {
                        return Err(err(
                            format!("code(): this needs one character, not text of length {}", t.chars().count()),
                            line,
                        )
                        .hint("pick one out with text[i]"))
                    }
                }
            }
            other => return Err(err(format!("code(): this needs text, not a {}", other.type_name()), line)),
        },
        "char" => match one()? {
            Value::Int(n) => match u32::try_from(*n).ok().and_then(char::from_u32) {
                Some(c) => Value::text(c.encode_utf8(&mut [0u8; 4])),
                None => {
                    return Err(err(format!("char(): {} is not a Unicode character", n), line)
                        .hint("use a number from 0 to 1114111"))
                }
            },
            other => return Err(err(format!("char(): this needs a whole number, not a {}", other.type_name()), line)),
        },
        "args" if args.is_empty() => {
            Value::list(PROGRAM_ARGS.lock().unwrap().iter().map(|a| Value::text(a)).collect())
        }
        "memory_used" if args.is_empty() => memory_used(),
        "power_mode" if args.is_empty() => power_mode(),
        "sizeof" => Value::qty(value_size(one()?) as f64, crate::types::DATA, Some(Rc::from("B")), 1.0),
        "value" => match one()? {
            Value::Qty(q) => amount(q),
            v => v.clone(),
        },
        "unit" => match one()? {
            Value::Qty(q) => Value::text(&unit_text(q)),
            _ => Value::text(""),
        },
        "mean" => match one()? {
            Value::List(l) => {
                if l.borrow().iter().any(|x| matches!(x, Value::Qty(_))) {
                    let total = call_builtin("sum", args, line, out).map_err(|e| renamed("mean", "sum", e))?;
                    let n = l.borrow().len() as i64;
                    return binop("/", &total, &Value::Int(n), line);
                }
                let v = nums(&l.borrow(), name, line)?;
                let l = l.borrow();
                let ints: Option<i128> = l.iter().map(|x| if let Value::Int(i) = x { Some(*i as i128) } else { None }).sum();
                float(ints.map_or_else(|| exact_sum(&v), |s| s as f64) / v.len() as f64)
            }
            _ => return Err(bad()),
        },
        "norm" => match one()? {
            Value::List(l) => float(root_of_squares(&nums(&l.borrow(), name, line)?, exact_sum)),
            _ => return Err(bad()),
        },
        "dot" => match args {
            [a, b] => binop("·", a, b, line)?,
            _ => return Err(bad()),
        },
        "sqrt" if matches!(one()?, Value::Qty(_)) => {
            let Value::Qty(q) = one()? else { unreachable!() };
            if q.dims.iter().any(|p| p % 2 != 0) {
                return Err(err(format!("sqrt(): cannot take the square root of {}", describe(&q.dims)), line)
                    .hint("every unit inside the root must have an even power, like m²"));
            }
            Value::make_qty(q.value.sqrt(), q.dims.map(|p| p.div_euclid(2)), None, 1.0)
        }
        "sqrt" | "sin" | "cos" | "tan" | "log" | "exp" => {
            let x = one()?.as_f64();
            float(match name {
                "sqrt" if x < 0.0 => return Err(err("sqrt() could not use those values (math domain error)", line)),
                "sqrt" => x.sqrt(),
                "sin" => x.sin(),
                "cos" => x.cos(),
                "tan" => x.tan(),
                "log" if x <= 0.0 => return Err(err("log() could not use those values (math domain error)", line)),
                "log" => x.ln(),
                _ => x.exp(),
            })
        }
        "floor" | "ceil" => {
            let x = one()?;
            let f = if name == "floor" { x.as_f64().floor() } else { x.as_f64().ceil() };
            match x {
                Value::Int(i) => Value::Int(*i),
                _ => return whole(f, name, line),
            }
        }
        "round" => match args {
            [x] | [x, Value::Int(0)] => match x {
                Value::Int(i) => Value::Int(*i),
                _ => return whole(round_half_even(x.as_f64()), name, line),
            },
            [_, n] if !matches!(n, Value::Int(_)) => {
                return Err(err(format!("round(): the number of decimals must be a whole number, not a {}", n.type_name()), line));
            }
            [x, Value::Int(n)] => {
                match x {
                    Value::Int(i) if *n > 0 => Value::Int(*i),
                    Value::Int(i) => Value::Int(round_int(*i, *n).ok_or_else(|| too_big(line))?),
                    _ => float(round_digits(x.as_f64(), *n)),
                }
            }
            _ => return Err(bad()),
        },
        "text" => Value::text(&show(one()?)),
        "type" => Value::text(&one()?.type_name()),
        "int" => match one()? {
            Value::Int(i) => Value::Int(*i),
            Value::Float(f) => return whole(f.trunc(), name, line),
            Value::Bool(b) => Value::Int(*b as i64),
            Value::Text(s) => {
                let t = &digits(s);
                let unsigned = t.strip_prefix(['+', '-']).unwrap_or(t);
                if unsigned.is_empty() || !unsigned.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(err(format!("int(): {} is not a whole number", show_inner(&args[0])), line));
                }
                Value::Int(t.parse().map_err(|_| too_big(line))?)
            }
            _ => return Err(bad()),
        },
        "float" => match one()? {
            v if v.is_num() => float(v.as_f64()),
            Value::Bool(b) => float(*b as i64 as f64),
            Value::Text(s) => float(digits(s).parse().map_err(|_| {
                err(format!("float(): {} is not a number", show_inner(&args[0])), line)
            })?),
            _ => return Err(bad()),
        },
        "words" => match one()? {
            Value::Text(s) => {
                Value::list(s.split(is_space).filter(|w| !w.is_empty()).map(Value::text).collect())
            }
            other => return Err(err(format!("words(): this needs text, not a {}", other.type_name()), line)),
        },
        "lower" | "upper" => match one()? {
            Value::Text(s) => Value::text(&if name == "lower" { s.to_lowercase() } else { s.to_uppercase() }),
            other => return Err(err(format!("{}(): this needs text, not a {}", name, other.type_name()), line)),
        },
        "join" => {
            let sep = match args.get(1) {
                Some(Value::Text(s)) => s.to_string(),
                None => " ".into(),
                Some(v) => {
                    return Err(match args.first() {
                        Some(Value::List(l)) if l.borrow().iter().all(|x| matches!(x, Value::Text(_))) => {
                            err(format!("join(): what goes between the items must be text, not a {}", v.type_name()), line)
                        }
                        _ => err("join(): join() needs a list of text, e.g. join([\"a\", \"b\"], \", \")", line),
                    })
                }
            };
            match args.first() {
                Some(Value::List(l)) if l.borrow().iter().all(|x| matches!(x, Value::Text(_))) => {
                    Value::text(&l.borrow().iter().map(show).collect::<Vec<_>>().join(&sep))
                }
                _ => return Err(err("join(): join() needs a list of text, e.g. join([\"a\", \"b\"], \", \")", line)),
            }
        }
        _ if BUILTINS.contains(&name) => return Err(bad()),
        _ => return Err(err(format!("{}() is not in the compiler yet", name), line)),
    })
}

/// The system's reason, without Rust's "(os error 13)".
fn why(e: &std::io::Error) -> String {
    let all = e.to_string();
    all.split(" (os error").next().unwrap_or(&all).to_string()
}

/// A mistake of the built-in `inner`, told as one of `name`.
fn renamed(name: &str, inner: &str, mut e: NunnError) -> NunnError {
    e.msg = e.msg.replacen(inner, name, 1);
    e
}

/// A built-in's unit mistakes are reported as "name(): message".
fn prefixed(name: &str, e: NunnError) -> NunnError {
    let mut e = e;
    e.msg = format!("{}(): {}", name, e.msg);
    e
}

/// Python's round(): halves go to the even neighbour.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prints_like_python() {
        assert_eq!(show(&Value::Float(12.566370614359172)), "12.56637061");
        assert_eq!(show(&Value::Float(3.0)), "3");
        assert_eq!(show(&Value::Float(1e20)), "1e+20");
        assert_eq!(show(&Value::Float(0.0001234)), "0.0001234");
        assert_eq!(show(&Value::Float(1.5e-7)), "1.5e-07");
        assert_eq!(show(&Value::list(vec![Value::Int(1), Value::text("a")])), "[1, \"a\"]");
    }

    #[test]
    fn python_arithmetic() {
        assert_eq!(binop("/", &Value::Int(6), &Value::Int(3), 1).unwrap(), Value::Int(2));
        assert_eq!(binop("%", &Value::Int(-7), &Value::Int(3), 1).unwrap(), Value::Int(2));
        assert_eq!(binop("%", &Value::Int(7), &Value::Int(-3), 1).unwrap(), Value::Int(-2));
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
    }
}

// ------------------------------------------------------------------ task regions
/// A running task's memory region: what it may use, what it has used, its power
/// mode and latency limit (call_task in the interpreter). Regions nest; every one
/// open is charged for each allocation.
struct Region {
    name: String,
    budget: Option<f64>,
    used: f64,
    power: Option<&'static str>,
    latency: Option<f64>,
    start: std::time::Instant,
}

thread_local! {
    static REGIONS: RefCell<Vec<Region>> = const { RefCell::new(Vec::new()) };
}

fn pick_unit(n: f64) -> (&'static str, f64) {
    for (u, s) in [("GB", 1e9), ("MB", 1e6), ("KB", 1e3)] {
        if n >= s {
            return (u, s);
        }
    }
    ("B", 1.0)
}

fn bytes_text(n: f64) -> String {
    let (u, s) = pick_unit(n);
    show(&Value::qty(n, crate::types::DATA, Some(Rc::from(u)), s))
}

/// Opens a task's region. `budget` and `latency` are the contract values (checked
/// here, with the contract's line), `power` its power mode.
pub fn task_enter(name: &str, budget: Option<(&Value, usize)>, latency: Option<(&Value, usize)>,
                  power: Option<&'static str>) -> RtResult<()> {
    let limit = |v: &Value, dims: crate::types::Dims| match v {
        Value::Qty(q) if q.dims == dims => Some(q.value),
        _ => None,
    };
    let budget = match budget {
        Some((v, l)) => Some(limit(v, crate::types::DATA)
            .ok_or_else(|| err("a memory limit must be a data size", l).hint("e.g. memory <= 512 KB"))?),
        None => None,
    };
    let latency = match latency {
        Some((v, l)) => Some(limit(v, crate::types::TIME)
            .ok_or_else(|| err("a latency limit must be a time", l).hint("e.g. latency < 200 ms"))?),
        None => None,
    };
    REGIONS.with(|r| r.borrow_mut().push(Region {
        name: name.to_string(),
        budget,
        used: 0.0,
        power,
        latency,
        start: std::time::Instant::now(),
    }));
    Ok(())
}

/// Closes the innermost region in one step and checks the latency limit; `line`
/// is where the task was called.
pub fn task_leave(line: usize) -> RtResult<()> {
    let Some(r) = REGIONS.with(|r| r.borrow_mut().pop()) else { return Ok(()) };
    let took = r.start.elapsed().as_secs_f64();
    match r.latency {
        Some(l) if took > l => Err(err(format!("task '{}' took {:.0} ms, over its {:.0} ms limit", r.name,
                                               took * 1000.0, l * 1000.0), line)
            .hint("make the work smaller or raise the latency limit")),
        _ => Ok(()),
    }
}

/// Counts `n` bytes against every open region (alloc in the interpreter).
pub fn charge(n: usize, line: usize) -> RtResult<()> {
    if n == 0 {
        return Ok(());
    }
    REGIONS.with(|rs| {
        for r in rs.borrow_mut().iter_mut() {
            r.used += n as f64;
            if let Some(b) = r.budget {
                if r.used > b {
                    return Err(err(format!("task '{}' went over its memory budget ({} needed, {} allowed)", r.name,
                                           bytes_text(r.used), bytes_text(b)), line)
                        .hint("raise the budget, or process the data in smaller pieces"));
                }
            }
        }
        Ok(())
    })
}

/// What an allocation of this kind costs, in the interpreter's model.
pub fn charge_size(kind: u8, v: &Value) -> usize {
    match (kind, v) {
        // a copy made when binding (own): only lists, maps and records are copied
        (CHARGE_OWNED, Value::List(_) | Value::Map(_) | Value::Rec(_) | Value::Tensor(_) | Value::Store(_)) => heap_size(v),
        (CHARGE_RESULT | CHARGE_MADE, Value::Tensor(t)) => t.borrow().nbytes(),
        (CHARGE_MADE, Value::Image(i)) => i.nbytes(),
        (CHARGE_MADE, Value::Audio(a)) => a.nbytes(),
        // a new list (range, list literal) or the result of an operator
        (CHARGE_LIST | CHARGE_RESULT, Value::List(l)) => 24 + 8 * l.borrow().len(),
        (CHARGE_RESULT, Value::Text(_)) => heap_size(v),
        _ => 0,
    }
}
/// The size of the list a..b, which a for loop goes through without building.
pub fn span_size(a: i64, b: i64) -> usize {
    24 + 8 * (b as i128 - a as i128 + 1).max(0) as usize
}
pub const CHARGE_OWNED: u8 = 1;
pub const CHARGE_LIST: u8 = 2;
pub const CHARGE_RESULT: u8 = 3;
pub const CHARGE_MADE: u8 = 4;

/// memory_used(): bytes the innermost task has used (0 B outside tasks).
pub fn memory_used() -> Value {
    let n = REGIONS.with(|r| r.borrow().last().map(|r| r.used).unwrap_or(0.0));
    Value::qty(n, crate::types::DATA, Some(Rc::from("B")), 1.0)
}

/// power_mode(): the innermost task's power mode, or "balanced".
pub fn power_mode() -> Value {
    let p = REGIONS.with(|r| r.borrow().iter().rev().find_map(|r| r.power));
    Value::text(p.unwrap_or("balanced"))
}

/// lines(): the text split at each line break ("\n", "\r\n" or "\r"); a break at the
/// very end ends the last line rather than starting an empty one.
pub fn text_lines(t: &str) -> Vec<String> {
    let flat = t.replace("\r\n", "\n").replace('\r', "\n");
    let mut out: Vec<String> = flat.split('\n').map(String::from).collect();
    if out.last().map_or(false, |l| l.is_empty()) {
        out.pop();
    }
    out
}
