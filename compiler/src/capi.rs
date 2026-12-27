//! The runtime library's C interface, for native programs (compiler/src/x86.rs).
//!
//! A run-time value is passed as a pointer to a boxed `Value` (`V`). Every pointer a
//! function returns is owned by the caller, who gives it back with `gn_v_drop`;
//! arguments are only borrowed. All printing goes through the C side
//! (runtime/nunn_rt.c), so output stays in order; mistakes are reported with the
//! C side's `gn_fail`, exactly as the interpreter prints them.

use crate::error::NunnError;
use crate::runtime::{self, Value};
use std::ffi::{c_char, CStr, CString};

pub type V = *mut Value;

extern "C" {
    fn gn_fail(line: i64, msg: *const c_char, hint: *const c_char) -> !;
    fn gn_module_file(number: i64);
    fn gn_print_text(s: *const c_char);
    fn gn_print_bytes(s: *const c_char, n: i64);
}

/// Boxes given back by gn_v_drop, reused by new(): a native program makes and drops a
/// boxed value for almost every operation on a `val` register.
static POOL: Single<Vec<V>> = Single(std::cell::UnsafeCell::new(Vec::new()));
fn new(v: Value) -> V {
    match unsafe { POOL.get().pop() } {
        Some(b) => {
            unsafe { b.write(v) };
            b
        }
        None => Box::into_raw(Box::new(v)),
    }
}

unsafe fn get<'a>(v: V) -> &'a Value {
    &*v
}

/// Hashes an address (the keys of the caches below) with one multiplication.
#[derive(Default)]
struct AddrHasher(u64);
impl std::hash::Hasher for AddrHasher {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x100000001b3);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
}
type AddrMap<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddrHasher>>;

/// State of the runtime's C interface. A native program runs on one thread, so these
/// are reached without locks (like RECORDS below).
struct Single<T>(std::cell::UnsafeCell<T>);
unsafe impl<T> Sync for Single<T> {}
impl<T> Single<T> {
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self) -> &mut T {
        &mut *self.0.get()
    }
}

/// A C string already read: it is one of the program's static strings (or its command-line
/// words), which never change or move, so each is measured and checked as UTF-8 once.
struct Known {
    addr: usize,
    text: &'static str,
    /// the same as a Nunn text, once one was needed
    value: Option<std::rc::Rc<str>>,
}
/// All of them, by address, and in front of that the last one seen in each of 1024 places.
static KNOWN: Single<Option<AddrMap<Box<Known>>>> = Single(std::cell::UnsafeCell::new(None));
static RECENT: Single<[*mut Known; 1024]> = Single(std::cell::UnsafeCell::new([std::ptr::null_mut(); 1024]));

#[inline]
unsafe fn known(s: *const c_char) -> *mut Known {
    let place = &mut RECENT.get()[(s as usize).wrapping_mul(0x9E37_79B9) >> 12 & 1023];
    if place.is_null() || (**place).addr != s as usize {
        *place = &mut **KNOWN.get().get_or_insert_with(AddrMap::default).entry(s as usize).or_insert_with(|| {
            Box::new(Known { addr: s as usize, text: CStr::from_ptr(s).to_str().unwrap_or(""), value: None })
        });
    }
    *place
}

unsafe fn text<'a>(s: *const c_char) -> &'a str {
    if s.is_null() { "" } else { (*known(s)).text }
}

/// The text of a string in the program's data section.
unsafe fn static_text(s: *const c_char) -> std::rc::Rc<str> {
    if s.is_null() {
        return std::rc::Rc::from("");
    }
    let k = &mut *known(s);
    k.value.get_or_insert_with(|| std::rc::Rc::from(k.text)).clone()
}

fn fail(e: NunnError) -> ! {
    let msg = CString::new(e.msg.replace('\0', " ")).unwrap();
    let hint = CString::new(e.hint.unwrap_or_default().replace('\0', " ")).unwrap();
    unsafe { gn_fail(e.line as i64, msg.as_ptr(), hint.as_ptr()) }
}

fn ok<T>(r: Result<T, NunnError>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => fail(e),
    }
}

fn emit(out: &str) {
    if !out.is_empty() {
        // as bytes with their length, so text holding a NUL character prints whole
        unsafe { gn_print_bytes(out.as_ptr() as *const c_char, out.len() as i64) }
    }
}

#[no_mangle]
pub extern "C" fn gn_v_int(i: i64) -> V {
    new(Value::Int(i))
}
#[no_mangle]
pub extern "C" fn gn_v_float(f: f64) -> V {
    new(Value::Float(f))
}
#[no_mangle]
pub extern "C" fn gn_v_bool(b: i64) -> V {
    new(Value::Bool(b != 0))
}
#[no_mangle]
pub extern "C" fn gn_v_none() -> V {
    new(Value::None)
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_text(s: *const c_char) -> V {
    new(Value::Text(static_text(s)))
}
/// A built-in function as a value (print, len, ...).
#[no_mangle]
pub unsafe extern "C" fn gn_v_builtin(name: *const c_char) -> V {
    let n = text(name);
    match runtime::BUILTINS.iter().find(|b| **b == n) {
        Some(b) => new(Value::Builtin(b)),
        None => new(Value::None),
    }
}

/// A shared copy (lists stay shared, as when a value is passed along).
#[no_mangle]
pub unsafe extern "C" fn gn_v_clone(v: V) -> V {
    if v.is_null() {
        return gn_v_none();
    }
    new(get(v).clone())
}
/// A copy that shares nothing (value semantics on binding).
#[no_mangle]
pub unsafe extern "C" fn gn_v_own(v: V) -> V {
    new(get(v).owned())
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_drop(v: V) {
    if !v.is_null() {
        if !matches!(*v, Value::Int(_) | Value::Float(_) | Value::Bool(_)) {
            std::ptr::drop_in_place(v);
        }
        let pool = POOL.get();
        if pool.len() < 1 << 16 {
            pool.push(v);
        } else {
            drop(Box::from_raw(v as *mut std::mem::MaybeUninit<Value>));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn gn_v_binop(op: *const c_char, a: V, b: V, line: i64) -> V {
    let first = *op as u8;
    if let Some(v) = runtime::quick_binop([first, if first == 0 { 0 } else { *op.add(1) as u8 }], get(a), get(b)) {
        return new(v);
    }
    new(ok(runtime::binop(text(op), get(a), get(b), line as usize)))
}
/// The whole-number operators a call does (BinI in ir.rs, named after the function).
macro_rules! whole_ops {
    ($($func:ident $op:expr;)*) => { $(
        #[no_mangle]
        pub extern "C" fn $func(a: i64, b: i64, line: i64) -> i64 {
            ok($op(a, b, line as usize))
        }
    )* };
}
whole_ops! {
    gn_floor_div |a, b, line| runtime::whole_div(true, a, b, line);
    gn_int_div |a, b, line| runtime::whole_div(false, a, b, line);
    gn_shift_left |a, b, line| runtime::bit_op("shift_left", a, b, line);
    gn_shift_right |a, b, line| runtime::bit_op("shift_right", a, b, line);
    gn_bit_and |a, b, line| runtime::bit_op("bit_and", a, b, line);
    gn_bit_or |a, b, line| runtime::bit_op("bit_or", a, b, line);
    gn_bit_xor |a, b, line| runtime::bit_op("bit_xor", a, b, line);
    gn_wrap_add |a, b, line| runtime::bit_op("wrap_add", a, b, line);
    gn_wrap_mul |a, b, line| runtime::bit_op("wrap_mul", a, b, line);
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_neg(a: V, line: i64) -> V {
    new(ok(runtime::negate(get(a), line as usize)))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_truthy(a: V, line: i64) -> i64 {
    ok(runtime::truthy(get(a), line as usize)) as i64
}

/// A value must match a declared type (who may be null: then it is 'name').
#[no_mangle]
pub unsafe extern "C" fn gn_v_check(v: V, typ: *const c_char, name: *const c_char, who: *const c_char, line: i64) {
    if runtime::fits(get(v), text(typ)) {
        return;
    }
    let who = (!who.is_null()).then(|| text(who).to_string());
    ok(runtime::check_type(get(v), text(typ), text(name), line as usize, who));
}

/// val -> i64 / f64 / bool, after any declared-type check.
#[no_mangle]
pub unsafe extern "C" fn gn_v_to_i64(v: V) -> i64 {
    match get(v) {
        Value::Int(i) => *i,
        Value::Bool(b) => *b as i64,
        Value::Float(f) => *f as i64,
        _ => 0,
    }
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_to_f64(v: V) -> f64 {
    get(v).as_f64()
}

#[no_mangle]
pub unsafe extern "C" fn gn_v_list(n: i64, items: *const V) -> V {
    let xs = (0..n as usize).map(|i| get(*items.add(i)).clone()).collect();
    new(Value::list(xs))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_range(a: V, b: V, line: i64) -> V {
    new(ok(runtime::range(get(a), get(b), line as usize)))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_items(v: V, line: i64) -> V {
    new(ok(runtime::items_value(get(v), line as usize)))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_len(v: V) -> i64 {
    match get(v) {
        Value::List(l) => l.borrow().len() as i64,
        _ => 0,
    }
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_index(a: V, i: V, line: i64) -> V {
    if let (Value::List(l), Value::Int(k)) = (get(a), get(i)) {
        // (a position below 0 is a very large one here)
        if let Some(x) = l.borrow().get(*k as usize) {
            return new(x.clone());
        }
    }
    new(ok(runtime::index(get(a), get(i), line as usize)))
}
/// What `f` makes of a[i], where i is a machine whole number.
#[inline]
unsafe fn at<T>(a: V, i: i64, line: i64, f: impl Fn(&Value) -> T) -> T {
    if let Value::List(l) = get(a) {
        if let Some(x) = l.borrow().get(i as usize) {
            return f(x);
        }
    }
    f(&ok(runtime::index(get(a), &Value::Int(i), line as usize)))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_at(a: V, i: i64, line: i64) -> V {
    at(a, i, line, |x| new(x.clone()))
}
/// ... an item the compiler knows to be a whole number, or true or false.
#[no_mangle]
pub unsafe extern "C" fn gn_v_at_i64(a: V, i: i64, line: i64) -> i64 {
    at(a, i, line, |x| match x {
        Value::Int(x) => *x,
        Value::Bool(b) => *b as i64,
        other => fail(NunnError::new(format!("this item should be int but is {}", other.type_name()), line as usize)),
    })
}
/// ... a number, as a decimal. Decimals come and go as their bits, so that every machine
/// passes them the same way.
#[no_mangle]
pub unsafe extern "C" fn gn_v_at_f64(a: V, i: i64, line: i64) -> i64 {
    at(a, i, line, |x| match x {
        Value::Float(_) | Value::Int(_) => x.as_f64().to_bits() as i64,
        other => fail(NunnError::new(format!("this item should be a number but is {}", other.type_name()), line as usize)),
    })
}

unsafe fn set_at(a: V, i: i64, v: Value, line: i64) {
    if let Value::List(l) = get(a) {
        if (0..l.borrow().len() as i64).contains(&i) {
            runtime::list_mut(l)[i as usize] = v;
            return;
        }
    }
    ok(runtime::set_index(get(a), &Value::Int(i), v, line as usize));
}
/// a[i] = v, both machine numbers, where no declared type can refuse v.
#[no_mangle]
pub unsafe extern "C" fn gn_v_set_i64(a: V, i: i64, v: i64, line: i64) {
    set_at(a, i, Value::Int(v), line);
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_set_f64(a: V, i: i64, bits: i64, line: i64) {
    set_at(a, i, Value::Float(f64::from_bits(bits as u64)), line);
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_push_i64(l: V, v: i64, line: i64) {
    push(get(l), Value::Int(v), line as usize);
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_push_f64(l: V, bits: i64, line: i64) {
    push(get(l), Value::Float(f64::from_bits(bits as u64)), line as usize);
}
fn push(list: &Value, v: Value, line: usize) {
    match list {
        Value::List(items) => runtime::list_mut(items).push(v),
        _ => fail(NunnError::new(format!("push() needs a list, not a {}", list.type_name()), line)),
    }
}

/// obj[idx] = value, with the declared type of the list or map (may be null).
#[no_mangle]
pub unsafe extern "C" fn gn_v_setindex(o: V, i: V, v: V, typ: *const c_char, place: *const c_char, line: i64) {
    let (obj, idx, value, line) = (get(o), get(i), get(v).clone(), line as usize);
    if let (Value::List(l), Value::Int(k)) = (obj, idx) {
        let fine = typ.is_null() || runtime::item_type(text(typ)).is_some_and(|t| runtime::fits(&value, t));
        if fine && (0..l.borrow().len() as i64).contains(k) {
            runtime::list_mut(l)[*k as usize] = value;
            return;
        }
    }
    if let (Value::Map(m), Value::Text(_) | Value::Int(_) | Value::Float(_)) = (obj, idx) {
        if typ.is_null() || runtime::map_types(text(typ)).is_some_and(|(k, v)| runtime::fits(idx, k) && runtime::fits(&value, v)) {
            runtime::map_mut(m).set(idx.clone(), value);
            return;
        }
    }
    let typ = (!typ.is_null()).then(|| crate::types::split_type(text(typ)));
    match obj {
        Value::List(l) => {
            let n = l.borrow().len();
            ok(runtime::check_index(n, idx, line));
            if let Some(("list", [t])) = typ.as_ref().map(|(b, a)| (*b, a.as_slice())) {
                let who = format!("item {} of {}", runtime::show(idx), text(place));
                ok(runtime::check_type(&value, t, "", line, Some(who)));
            }
        }
        Value::Map(_) => {
            ok(runtime::check_key(idx, line));
            if let Some(("map", args @ [_, _])) = typ.as_ref().map(|(b, a)| (*b, a.as_slice())) {
                let shown = runtime::show_inner(idx);
                ok(runtime::check_type(idx, &args[0], "", line, Some(format!("the key {} in {}", shown, text(place)))));
                ok(runtime::check_type(&value, &args[1], "", line,
                                       Some(format!("the value for {} in {}", shown, text(place)))));
            }
        }
        _ => {}
    }
    ok(runtime::set_index(obj, idx, value, line));
}

#[no_mangle]
pub unsafe extern "C" fn gn_v_push(l: V, v: V, typ: *const c_char, place: *const c_char, line: i64) {
    let (list, value, line) = (get(l), get(v).clone(), line as usize);
    let Value::List(items) = list else {
        fail(NunnError::new(format!("push() needs a list, not a {}", list.type_name()), line));
    };
    if !typ.is_null() && !runtime::item_type(text(typ)).is_some_and(|t| runtime::fits(&value, t)) {
        // only a list with its item type (list<int>) checks the item, as in vm.rs
        if let ("list", args) = crate::types::split_type(text(typ)) {
            if let [item] = args.as_slice() {
                let who = format!("the item pushed onto {}", text(place));
                ok(runtime::check_type(&value, item, "", line, Some(who)));
            }
        }
    }
    runtime::list_mut(items).push(value);
}

#[no_mangle]
pub extern "C" fn gn_v_map() -> V {
    new(Value::map(vec![]))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_checkkey(k: V, line: i64) {
    ok(runtime::check_key(get(k), line as usize));
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_remove(m: V, k: V, line: i64) {
    let (map, key, line) = (get(m), get(k), line as usize);
    let Value::Map(entries) = map else {
        fail(NunnError::new(format!("remove() needs a map, not a {}", map.type_name()), line));
    };
    let pos = entries.borrow().pos(key);
    match pos {
        Some(p) => {
            runtime::map_mut(entries).remove_at(p);
        }
        None => fail(NunnError::new(format!("{} is not in the map", runtime::show_inner(key)), line)),
    }
}

/// `to`: a unit given by its dimensions (8 numbers), label and scale.
#[no_mangle]
pub unsafe extern "C" fn gn_v_convert(v: V, dims: *const i64, label: *const c_char, scale: f64, line: i64) -> V {
    let d: crate::types::Dims = std::array::from_fn(|i| *dims.add(i) as i32);
    new(ok(runtime::convert(get(v), d, text(label), scale, line as usize)))
}
/// A quantity constant.
#[no_mangle]
pub unsafe extern "C" fn gn_v_qty(value: f64, dims: *const i64, label: *const c_char, scale: f64) -> V {
    let d: crate::types::Dims = std::array::from_fn(|i| *dims.add(i) as i32);
    let label = (!label.is_null()).then(|| std::rc::Rc::from(text(label)));
    new(Value::make_qty(value, d, label, scale))
}

/// Calls a built-in; what it prints goes out through the C side.
#[no_mangle]
pub unsafe extern "C" fn gn_v_builtin_call(name: *const c_char, n: i64, args: *const V, line: i64) -> V {
    let arg = |i: usize| get(*args.add(i)).clone();
    let (name, line, mut out) = (text(name), line as usize, String::new());
    if name == "module_file" {
        if let Value::Int(m) = arg(0) {
            gn_module_file(m);
        }
        return new(Value::None);
    }
    // one or two values need no room on the heap
    let r = match n {
        1 => runtime::call_builtin(name, &[arg(0)], line, &mut out),
        2 => runtime::call_builtin(name, &[arg(0), arg(1)], line, &mut out),
        _ => runtime::call_builtin(name, &(0..n as usize).map(arg).collect::<Vec<_>>(), line, &mut out),
    };
    emit(&out);
    new(ok(r))
}

/// print(...) of a value: its text, without the newline.
#[no_mangle]
pub unsafe extern "C" fn gn_v_print(v: V) {
    emit(&runtime::show(get(v)));
}

// ------------------------------------------------------------------ records

struct RecTable(Vec<RecType>);
struct RecType {
    name: std::rc::Rc<str>,
    /// each field's name, declared type, and that type as the C string it came in
    fields: Vec<(std::rc::Rc<str>, String, *const c_char)>,
}
static mut RECORDS: RecTable = RecTable(Vec::new());

/// Called at the start of the program for each record type: its name and its
/// fields' names and declared types.
#[no_mangle]
pub unsafe extern "C" fn gn_v_record_type(name: *const c_char, n: i64, names: *const *const c_char,
                                          types: *const *const c_char) {
    let fields = (0..n as usize)
        .map(|i| (static_text(*names.add(i)), text(*types.add(i)).to_string(), *types.add(i)))
        .collect();
    let table = &mut *std::ptr::addr_of_mut!(RECORDS);
    table.0.push(RecType { name: static_text(name), fields });
}

#[no_mangle]
pub unsafe extern "C" fn gn_v_record(rtype: i64, items: *const V) -> V {
    let table = &*std::ptr::addr_of!(RECORDS);
    let RecType { name, fields } = &table.0[rtype as usize];
    let fs = fields.iter().enumerate().map(|(i, (f, ..))| (f.clone(), get(*items.add(i)).clone()));
    new(Value::Rec(std::rc::Rc::new(runtime::RecVal {
        rtype: rtype as usize,
        name: name.clone(),
        fields: std::cell::RefCell::new(std::rc::Rc::new(fs.collect())),
    })))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_field(o: V, name: *const c_char, line: i64) -> V {
    new(ok(runtime::field(get(o), text(name), line as usize)))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_setfield(o: V, name: *const c_char, v: V, line: i64) {
    let (obj, f, value, line) = (get(o), text(name), get(v).clone(), line as usize);
    if let Value::Rec(r) = obj {
        let table = &*std::ptr::addr_of!(RECORDS);
        let RecType { name: rname, fields } = &table.0[r.rtype];
        if let Some((_, typ, _)) = fields.iter().find(|(n, ..)| **n == *f) {
            if !runtime::fits(&value, typ) {
                ok(runtime::check_type(&value, typ, &format!("{}.{}", rname, f), line, None));
            }
        }
    } else {
        ok(runtime::field(obj, f, line));
    }
    ok(runtime::set_field(obj, f, value, line));
}
/// The declared type of a record's field, for push and item checks (null if none).
#[no_mangle]
pub unsafe extern "C" fn gn_v_field_type(o: V, name: *const c_char) -> *const c_char {
    let Value::Rec(r) = get(o) else { return std::ptr::null() };
    let table = &*std::ptr::addr_of!(RECORDS);
    let f = text(name);
    let Some((_, t, c)) = table.0[r.rtype].fields.iter().find(|(n, ..)| **n == *f.trim_end_matches("[]")) else {
        return std::ptr::null();
    };
    if !f.ends_with("[]") {
        return *c;
    }
    // inside the field: worked out once for each record type and place in the program (its name is a constant)
    let known = FIELD_TYPES.get().get_or_insert_with(Default::default);
    known.entry((r.rtype, name as usize)).or_insert_with(|| CString::new(crate::types::type_inside(t, f)?).ok())
        .as_ref().map_or(std::ptr::null(), |t| t.as_ptr())
}
static FIELD_TYPES: Single<Option<std::collections::HashMap<(usize, usize), Option<CString>>>> = Single(std::cell::UnsafeCell::new(None));

/// The program's folder, where file paths start.
/// The command line of a native program: argv[1..] become args().
#[no_mangle]
pub unsafe extern "C" fn gn_set_args(argc: i64, argv: *const *const c_char) {
    let mut out = vec![];
    for i in 1..argc.max(1) {
        out.push(text(*argv.offset(i as isize)).to_string());
    }
    runtime::set_args(out);
}

#[no_mangle]
pub unsafe extern "C" fn gn_v_set_root(path: *const c_char) {
    runtime::set_root(text(path));
}

// ------------------------------------------------------------------ tasks
/// Counts an allocation against the running tasks (kind: runtime::CHARGE_*, or 0
/// for a fixed `n` bytes).
#[no_mangle]
pub unsafe extern "C" fn gn_charge(kind: i64, v: V, n: i64, line: i64) {
    let size = if kind == 0 { n as usize } else { runtime::charge_size(kind as u8, get(v)) };
    ok(runtime::charge(size, line as usize));
}
#[no_mangle]
pub extern "C" fn gn_charge_span(a: i64, b: i64, line: i64) {
    ok(runtime::charge(runtime::span_size(a, b), line as usize));
}
/// 1 when `m` is a map without the key `k` (setting it will grow the map).
#[no_mangle]
pub unsafe extern "C" fn gn_v_newkey(m: V, k: V) -> i64 {
    match get(m) {
        Value::Map(e) => {
            let key = get(k);
            (!e.borrow().contains(key)) as i64
        }
        _ => 0,
    }
}
#[no_mangle]
pub unsafe extern "C" fn gn_task_enter(name: *const c_char, budget: V, bline: i64, latency: V, lline: i64,
                                       power: *const c_char) {
    let b = (!budget.is_null()).then(|| (get(budget), bline as usize));
    let l = (!latency.is_null()).then(|| (get(latency), lline as usize));
    let p = match text(power) {
        "eco" => Some("eco"),
        "max" => Some("max"),
        "balanced" => Some("balanced"),
        _ => None,
    };
    ok(runtime::task_enter(text(name), b, l, p));
}
#[no_mangle]
pub extern "C" fn gn_task_leave(line: i64) {
    ok(runtime::task_leave(line as usize));
}

// ------------------------------------------------------------------ function values
/// A function used as a value: name, parameters (0 val, 1 i64, 2 f64, 3 bool) and
/// its boxed entry (written by the code generator, one per such function).
#[repr(C)]
pub struct FnSig {
    name: *const c_char,
    nparams: i64,
    types: *const i64,
    entry: unsafe extern "C" fn(*const V, i64) -> V,
    names: *const *const c_char,
    decls: *const *const c_char,
    captures: i64,
}

extern "C" {
    static gn_fn_sigs: [*const FnSig; 0];
}

#[no_mangle]
pub extern "C" fn gn_v_fn(i: i64) -> V {
    new(Value::Fn(i as usize))
}

/// Calls a function value (a Nunn function or a built-in) with boxed arguments.
#[no_mangle]
pub unsafe extern "C" fn gn_v_callval(f: V, n: i64, args: *const V, line: i64) -> V {
    let a: Vec<Value> = (0..n as usize).map(|i| get(*args.add(i)).clone()).collect();
    match get(f) {
        Value::Builtin(name) => {
            let mut out = String::new();
            let r = runtime::call_builtin(name, &a, line as usize, &mut out);
            emit(&out);
            new(ok(r))
        }
        f @ (Value::Fn(_) | Value::Closure(..)) => {
            let (fi, cells) = match f {
                Value::Closure(fi, cells) => (*fi, cells.to_vec()),
                Value::Fn(fi) => (*fi, vec![]),
                _ => unreachable!(),
            };
            let sig = &**gn_fn_sigs.as_ptr().add(fi);
            let name = text(sig.name);
            if n + sig.captures != sig.nparams {
                fail(runtime::err(format!("{}() takes {} value(s) but got {}", name, sig.nparams - sig.captures, n),
                                  line as usize));
            }
            // the shared cells come first, then the values given
            let full: Vec<Value> = cells.into_iter().chain(a).collect();
            let a = full;
            let boxed: Vec<V> = a.iter().map(|v| new(v.clone())).collect();
            let args = boxed.as_ptr();
            for (i, v) in a.iter().enumerate() {
                let decl = *sig.decls.add(i);
                if !decl.is_null() {
                    let p = text(*sig.names.add(i));
                    ok(runtime::check_type(v, text(decl), p, line as usize, Some(format!("'{}' in {}()", p, name))));
                }
            }
            for (i, v) in a.iter().enumerate() {
                let fits = match *sig.types.add(i) {
                    1 => matches!(v, Value::Int(_)),
                    2 => matches!(v, Value::Int(_) | Value::Float(_)),
                    3 => matches!(v, Value::Bool(_)),
                    _ => true,
                };
                if !fits {
                    fail(runtime::err(format!("{}() was given a {}", name, v.type_name()), line as usize));
                }
            }
            let r = (sig.entry)(args, line);
            for b in boxed {
                gn_v_drop(b);
            }
            r
        }
        other => fail(runtime::err(format!("a {} is not a function", other.type_name()), line as usize)),
    }
}

/// A value as stored under a declared tensor type (converted to its number type),
/// after gn_v_check has checked it.
#[no_mangle]
pub unsafe extern "C" fn gn_v_conv(v: V, typ: *const c_char) -> V {
    let value = get(v);
    match runtime::check_conv(value, text(typ), "", 0, None) {
        Ok(Some(c)) => new(c),
        _ => new(value.clone()),
    }
}

// ------------------------------------------------------------------ closures
#[no_mangle]
pub unsafe extern "C" fn gn_v_cell(v: V) -> V {
    new(Value::Cell(std::rc::Rc::new(std::cell::RefCell::new(get(v).clone()))))
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_cell_get(c: V) -> V {
    match get(c) {
        Value::Cell(x) => new(x.borrow().clone()),
        other => new(other.clone()),
    }
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_cell_set(c: V, v: V) {
    if let Value::Cell(x) = get(c) {
        *x.borrow_mut() = get(v).clone();
    }
}
#[no_mangle]
pub unsafe extern "C" fn gn_v_closure(f: i64, n: i64, cells: *const V) -> V {
    let cells: Vec<Value> = (0..n as usize).map(|i| get(*cells.add(i)).clone()).collect();
    new(Value::Closure(f as usize, std::rc::Rc::new(cells)))
}

/// The program's function names (and which are tasks), for printing function values.
#[no_mangle]
pub unsafe extern "C" fn gn_set_fn_names(n: i64, names: *const *const c_char, tasks: *const i64) {
    let v = (0..n as usize).map(|i| (text(*names.add(i)).to_string(), *tasks.add(i) != 0)).collect();
    runtime::set_fn_names(v);
}
