//! What people used to Python, Rust or C write, and what to write in Nunn: the hints of
//! interpreter/habits.txt, which says what the keys are.

pub fn habit(key: &str) -> Option<&'static str> {
    include_str!("../../interpreter/habits.txt")
        .lines()
        .filter(|l| !l.starts_with("# "))
        .find_map(|l| l.split_once('\t').filter(|(k, _)| *k == key))
        .map(|(_, hint)| hint)
}
