// The ten most used words of a text file: words FILE
use std::collections::HashMap;

fn main() {
    let text = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap().to_lowercase();
    let mut count: HashMap<&str, u64> = HashMap::new();
    for line in text.lines() {
        for w in line.split(' ') {
            *count.entry(w).or_insert(0) += 1;
        }
    }
    println!("{}", count.len());
    let mut all: Vec<_> = count.into_iter().collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    for (w, n) in &all[..10] {
        println!("{w} {n}");
    }
}
