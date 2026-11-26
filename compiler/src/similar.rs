//! "Did you mean ...?" suggestions. A port of Python's difflib.get_close_matches,
//! so the compiler suggests exactly what the interpreter suggests.

fn longest_match(a: &[char], b: &[char], alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0);
    let mut j2len: std::collections::HashMap<usize, usize> = Default::default();
    for i in alo..ahi {
        let mut new: std::collections::HashMap<usize, usize> = Default::default();
        for j in blo..bhi {
            if a[i] == b[j] {
                let k = j.checked_sub(1).and_then(|p| j2len.get(&p)).copied().unwrap_or(0) + 1;
                new.insert(j, k);
                if k > bestsize {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    bestsize = k;
                }
            }
        }
        j2len = new;
    }
    (besti, bestj, bestsize)
}

fn matches(a: &[char], b: &[char], alo: usize, ahi: usize, blo: usize, bhi: usize) -> usize {
    let (i, j, k) = longest_match(a, b, alo, ahi, blo, bhi);
    if k == 0 {
        return 0;
    }
    let mut total = k;
    if alo < i && blo < j {
        total += matches(a, b, alo, i, blo, j);
    }
    if i + k < ahi && j + k < bhi {
        total += matches(a, b, i + k, ahi, j + k, bhi);
    }
    total
}

/// SequenceMatcher(None, a, b).ratio()
pub fn ratio(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    2.0 * matches(&a, &b, 0, a.len(), 0, b.len()) as f64 / total as f64
}

/// The best match at or above `cutoff`; ties go to the later string, as in difflib.
pub fn closest<'a>(word: &str, candidates: &[&'a str], cutoff: f64) -> Option<&'a str> {
    let mut best: Option<(f64, &str)> = None;
    for &c in candidates {
        let r = ratio(c, word);
        if r >= cutoff && best.map_or(true, |(br, bc)| r > br || (r == br && c > bc)) {
            best = Some((r, c));
        }
    }
    best.map(|(_, c)| c)
}
