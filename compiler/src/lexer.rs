//! Turns source text into tokens. Follows docs/grammar.md, section 1.

use crate::error::{GanitError, Result};

pub const KEYWORDS: &[&str] = &[
    "let", "var", "fn", "task", "record", "import", "return", "if", "else", "while", "for", "in",
    "and", "or", "not", "true", "false", "none", "break", "continue",
];

/// Longest symbols first, so "->" wins over "-".
const SYMBOLS: &[&str] = &[
    "->", "..", "==", "!=", "<=", ">=", "**", "+", "-", "*", "/", "%", "^", "=", "<", ">", "(", ")",
    "[", "]", "{", "}", ",", ":", ".", "²", "³", "·", "√", "∑", "≤", "≥", "≠", "×", "÷",
];

fn alias(s: &str) -> &str {
    match s {
        "≤" => "<=",
        "≥" => ">=",
        "≠" => "!=",
        "×" => "*",
        "÷" => "/",
        "**" => "^",
        other => other,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// A whole number, kept as digits so it is never too big.
    Int(String),
    Float(f64),
    Str(String),
    Id(String),
    Kw(String),
    Op(String),
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tok {
    pub kind: Kind,
    pub line: usize,
    /// First token on its line: newlines matter in a few places (grammar section 4).
    pub nl: bool,
}

impl Tok {
    /// The token's text as an error message shows it.
    pub fn text(&self) -> String {
        match &self.kind {
            Kind::Int(s) | Kind::Str(s) | Kind::Id(s) | Kind::Kw(s) | Kind::Op(s) => s.clone(),
            Kind::Float(f) => py_float(*f),
            Kind::Eof => "None".into(),
        }
    }

    /// "'x'" or "the end of the program".
    pub fn found(&self) -> String {
        if self.kind == Kind::Eof {
            "the end of the program".into()
        } else {
            format!("'{}'", self.text())
        }
    }
}

/// Formats a float the way Python's str() does, so messages match the interpreter.
pub fn py_float(f: f64) -> String {
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{:e}", f);
        let (mant, exp) = s.split_once('e').unwrap();
        let e: i32 = exp.parse().unwrap();
        return format!("{}e{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs());
    }
    if f.fract() == 0.0 {
        format!("{:.1}", f)
    } else {
        format!("{}", f)
    }
}

/// Combining marks, which scripts like Devanagari and Tamil need inside names
/// (vowel signs, virama). Approximated by block, since std has no category table.
pub fn is_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
        || (matches!(u, 0x0900..=0x0DFF) && !c.is_alphanumeric() && !matches!(u, 0x0964 | 0x0965 | 0x0970)
            && is_indic_mark(u))
}

fn is_indic_mark(u: u32) -> bool {
    // Within each 128-character Indic block, marks sit at these offsets.
    let off = (u - 0x0900) % 0x80;
    matches!(off, 0x00..=0x03 | 0x3A..=0x3C | 0x3E..=0x4F | 0x51..=0x57 | 0x62..=0x63 | 0x7E..=0x7F)
}

fn is_name_start(c: char) -> bool {
    (c.is_alphabetic() && !is_mark(c) && !is_other_alpha_mark(c)) || c == '_' || "πτ∞".contains(c)
}

fn is_name_char(c: char) -> bool {
    (c.is_alphanumeric() || c == '_' || is_mark(c)) && c != '²' && c != '³'
}

/// Rust counts some marks (Indic vowel signs) as alphabetic; Python does not
/// let a name start with one, so neither do we.
fn is_other_alpha_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x0900..=0x0DFF) && is_indic_mark(u)
}

pub fn lex(src: &str) -> Result<Vec<Tok>> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let (mut i, mut line, mut nl) = (0usize, 1usize, true);
    let starts_with = |i: usize, s: &str| -> bool {
        let mut k = i;
        for c in s.chars() {
            if k >= chars.len() || chars[k] != c {
                return false;
            }
            k += 1;
        }
        true
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            line += 1;
            nl = true;
            i += 1;
            continue;
        }
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if starts_with(i, "//") {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c.is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_digit() || chars[j] == '_') {
                j += 1;
            }
            if j + 1 < chars.len() && chars[j] == '.' && chars[j + 1].is_ascii_digit() {
                j += 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let text: String = chars[i..j].iter().filter(|&&c| c != '_').collect();
                toks.push(Tok { kind: Kind::Float(text.parse().unwrap()), line, nl });
            } else {
                let text: String = chars[i..j].iter().filter(|&&c| c != '_').collect();
                let trimmed = text.trim_start_matches('0');
                let digits = if trimmed.is_empty() { "0".to_string() } else { trimmed.to_string() };
                toks.push(Tok { kind: Kind::Int(digits), line, nl });
            }
            i = j;
            nl = false;
            continue;
        }
        if c == '"' {
            let mut j = i + 1;
            let mut buf = String::new();
            while j < chars.len() && chars[j] != '"' {
                if chars[j] == '\\' && j + 1 < chars.len() {
                    buf.push(match chars[j + 1] {
                        'n' => '\n',
                        't' => '\t',
                        other => other,
                    });
                    j += 2;
                } else {
                    if chars[j] == '\n' {
                        return Err(GanitError::new("text is missing its closing quote", line)
                            .hint("end the text with \""));
                    }
                    buf.push(chars[j]);
                    j += 1;
                }
            }
            if j >= chars.len() {
                return Err(GanitError::new("text is missing its closing quote", line).hint("end the text with \""));
            }
            toks.push(Tok { kind: Kind::Str(buf), line, nl });
            i = j + 1;
            nl = false;
            continue;
        }
        if is_name_start(c) {
            let mut j = i + 1;
            while j < chars.len() && is_name_char(chars[j]) {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect();
            let kind = if KEYWORDS.contains(&word.as_str()) { Kind::Kw(word) } else { Kind::Id(word) };
            toks.push(Tok { kind, line, nl });
            i = j;
            nl = false;
            continue;
        }
        match SYMBOLS.iter().find(|s| starts_with(i, s)) {
            Some(s) => {
                toks.push(Tok { kind: Kind::Op(alias(s).to_string()), line, nl });
                i += s.chars().count();
                nl = false;
            }
            None => return Err(GanitError::new(format!("I don't recognise the character '{}'", c), line)),
        }
    }
    toks.push(Tok { kind: Kind::Eof, line, nl: true });
    Ok(toks)
}
