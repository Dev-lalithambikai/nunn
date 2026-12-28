//! Turns source text into tokens. Follows docs/grammar.md, section 1.

use crate::error::{NunnError, Result};
use crate::wordchars::char_kind;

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

/// Names start with a letter (char_kind, shared with tokens() and the char_kind()
/// built-in), _ or π τ ∞, and go on with letters, numbers (but not ² ³, which are
/// powers) and combining marks, which scripts like Devanagari and Tamil need.
fn is_name_start(c: char) -> bool {
    c == '_' || "πτ∞".contains(c) || char_kind(c) == "letter"
}

fn is_name_char(c: char) -> bool {
    c == '_' || (matches!(char_kind(c), "letter" | "number" | "mark") && c != '²' && c != '³')
}

pub fn lex(src: &str) -> Result<Vec<Tok>> {
    lex_after(src, 0)
}

/// The tokens of a text whose lines are counted from `before` + 1 (error.rs, MODULE_LINES).
pub fn lex_after(src: &str, before: usize) -> Result<Vec<Tok>> {
    if let Some(at) = src.find('\0') {
        let line = before + src[..at].matches('\n').count() + 1;
        return Err(NunnError::new("a program cannot hold the character with the number 0", line).hint("in text, write char(0) instead"));
    }
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let (mut i, mut line, mut nl) = (0usize, before + 1, true);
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
    if starts_with(0, "\u{feff}") {
        i = 1; // the mark some Windows editors put before UTF-8 text
    }
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            line += 1;
            nl = true;
            i += 1;
            continue;
        }
        if c == ' ' || c == '\t' || c == '\r' || i == 0 && c == '\u{feff}' {   // (a mark some editors write first)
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
            let mut whole = true;
            if j + 1 < chars.len() && chars[j] == '.' && chars[j + 1].is_ascii_digit() {
                whole = false;
                j += 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
            }
            // 6.022e23, 1e-9
            if j < chars.len() && (chars[j] == 'e' || chars[j] == 'E') {
                let from = j + 1 + chars.get(j + 1).is_some_and(|c| *c == '+' || *c == '-') as usize;
                let mut k = from;
                while k < chars.len() && chars[k].is_ascii_digit() {
                    k += 1;
                }
                if k > from {
                    let power: String = chars[from..k].iter().collect();
                    let power = power.trim_start_matches('0');
                    if power.len() > 3 || power.parse().unwrap_or(0) > 400 {
                        return Err(NunnError::new("the power of ten in a number must be from -400 to 400", line));
                    }
                    whole = false;
                    j = k;
                }
            }
            if !whole {
                let text: String = chars[i..j].iter().filter(|&&c| c != '_').collect();
                let v: f64 = text.parse().unwrap();
                if v.is_infinite() {
                    return Err(NunnError::new("this number is too large", line).hint("the largest decimal is about 1.8e308"));
                }
                toks.push(Tok { kind: Kind::Float(v), line, nl });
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
                        'r' => '\r',
                        other => other,
                    });
                    j += 2;
                } else {
                    if chars[j] == '\n' {
                        return Err(NunnError::new("text is missing its closing quote", line)
                            .hint("end the text with \""));
                    }
                    buf.push(chars[j]);
                    j += 1;
                }
            }
            if j >= chars.len() {
                return Err(NunnError::new("text is missing its closing quote", line).hint("end the text with \""));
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
            None => return Err(NunnError::new(format!("I don't recognise the character '{}'", c), line)
                .maybe_hint(crate::habits::habit(&c.to_string()).map(String::from))),
        }
    }
    toks.push(Tok { kind: Kind::Eof, line, nl: true });
    Ok(toks)
}
