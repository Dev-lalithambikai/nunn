//! Friendly errors, printed exactly like the Python interpreter prints them.

#[derive(Debug, Clone, PartialEq)]
pub struct GanitError {
    pub msg: String,
    pub line: usize,
    pub hint: Option<String>,
}

impl GanitError {
    pub fn new(msg: impl Into<String>, line: usize) -> Self {
        GanitError { msg: msg.into(), line, hint: None }
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// "Error on line 3: ...", the source line, then the hint.
    pub fn pretty(&self, src: &str) -> String {
        let mut out = format!("Error on line {}: {}", self.line, self.msg);
        if let Some(text) = src.lines().nth(self.line.wrapping_sub(1)) {
            out.push_str(&format!("\n    {} | {}", self.line, text.trim()));
        }
        if let Some(h) = &self.hint {
            out.push_str(&format!("\n  Hint: {}", h));
        }
        out
    }
}

pub type Result<T> = std::result::Result<T, GanitError>;
