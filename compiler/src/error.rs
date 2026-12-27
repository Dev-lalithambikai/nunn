//! Friendly errors, printed exactly like the Python interpreter prints them.

#[derive(Debug, Clone, PartialEq)]
pub struct NunnError {
    pub msg: String,
    pub line: usize,
    pub hint: Option<String>,
    /// Set when the error is inside an imported module: its file name and source.
    pub file: Option<(String, String)>,
}

/// Line n of the module with number m is m * MODULE_LINES + n wherever a line is passed on,
/// so a mistake says which file it is in, also when another file called the function.
pub const MODULE_LINES: usize = 1 << 20;

impl NunnError {
    /// Tells a line of a module from one of the program: `file` gives the module's name and text.
    pub fn in_file(mut self, file: impl Fn(usize) -> Option<(String, String)>) -> Self {
        if self.line >= MODULE_LINES {
            self.file = file(self.line / MODULE_LINES);
            self.line %= MODULE_LINES;
        }
        self
    }

    pub fn new(msg: impl Into<String>, line: usize) -> Self {
        NunnError { msg: msg.into(), line, hint: None, file: None }
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn at(mut self, line: usize) -> Self {
        self.line = line;
        self
    }

    /// "who: message", as the interpreter reports a value's shape mistakes.
    pub fn prefix(mut self, who: &str) -> Self {
        self.msg = format!("{}: {}", who, self.msg);
        self
    }

    pub fn maybe_hint(mut self, hint: Option<String>) -> Self {
        self.hint = hint;
        self
    }

    /// "Error on line 3: ...", the source line, then the hint.
    pub fn pretty(&self, src: &str) -> String {
        let (place, src) = match &self.file {
            Some((name, text)) => (format!(" in {}", name), text.as_str()),
            None => (String::new(), src),
        };
        if self.line == 0 {
            // not tied to a line, e.g. recursion that never stops
            let mut out = format!("Error{}: {}", place, self.msg);
            if let Some(h) = &self.hint {
                out.push_str(&format!("\n  Hint: {}", h));
            }
            return out;
        }
        let mut out = format!("Error{} on line {}: {}", place, self.line, self.msg);
        if let Some(text) = src.lines().nth(self.line.wrapping_sub(1)) {
            out.push_str(&format!("\n    {} | {}", self.line, text.trim()));
        }
        if let Some(h) = &self.hint {
            out.push_str(&format!("\n  Hint: {}", h));
        }
        out
    }
}

pub type Result<T> = std::result::Result<T, NunnError>;
