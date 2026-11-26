//! ganitc - the Ganit compiler. Phase 2: the front end.
//!
//!   ganitc check program.gn   check syntax and types before running; prints "ok" or the error
//!   ganitc parse program.gn   check the syntax only
//!   ganitc ir program.gn      print the program as Ganit IR
//!   ganitc run program.gn     check, compile to IR and run it
//!   ganitc ast program.gn     print the syntax tree
//!   ganitc tokens program.gn  print the tokens

mod ast;
mod check;
mod error;
mod ir;
mod lower;
mod runtime;
mod vm;
mod lexer;
mod parser;
mod similar;
mod types;
mod units;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 || !["check", "parse", "ir", "run", "ast", "tokens"].contains(&args[1].as_str()) {
        eprintln!("usage: ganitc check|parse|ir|run|ast|tokens <program.gn>");
        return ExitCode::from(2);
    }
    let src = match std::fs::read_to_string(&args[2]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: cannot read {} ({})", args[2], e);
            return ExitCode::from(2);
        }
    };
    let result = match args[1].as_str() {
        "tokens" => lexer::lex(&src).map(|toks| {
            for t in toks {
                println!("{:>4}{} {:?}", t.line, if t.nl { "*" } else { " " }, t.kind);
            }
        }),
        "ast" => parser::parse(&src).map(|prog| {
            for st in prog {
                println!("{:#?}", st);
            }
        }),
        "parse" => parser::parse(&src).map(|_| println!("ok")),
        "ir" | "run" => parser::parse(&src).and_then(|prog| {
            let root = std::path::Path::new(&args[2]).parent().unwrap_or(std::path::Path::new("."));
            let root = if root.as_os_str().is_empty() { std::path::Path::new(".") } else { root };
            check::check_program(&prog, root)?;
            let module = lower::lower(&prog, root)?;
            if args[1] == "ir" {
                print!("{}", module);
                return Ok(());
            }
            let mut machine = vm::Vm::new(&module);
            let result = machine.run();
            print!("{}", machine.out);
            result
        }),
        _ => parser::parse(&src).and_then(|prog| {
            let root = std::path::Path::new(&args[2]).parent().unwrap_or(std::path::Path::new("."));
            let root = if root.as_os_str().is_empty() { std::path::Path::new(".") } else { root };
            check::check_program(&prog, root).map(|_| println!("ok"))
        }),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e.pretty(&src));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(src: &str) -> String {
        parser::parse(src).unwrap_err().msg
    }

    #[test]
    fn parses_maths_and_units() {
        let prog = parser::parse("let F: Force = 70 kg * 9.8 m/s²\nprint(F to N)").unwrap();
        assert_eq!(prog.len(), 2);
    }

    #[test]
    fn power_is_right_associative() {
        let prog = parser::parse("2^3^2").unwrap();
        match &prog[0] {
            ast::Stmt::Expr { expr: ast::Expr::Binary(_, op, _, rhs), .. } => {
                assert_eq!(op, "^");
                assert!(matches!(**rhs, ast::Expr::Binary(_, ref o, _, _) if o == "^"));
            }
            other => panic!("unexpected {:?}", other),
        }
    }

    #[test]
    fn newline_minus_starts_a_statement() {
        assert_eq!(parser::parse("let y = 5\n-3").unwrap().len(), 2);
    }

    #[test]
    fn friendly_errors() {
        assert_eq!(err("let x: float = 1"), "unknown type 'float'");
        assert_eq!(err("let"), "expected a variable name but found the end of the program");
        assert_eq!(err("print(\"hi)"), "text is missing its closing quote");
        assert_eq!(err("task t() speed fast { }"),
                   "expected a contract (memory, latency or power) or '{' but found 'speed'");
    }

    #[test]
    fn indian_script_names() {
        assert!(parser::parse("let गणित = 1\nlet கணிதம் = 2\nprint(गणित + கணிதம்)").is_ok());
    }

    #[test]
    fn suggestion_matches_difflib() {
        assert_eq!(similar::closest("flaot", &["float", "f64", "list"], 0.5), Some("float"));
        assert!((similar::ratio("abcd", "bcde") - 0.75).abs() < 1e-12);
    }
}
