//! nunnc - the Nunn compiler. Phase 2: the front end.
//!
//!   nunnc check program.nn   check syntax and types before running; prints "ok" or the error
//!   nunnc parse program.nn   check the syntax only
//!   nunnc ir program.nn [--ssa]   print the program as Nunn IR (--ssa: in SSA form)
//!   nunnc run program.nn     check, compile to IR and run it
//!   nunnc build program.nn [-o out] [--target x86-64|arm64|i686|armv7|riscv64]
//!                             compile to a native program (needs a C compiler: cc);
//!                             the target is this machine's unless given
//!   nunnc asm program.nn [--target ...]   print the assembly
//!   nunnc ast program.nn     print the syntax tree
//!   nunnc tokens program.nn  print the tokens
//!   nunnc sexpr program.nn   print the syntax tree as S-expressions, one statement a line

mod ast;
mod check;
mod error;
mod habits;
mod ir;
mod lower;
mod opt;
mod ssa;
mod runtime;
mod vm;
mod x86;
mod arm64;
mod i386;
mod armv7;
mod riscv64;
mod lexer;
mod package;
mod parser;
mod similar;
mod store;
mod media;
mod simd;
mod tensor;
mod weights;
mod json;
mod wordchars;
mod ziggurat;
mod types;
mod units;
mod sha512;
mod aead;

use std::process::ExitCode;

/// Runs the compiler on a thread with a large stack: code may be nested
/// parser::MAX_NEST levels deep, and the checker and lowering walk it recursively.
fn main() -> ExitCode {
    std::thread::Builder::new()
        .stack_size(1 << 28)
        .spawn(real_main)
        .expect("could not start the compiler's thread")
        .join()
        .unwrap_or(ExitCode::from(101))
}

fn real_main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().collect();
    // installed under the name nunn (docs/install.md) it runs programs: nunn hello.nn words...
    let nunn = args.first().and_then(|a| std::path::Path::new(a).file_stem()).is_some_and(|n| n.eq_ignore_ascii_case("nunn"));
    if args.len() == 2 && args[1] == "--version" {
        println!("Nunn {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if nunn && (args.len() == 1 || matches!(args[1].as_str(), "--help" | "-h")) {
        println!("Nunn {}: write a program in a file, for example hello.nn, and run it with:  nunn hello.nn\n\
                  nunn test my_folder runs its tests, nunn fmt hello.nn tidies a file\n\
                  (nunnc has the other tools: nunnc check hello.nn finds mistakes without running)", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if nunn {
        installed_tool(&mut args);
        args.insert(1, "run".into());
    }
    // options: -o out, --target name
    let mut build_out = None;
    let mut target = Target::host();
    let mut bad = false;
    let mut show_ssa = false;
    // nunnc run program.nn words...: the words are the program's args()
    if args.len() > 3 && args[1] == "run" {
        runtime::set_args(args[3..].to_vec());
        args.truncate(3);
    }
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--ssa" && args[1] == "ir" {
            show_ssa = true;
            i += 1;
            continue;
        }
        let value = args.get(i + 1).cloned();
        match (args[i].as_str(), value) {
            ("-o", Some(v)) if args[1] == "build" => build_out = Some(v),
            ("--target", Some(v)) if args[1] == "build" || args[1] == "asm" => match Target::named(&v) {
                Some(t) => target = t,
                None => {
                    eprintln!("Error: unknown target '{}' (known: x86-64, arm64, i686, armv7, riscv64)", v);
                    return ExitCode::from(2);
                }
            },
            _ => bad = true,
        }
        i += 2;
    }
    args.truncate(3);
    if bad || args.len() != 3
        || !["check", "parse", "ir", "run", "build", "asm", "ast", "tokens", "sexpr"].contains(&args[1].as_str())
    {
        eprintln!("usage: nunnc check|parse|ir|ast|tokens|sexpr <program.nn>\n       nunnc run <program.nn> [words for args()]\n       nunnc ir <program.nn> --ssa\n       nunnc build <program.nn> [-o out] [--target x86-64|arm64|i686|armv7|riscv64]\n       nunnc asm <program.nn> [--target x86-64|arm64|i686|armv7|riscv64]");
        return ExitCode::from(2);
    }
    let src = match std::fs::read_to_string(&args[2]) {
        Ok(s) => s,
        Err(e) => {
            let why = match e.kind() {
                std::io::ErrorKind::NotFound => "there is no such file".to_string(),
                std::io::ErrorKind::IsADirectory => "it is a folder".to_string(),
                std::io::ErrorKind::InvalidData => "it is not UTF-8 text".to_string(),
                _ => e.to_string().split(" (os error").next().unwrap_or_default().to_string(),
            };
            eprintln!("Error: cannot read {}: {}", args[2], why);
            if e.kind() == std::io::ErrorKind::InvalidData {
                eprintln!("  hint: a program is saved as UTF-8 text (in Notepad: Save as, Encoding: UTF-8)");
            }
            if nunn && e.kind() == std::io::ErrorKind::NotFound {
                eprintln!("  hint: nunn hello.nn runs the file hello.nn in this folder; {} shows the files here",
                          if cfg!(windows) { "dir" } else { "ls" });
            }
            return ExitCode::from(2);
        }
    };
    let result = match args[1].as_str() {
        "tokens" => lexer::lex(&src).map(|toks| {
            for t in toks {
                runtime::put_out(&format!("{:>4}{} {:?}\n", t.line, if t.nl { "*" } else { " " }, t.kind));
            }
        }),
        "ast" => parser::parse(&src).map(|prog| {
            for st in prog {
                runtime::put_out(&format!("{:#?}\n", st));
            }
        }),
        "parse" => parser::parse(&src).map(|_| runtime::put_out("ok\n")),
        "sexpr" => parser::parse(&src).map(|prog| {
            for st in prog {
                runtime::put_out(&format!("{}\n", ast::stmt_sexpr(&st)));
            }
        }),
        "build" | "asm" => parser::parse(&src).and_then(|prog| {
            let root = std::path::Path::new(&args[2]).parent().unwrap_or(std::path::Path::new("."));
            let root = if root.as_os_str().is_empty() { std::path::Path::new(".") } else { root };
            check::check_program(&prog, root)?;
            let mut module = lower::lower(&prog, root)?;
            if std::env::var("NUNN_NO_OPT").is_err() {
                opt::optimise(&mut module);
            }
            let abs = whole_path(root);
            let asm = match target {
                Target::X86_64 => x86::generate(&module, &src, &abs)?,
                Target::Arm64 => arm64::generate(&module, &src, &abs)?,
                Target::I686 => i386::generate(&module, &src, &abs)?,
                Target::Armv7 => armv7::generate(&module, &src, &abs)?,
                Target::Riscv64 => riscv64::generate(&module, &src, &abs)?,
            };
            if args[1] == "asm" {
                runtime::put_out(&format!("{}", asm));
                return Ok(());
            }
            let out = build_out.clone().unwrap_or_else(|| {
                let p = std::path::Path::new(&args[2]);
                p.with_extension("").to_string_lossy().into_owned()
            });
            build(&asm, &out, target)
        }),
        "ir" | "run" => parser::parse(&src).and_then(|prog| {
            let root = std::path::Path::new(&args[2]).parent().unwrap_or(std::path::Path::new("."));
            let root = if root.as_os_str().is_empty() { std::path::Path::new(".") } else { root };
            check::check_program(&prog, root)?;
            let mut module = lower::lower(&prog, root)?;
            if std::env::var("NUNN_NO_OPT").is_err() {
                opt::optimise(&mut module);
            }
            if args[1] == "ir" && show_ssa {
                for (i, f) in module.funcs.iter().enumerate() {
                    runtime::put_out(&format!("\n#{} {}", i, ssa::to_ssa(f)));
                }
                return Ok(());
            }
            if args[1] == "ir" {
                runtime::put_out(&format!("{}", module));
                return Ok(());
            }
            runtime::set_root(&whole_path(root));
            let mut machine = vm::Vm::new(&module);
            machine.live = true;
            let result = machine.run();
            runtime::put_out(&machine.out);
            result
        }),
        _ => parser::parse(&src).and_then(|prog| {
            let root = std::path::Path::new(&args[2]).parent().unwrap_or(std::path::Path::new("."));
            let root = if root.as_os_str().is_empty() { std::path::Path::new(".") } else { root };
            check::check_program(&prog, root).map(|_| runtime::put_out("ok\n"))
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

/// nunn test my_folder, nunn fmt my_folder: the tools installed beside this program
/// (devtools/). They hear from here what only Linux tells a Nunn program: the folder they were
/// started in, and what runs a program.
fn installed_tool(args: &mut Vec<String>) {
    if !matches!(args[1].as_str(), "test" | "fmt") || std::path::Path::new(&args[1]).exists() {
        return;
    }
    let Ok(exe) = std::env::current_exe().and_then(std::fs::canonicalize) else { return };
    let tool = exe.with_file_name("devtools").join(format!("{}.nn", args[1]));
    let Ok(here) = std::env::current_dir() else { return };
    if tool.is_file() {
        let slashes = |p: &std::path::Path| if cfg!(windows) { whole_path(p).replace('\\', "/") } else { whole_path(p) };
        let nunn = exe.with_file_name(if cfg!(windows) { "nunn.exe" } else { "nunn" });
        args[1] = slashes(&tool);
        // (not whole_path for nunn: a link's own name says that it runs programs)
        let nunn = if cfg!(windows) { slashes(&nunn) } else { nunn.to_string_lossy().into_owned() };
        args.splice(2..2, ["--started".into(), slashes(&here), nunn]);
    }
}

/// The folder's whole path, for paths a program gives. (Windows' own form of it,
/// \\?\C:\..., is cut to C:\...: many programs do not take it.)
fn whole_path(root: &std::path::Path) -> String {
    let p = std::fs::canonicalize(root).unwrap_or(root.to_path_buf()).to_string_lossy().into_owned();
    match p.strip_prefix(r"\\?\") {
        Some(short) if cfg!(windows) && short.as_bytes().get(1) == Some(&b':') => short.to_string(),
        _ => p,
    }
}

/// The machines `nunnc build` can make programs for.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Target {
    X86_64,
    Arm64,
    /// 32-bit x86 (Pentium 4 or later: SSE2)
    I686,
    /// 32-bit ARM (ARMv7-A with VFP, Linux armhf)
    Armv7,
    /// 64-bit RISC-V (RV64GC, Linux lp64d)
    Riscv64,
}

impl Target {
    fn host() -> Target {
        if cfg!(target_arch = "aarch64") {
            Target::Arm64
        } else if cfg!(target_arch = "x86") {
            Target::I686
        } else if cfg!(target_arch = "arm") {
            Target::Armv7
        } else if cfg!(target_arch = "riscv64") {
            Target::Riscv64
        } else {
            Target::X86_64
        }
    }

    fn named(name: &str) -> Option<Target> {
        match name {
            "x86-64" | "x86_64" | "amd64" => Some(Target::X86_64),
            "arm64" | "aarch64" => Some(Target::Arm64),
            "i686" | "i386" | "x86" | "x86-32" => Some(Target::I686),
            "armv7" | "arm" | "armhf" | "armv7l" | "arm32" => Some(Target::Armv7),
            "riscv64" | "riscv" | "rv64" | "rv64gc" => Some(Target::Riscv64),
            _ => None,
        }
    }

    /// Rust's name for it, which is also cargo's folder for its runtime library
    fn triple(self) -> &'static str {
        match self {
            Target::X86_64 => "x86_64-unknown-linux-gnu",
            Target::Arm64 => "aarch64-unknown-linux-gnu",
            Target::I686 => "i686-unknown-linux-gnu",
            Target::Armv7 => "armv7-unknown-linux-gnueabihf",
            Target::Riscv64 => "riscv64gc-unknown-linux-gnu",
        }
    }

    /// the usual Linux cross compiler (a 64-bit x86 compiler makes 32-bit programs too)
    fn cross_cc(self) -> &'static str {
        match self {
            Target::X86_64 => "x86_64-linux-gnu-gcc",
            Target::Arm64 => "aarch64-linux-gnu-gcc",
            Target::I686 => if cfg!(target_arch = "x86_64") { "cc" } else { "i686-linux-gnu-gcc" },
            Target::Armv7 => "arm-linux-gnueabihf-gcc",
            Target::Riscv64 => "riscv64-linux-gnu-gcc",
        }
    }

    /// what the C compiler needs to make this machine's programs
    fn cc_flags(self, cross: bool) -> Vec<&'static str> {
        match self {
            // 32-bit x86 code here uses absolute addresses; SSE2 for decimals
            Target::I686 => vec!["-m32", "-no-pie", "-msse2", "-mfpmath=sse"],
            _ if cross => vec!["-static"],
            _ => vec![],
        }
    }
}

/// Assembles the program and links it with the runtime library (runtime/nunn_rt.c).
/// For this machine: cc and the libnunn_rt.a built next to nunnc. For another machine:
/// its cross compiler (or $NUNN_CC) and the runtime built with
/// `cargo build --release --lib --target <triple>` (or $NUNN_RT), linked statically so
/// the program runs on any Linux of that kind.
fn build(asm: &str, out: &str, target: Target) -> error::Result<()> {
    let fail = |msg: String| error::NunnError::new(msg, 0);
    // the code generators write programs for Linux (decision 291 says what Windows would take)
    if cfg!(any(windows, target_os = "macos")) {
        return Err(fail("nunnc build makes programs for Linux only, and needs Linux to do it".into())
            .hint("run the program with nunnc run"));
    }
    let dir = std::env::temp_dir().join(format!("nunnc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| fail(format!("cannot make a work folder ({})", e)))?;
    let (s, c) = (dir.join("program.s"), dir.join("nunn_rt.c"));
    std::fs::write(&s, asm).map_err(|e| fail(format!("cannot write {} ({})", s.display(), e)))?;
    std::fs::write(&c, include_str!("../runtime/nunn_rt.c")).map_err(|e| fail(format!("cannot write ({})", e)))?;
    let exe = std::env::current_exe().map_err(|e| fail(format!("cannot find nunnc itself ({})", e)))?;
    let cross = target != Target::host();
    let lib = match std::env::var("NUNN_RT") {
        Ok(p) => std::path::PathBuf::from(p),
        // target/release/nunnc -> target/<triple>/release/libnunn_rt.a
        Err(_) if cross => exe.parent().and_then(|p| p.parent()).unwrap_or(std::path::Path::new("."))
            .join(target.triple()).join("release").join("libnunn_rt.a"),
        Err(_) => exe.with_file_name("libnunn_rt.a"),
    };
    if !lib.exists() {
        let how = if cross {
            format!("build it with: cd compiler && cargo build --release --lib --target {}", target.triple())
        } else {
            "build it with: cd compiler && cargo build --release".to_string()
        };
        return Err(fail(format!("cannot find the runtime library {}", lib.display())).hint(&how));
    }
    let cc = std::env::var("NUNN_CC").unwrap_or_else(|_| if cross { target.cross_cc() } else { "cc" }.to_string());
    let mut cmd = std::process::Command::new(&cc);
    cmd.args(["-O2", "-o", out]);
    cmd.args(target.cc_flags(cross));
    let status = cmd
        .arg(&s)
        .arg(&c)
        .arg(&lib)
        .args(["-lm", "-lpthread", "-ldl"])
        .status()
        .map_err(|e| fail(format!("cannot run the C compiler '{}' ({})", cc, e)).hint("install gcc or clang"))?;
    let _ = std::fs::remove_dir_all(&dir);
    if !status.success() {
        return Err(fail("assembling or linking the program failed".into()));
    }
    Ok(())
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
