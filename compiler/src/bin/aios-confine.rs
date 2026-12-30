//! aios-confine - the last step into an app petal (aios/lotus/aios-petal, decision 140):
//! it confines itself with the kernel's Landlock and a seccomp filter, then becomes the
//! app (exec), which keeps both for good, with everything it starts.
//!
//!     aios-confine [--write DIR]... [--dev FILE]... -- PROGRAM [ARGS...]
//!
//! Landlock (Linux 5.13 on; every right the kernel knows is handled): the whole file
//! system may be read and run, nothing written, except below each --write folder (the
//! app's /home and /tmp: files and folders made, changed and removed there, no device
//! nodes) and each --dev file (written and read: /dev/null, /dev/zero); with ABI 4 no TCP
//! port may be bound or connected; with ABI 6 no signal reaches a process outside the
//! petal's domain and no abstract Unix socket outside it can be reached. A kernel without
//! Landlock is said on standard error and the petal goes on (its mounts already keep the
//! file system read-only); any other failure stops it.
//!
//! seccomp (a filter for this machine's own system calls; another architecture's calls,
//! x32 included, end the process): calls an app never needs and that attack the kernel or
//! other processes fail with EPERM: ptrace and process_vm_*, kcmp, module and kexec
//! loading, bpf, perf_event_open, userfaultfd, io_uring, the key ring, mounting and every
//! new mount call, pivot_root, chroot, unshare, setns, clone with a namespace flag (clone3,
//! whose flags a filter cannot see, fails with ENOSYS so the C library falls back to
//! clone), open_by_handle_at, personality, swap, reboot, setting the clock or host name,
//! acct, quotactl, syslog, iopl/ioperm, fanotify_init, vhangup; socket() for any family
//! but Unix fails with EAFNOSUPPORT. ioctl() may not type into a terminal for whoever reads
//! it next (TIOCSTI, TIOCLINUX: the owner's shell, when the petal was started from it), nor
//! make a petal in the background the one that reads the terminal (TIOCSPGRP, TIOCNOTTY,
//! setsid: decision 255; so a shell inside a petal has no job control), nor change the text
//! screens, their fonts and colours or the keyboard (every call of linux/kd.h and linux/vt.h:
//! graphics over the owner's screen would hide what it says, decision 333). x86-64, ARM64 and
//! RISC-V 64; elsewhere it stops.
//!
//! Files that whoever started the petal had open are closed, all but the three standard ones:
//! an open folder of the system would be a way round every wall above.
//!
//! no_new_privs is set first (aios-petal's setpriv has set it already). Only the
//! C library the standard library already links is used (no outside crates). The exit
//! status is 125 when the petal could not be confined, as aios-petal's.

use std::ffi::CString;
use std::os::unix::process::CommandExt;

extern "C" {
    fn syscall(n: i64, ...) -> i64;
    fn prctl(option: i32, a2: u64, a3: u64, a4: u64, a5: u64) -> i32;
    fn open(path: *const std::os::raw::c_char, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn isatty(fd: i32) -> i32;
}

const SYS_LANDLOCK_CREATE_RULESET: i64 = 444; // the same number on every architecture
const SYS_LANDLOCK_ADD_RULE: i64 = 445;
const SYS_LANDLOCK_RESTRICT_SELF: i64 = 446;
const O_PATH: i32 = 0o10000000;
const O_CLOEXEC: i32 = 0o2000000;
const PR_SET_NO_NEW_PRIVS: i32 = 38;
const PR_SET_SECCOMP: i32 = 22;
const SECCOMP_MODE_FILTER: u64 = 2;

// Landlock's file-system rights (linux/landlock.h)
const FS_EXECUTE: u64 = 1 << 0;
const FS_WRITE_FILE: u64 = 1 << 1;
const FS_READ_FILE: u64 = 1 << 2;
const FS_READ_DIR: u64 = 1 << 3;
const FS_MAKE_CHAR: u64 = 1 << 6;
const FS_MAKE_BLOCK: u64 = 1 << 11;
const FS_TRUNCATE: u64 = 1 << 14;
const FS_IOCTL_DEV: u64 = 1 << 15;

fn die(msg: &str) -> ! {
    eprintln!("aios-confine: {}", msg);
    std::process::exit(125)
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// The file-system rights an ABI version knows: 13 in version 1, REFER in 2, TRUNCATE in
/// 3, IOCTL_DEV in 5.
fn fs_rights(abi: i64) -> u64 {
    let mut all = (1u64 << 13) - 1;
    if abi >= 2 {
        all |= 1 << 13;
    }
    if abi >= 3 {
        all |= FS_TRUNCATE;
    }
    if abi >= 5 {
        all |= FS_IOCTL_DEV;
    }
    all
}

fn landlock(write: &[String], dev: &[String]) {
    let abi = unsafe { syscall(SYS_LANDLOCK_CREATE_RULESET, 0u64, 0u64, 1u32) };
    if abi < 1 {
        let e = errno();
        // ENOSYS (no Landlock in the kernel) or EOPNOTSUPP (switched off at boot)
        if e == 38 || e == 95 {
            eprintln!("aios-confine: this kernel has no Landlock: the petal's mounts alone keep its files read-only");
            return;
        }
        die(&format!("Landlock could not be asked for its version (errno {})", e));
    }
    let handled = fs_rights(abi);
    // struct landlock_ruleset_attr: handled_access_fs, handled_access_net (ABI 4),
    // scoped (ABI 6); the size given says which fields the kernel reads
    let attr: [u64; 3] = [handled, if abi >= 4 { 3 } else { 0 }, if abi >= 6 { 3 } else { 0 }];
    let size = if abi >= 6 { 24 } else if abi >= 4 { 16 } else { 8 };
    let fd = unsafe { syscall(SYS_LANDLOCK_CREATE_RULESET, attr.as_ptr(), size as u64, 0u32) };
    if fd < 0 {
        die(&format!("Landlock refused the ruleset (errno {})", errno()));
    }
    let rule = |path: &str, rights: u64| {
        let c = CString::new(path).unwrap_or_else(|_| die("a path holds a zero byte"));
        let pfd = unsafe { open(c.as_ptr(), O_PATH | O_CLOEXEC) };
        if pfd < 0 {
            die(&format!("{} could not be opened (errno {})", path, errno()));
        }
        // struct landlock_path_beneath_attr is packed: allowed_access (u64), parent_fd (i32)
        let mut beneath = [0u8; 12];
        beneath[..8].copy_from_slice(&(rights & handled).to_ne_bytes());
        beneath[8..].copy_from_slice(&pfd.to_ne_bytes());
        let r = unsafe { syscall(SYS_LANDLOCK_ADD_RULE, fd, 1u32, beneath.as_ptr(), 0u32) };
        let e = errno();
        unsafe { close(pfd) };
        if r != 0 {
            die(&format!("Landlock refused the rule for {} (errno {})", path, e));
        }
    };
    rule("/", FS_EXECUTE | FS_READ_FILE | FS_READ_DIR);
    for d in write {
        rule(d, handled & !(FS_MAKE_CHAR | FS_MAKE_BLOCK));
    }
    for f in dev {
        rule(f, FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE | FS_IOCTL_DEV);
    }
    if unsafe { syscall(SYS_LANDLOCK_RESTRICT_SELF, fd, 0u32) } != 0 {
        die(&format!("Landlock could not be applied (errno {})", errno()));
    }
    unsafe { close(fd as i32) };
}

// Classic BPF, as seccomp runs it
#[repr(C)]
struct Insn {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}
#[repr(C)]
struct Prog {
    len: u16,
    filter: *const Insn,
}
const LD_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
const JEQ: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
const JGE: u16 = 0x35; // BPF_JMP | BPF_JGE | BPF_K
const JSET: u16 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
const RET: u16 = 0x06; // BPF_RET | BPF_K
const ALLOW: u32 = 0x7fff_0000;
const KILL: u32 = 0x8000_0000; // SECCOMP_RET_KILL_PROCESS
const fn fail(errno: u32) -> u32 {
    0x0005_0000 | errno // SECCOMP_RET_ERRNO
}
const EPERM: u32 = 1;
const ENOSYS: u32 = 38;
const EAFNOSUPPORT: u32 = 97;
// CLONE_NEWNS, NEWCGROUP, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET
const NEW_NAMESPACE: u32 = 0x0002_0000 | 0x0200_0000 | 0x0400_0000 | 0x0800_0000 | 0x1000_0000 | 0x2000_0000 | 0x4000_0000;

/// ioctl()s on a terminal that are refused: typing into it (TIOCSTI, TIOCLINUX), taking the
/// foreground from the owner's shell (TIOCSPGRP), leaving or taking a terminal's session
/// (TIOCNOTTY, TIOCSCTTY), another line discipline (TIOCSETD: kernel modules seldom tested),
/// stopping its output or letting it go on (TCXONC: aios-sound's sign needs that; decision 333).
const TERMINAL: [u32; 7] = [0x5412, 0x541C, 0x5410, 0x5422, 0x540E, 0x5423, 0x540A];

/// This machine's (audit architecture, refused calls, clone, clone3, socket, ioctl, setsid).
fn calls() -> (u32, Vec<u32>, u32, u32, u32, u32, u32) {
    if cfg!(target_arch = "x86_64") {
        // ptrace, process_vm_readv/writev, kcmp, kexec_load, kexec_file_load, init_module,
        // finit_module, delete_module, bpf, perf_event_open, userfaultfd, io_uring_setup/
        // enter/register, add_key, request_key, keyctl, mount, umount2, pivot_root, chroot,
        // unshare, setns, open_tree, move_mount, fsopen, fsconfig, fsmount, fspick,
        // mount_setattr, open_by_handle_at, name_to_handle_at, personality, swapon, swapoff,
        // reboot, settimeofday, clock_settime, adjtimex, clock_adjtime, sethostname,
        // setdomainname, acct, quotactl, syslog, iopl, ioperm, fanotify_init, vhangup, uselib
        let deny = vec![101, 310, 311, 312, 246, 320, 175, 313, 176, 321, 298, 323, 425, 426, 427, 248, 249, 250,
                        165, 166, 155, 161, 272, 308, 428, 429, 430, 431, 432, 433, 442, 304, 303, 135, 167, 168,
                        169, 164, 227, 159, 305, 170, 171, 163, 179, 103, 172, 173, 300, 153, 134];
        (0xC000_003E, deny, 56, 435, 41, 16, 112)
    } else if cfg!(target_arch = "aarch64") || cfg!(target_arch = "riscv64") {
        // the generic table (asm-generic/unistd.h), in the same order as above (no iopl,
        // ioperm or uselib here)
        let deny = vec![117, 270, 271, 272, 104, 294, 105, 273, 106, 280, 241, 282, 425, 426, 427, 217, 218, 219,
                        40, 39, 41, 51, 97, 268, 428, 429, 430, 431, 432, 433, 442, 265, 264, 92, 224, 225,
                        142, 170, 112, 171, 266, 161, 162, 89, 60, 116, 262, 58];
        let arch = if cfg!(target_arch = "aarch64") { 0xC000_00B7 } else { 0xC000_00F3 };
        (arch, deny, 220, 435, 198, 29, 157)
    } else {
        die("no seccomp filter is written for this architecture yet")
    }
}

fn seccomp() {
    let (arch, deny, clone, clone3, socket, ioctl, setsid) = calls();
    let ins = |code, jt, jf, k| Insn { code, jt, jf, k };
    let mut f = vec![
        ins(LD_ABS, 0, 0, 4), // seccomp_data.arch
        ins(JEQ, 1, 0, arch),
        ins(RET, 0, 0, KILL),
        ins(LD_ABS, 0, 0, 0), // seccomp_data.nr
    ];
    if cfg!(target_arch = "x86_64") {
        // x32 calls (bit 30) would get round the numbers below
        f.push(ins(JGE, 0, 1, 0x4000_0000));
        f.push(ins(RET, 0, 0, KILL));
    }
    for n in deny {
        f.push(ins(JEQ, 0, 1, n));
        f.push(ins(RET, 0, 0, fail(EPERM)));
    }
    f.push(ins(JEQ, 0, 1, clone3));
    f.push(ins(RET, 0, 0, fail(ENOSYS)));
    // clone(flags, ...): flags is the first argument on all three (its low 32 bits
    // hold every namespace flag)
    f.push(ins(JEQ, 0, 3, clone));
    f.push(ins(LD_ABS, 0, 0, 16)); // seccomp_data.args[0], low half (little-endian)
    f.push(ins(JSET, 0, 1, NEW_NAMESPACE));
    f.push(ins(RET, 0, 0, fail(EPERM)));
    // socket(family, ...): Unix (1) only
    f.push(ins(LD_ABS, 0, 0, 0));
    f.push(ins(JEQ, 0, 3, socket));
    f.push(ins(LD_ABS, 0, 0, 16));
    f.push(ins(JEQ, 1, 0, 1));
    f.push(ins(RET, 0, 0, fail(EAFNOSUPPORT)));
    // ioctl(file, call, ...): the call is the low half of the second argument, all that the
    // kernel itself reads of it
    f.push(ins(LD_ABS, 0, 0, 0));
    f.push(ins(JEQ, 0, 6 + TERMINAL.len() as u8, ioctl));
    f.push(ins(LD_ABS, 0, 0, 24)); // seccomp_data.args[1], low half
    // 0x4B00 to 0x4BFF (linux/kd.h) and 0x5600 to 0x56FF (linux/vt.h)
    for (i, first) in [0x4B00, 0x5600].into_iter().enumerate() {
        f.push(ins(JGE, 0, 1, first));
        f.push(ins(JGE, 0, 2 - 2 * i as u8 + TERMINAL.len() as u8, first + 0x100));
    }
    for (i, call) in TERMINAL.iter().enumerate() {
        let left = (TERMINAL.len() - 1 - i) as u8;
        f.push(ins(JEQ, left, (left == 0) as u8, *call));
    }
    f.push(ins(RET, 0, 0, fail(EPERM)));
    // setsid(), when the petal has a terminal: outside the terminal's session the kernel
    // lets a background program read what the owner types
    if (0..3).any(|fd| unsafe { isatty(fd) } == 1) {
        f.push(ins(LD_ABS, 0, 0, 0));
        f.push(ins(JEQ, 0, 1, setsid));
        f.push(ins(RET, 0, 0, fail(EPERM)));
    }
    f.push(ins(RET, 0, 0, ALLOW));
    let prog = Prog { len: f.len() as u16, filter: f.as_ptr() };
    if unsafe { prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog as *const Prog as u64, 0, 0) } != 0 {
        die(&format!("the seccomp filter could not be applied (errno {})", errno()));
    }
}

/// Closes every open file but standard input, output and error.
fn close_the_rest() {
    // close_range (Linux 5.9; the same number everywhere); an older kernel: one by one
    if unsafe { syscall(436, 3u32, u32::MAX, 0u32) } == 0 {
        return;
    }
    let open: Vec<i32> = match std::fs::read_dir("/proc/self/fd") {
        Ok(d) => d.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect(),
        Err(e) => die(&format!("the open files could not be listed ({})", e)),
    };
    for fd in open.into_iter().filter(|fd| *fd > 2) {
        unsafe { close(fd) };
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut write, mut dev) = (vec![], vec![]);
    let mut i = 0;
    while i < args.len() && args[i] != "--" {
        let value = args.get(i + 1).filter(|v| v.starts_with('/')).unwrap_or_else(|| die(&format!("{} needs an absolute path", args[i])));
        match args[i].as_str() {
            "--write" => write.push(value.clone()),
            "--dev" => dev.push(value.clone()),
            other => die(&format!("unknown option {}", other)),
        }
        i += 2;
    }
    if i + 1 >= args.len() {
        die("usage: aios-confine [--write DIR]... [--dev FILE]... -- PROGRAM [ARGS...]");
    }
    if unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        die("no_new_privs could not be set");
    }
    close_the_rest();
    landlock(&write, &dev);
    seccomp();
    let e = std::process::Command::new(&args[i + 1]).args(&args[i + 2..]).exec();
    die(&format!("{} could not be run ({})", args[i + 1], e))
}
