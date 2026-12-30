//! aios-sound - the calls to the sound card that Nunn cannot make (decisions 330 to 333),
//! through the kernel's own interface, /dev/snd: no library, no crates.
//!
//!     aios-sound play FILE.wav
//!     aios-sound record SECONDS WHO TO
//!
//! `play` plays a PCM WAV file (8 to 32 bits) at a volume one can hear, never the loudest.
//!
//! `record` gives 16,000 samples a second, mono, 16-bit, whatever the card gives. TO is a
//! file that does not exist yet, written as a WAV only when all SECONDS are over (stopped
//! before that, nothing is kept), or a Unix socket that somebody listens at (aios-mic): that
//! one gets "ok" and a new line, then the samples as they come, each 800 of them (0.05 s)
//! with a new line after them; or one line that says why not.
//!
//! The microphone and the sign on the screen are one program, on purpose: the sign is drawn
//! before the microphone opens, again ten times a second for as long as it is open, on the
//! text screen that is being looked at; if it cannot be drawn, or something else keeps
//! covering it, the microphone closes. For most of each tenth of a second nothing else may
//! write to that screen, so no app can black it out in between. The time limit is kept here
//! too, by the clock.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

extern "C" {
    fn ioctl(fd: i32, call: std::os::raw::c_ulong, ...) -> i32;
    fn signal(n: i32, f: usize) -> usize;
}
const O_NONBLOCK: i32 = 0o4000;
const O_NOCTTY: i32 = 0o400;
const EAGAIN: i32 = 11;
const EPIPE: i32 = 32;

type Res<T> = Result<T, String>;

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::SeqCst);
}

/// One ioctl with a pointer (0: none); the error is the kernel's number.
fn call(f: &File, n: u32, p: *mut u8) -> Result<(), i32> {
    match unsafe { ioctl(f.as_raw_fd(), n as _, p) } {
        r if r < 0 => Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0)),
        _ => Ok(()),
    }
}
fn get32(b: &[u8], at: usize) -> u32 {
    u32::from_ne_bytes(b[at..at + 4].try_into().unwrap())
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_ne_bytes());
}

// ------------------------------------------------------------------ choosing the card

/// The kernel's list of what can play or record ("01-00: name : name : playback 1"): a USB
/// one first (somebody plugged it in), one that only leads to a screen (HDMI) last.
fn choose(list: &str, way: &str, usb: impl Fn(u32) -> bool) -> Option<(u32, u32)> {
    list.lines()
        .filter(|l| l.split(": ").skip(1).any(|w| w.trim_start().starts_with(way)))
        .filter_map(|l| {
            let (card, dev) = l.split(':').next()?.split_once('-')?;
            let (card, dev) = (card.trim().parse().ok()?, dev.trim().parse().ok()?);
            let digital = ["HDMI", "Digital", "DisplayPort", "IEC958", "SPDIF"].iter().any(|w| l.contains(w));
            Some((if digital { 2 } else { !usb(card) as u32 }, card, dev))
        })
        .min()
        .map(|(_, c, d)| (c, d))
}

fn card(way: &str) -> Res<(u32, u32)> {
    let list = std::fs::read_to_string("/proc/asound/pcm").unwrap_or_default();
    choose(&list, way, |c| std::path::Path::new(&format!("/proc/asound/card{}/usbid", c)).exists())
        .ok_or_else(|| format!("AIOS sees no {} on this computer", if way == "playback" { "loudspeaker" } else { "microphone" }))
}

// ------------------------------------------------------------------ the card's own controls

/// What to do with a control, by its name (the kernel's fixed names).
#[derive(Debug, PartialEq)]
enum Set {
    Part(i64, i64), // of its range, for switches: on when not 0
    Boost,          // one step above the lowest
    Microphone,     // a choice between inputs
    First,          // a choice whose first item is "off"
}

/// What a control has to be set to; `master`: the card has one volume over the others.
fn wanted(name: &str, way: &str, master: bool) -> Option<Set> {
    // (what the card itself is playing must never be what is recorded, nor the microphone
    // be sent to the loudspeaker)
    let mixed = ["Mix", "Loopback", "What U Hear"].iter().any(|w| name.contains(w));
    if name == "Loopback Mixing" {
        return Some(Set::First);
    }
    if way == "capture" {
        if name == "Capture Source" || name == "Input Source" {
            return Some(Set::Microphone);
        }
        if name.ends_with("Capture Volume") || name.ends_with("Capture Switch") {
            return Some(if mixed { Set::Part(0, 1) } else { Set::Part(3, 4) });
        }
        return name.ends_with("Boost Volume").then_some(Set::Boost);
    }
    if !(name.ends_with("Playback Volume") || name.ends_with("Playback Switch")) || name.contains("IEC958") {
        return None;
    }
    let input = ["Mic", "CD", "Beep", "Aux"].iter().any(|w| name.contains(w)) || (name.contains("Line") && !name.contains("Line Out"));
    Some(if mixed || input {
        Set::Part(0, 1)
    } else if master && !name.starts_with("Master") {
        Set::Part(1, 1)
    } else {
        Set::Part(3, 4)
    })
}

/// Every control of the card's mixer, by name (the first 64 bytes name it to the kernel).
fn controls(ctl: &File) -> Vec<(String, Vec<u8>)> {
    let mut list = [0u64; 10]; // struct snd_ctl_elem_list
    let b = |l: &mut [u64; 10]| l.as_mut_ptr() as *mut u8;
    if call(ctl, 0xc050_5510, b(&mut list)).is_err() {
        return vec![];
    }
    let count = (list[1] >> 32) as usize;
    let mut ids = vec![0u8; 64 * count.max(1)];
    list[0] = (count as u64) << 32; // offset 0, room for `count`
    list[2] = ids.as_mut_ptr() as u64;
    if call(ctl, 0xc050_5510, b(&mut list)).is_err() {
        return vec![];
    }
    ids.chunks_exact(64)
        .filter(|id| get32(id, 4) == 2) // the mixer's
        .map(|id| (text(&id[16..60]), id.to_vec()))
        .collect()
}
fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]).to_string()
}

/// Sets the card so that it can be heard, or hears; gives whether a volume was there to set.
/// `on` false: only shuts the microphone's own switches again.
fn mixer(card: u32, way: &str, on: bool) -> Res<bool> {
    let path = format!("/dev/snd/controlC{}", card);
    let ctl = OpenOptions::new().read(true).write(true).open(&path).map_err(|e| format!("{} does not open ({})", path, e))?;
    let all = controls(&ctl);
    let master = all.iter().any(|(n, _)| n == "Master Playback Volume");
    let mut volume = false;
    for (name, id) in &all {
        let Some(set) = wanted(name, way, master) else { continue };
        if !on && !name.ends_with("Capture Switch") {
            continue;
        }
        let mut info = [0u64; 34]; // struct snd_ctl_elem_info
        let info = unsafe { std::slice::from_raw_parts_mut(info.as_mut_ptr() as *mut u8, 272) };
        info[..64].copy_from_slice(id);
        if call(&ctl, 0xc110_5511, info.as_mut_ptr()).is_err() || get32(info, 68) & 0x102 != 2 {
            continue; // cannot be written, or does nothing now
        }
        let (kind, count) = (get32(info, 64), get32(info, 72) as usize);
        let long = |at: usize| i64::from_ne_bytes(info[at..at + 8].try_into().unwrap());
        let mut value = [0u64; 153]; // struct snd_ctl_elem_value
        let value = unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr() as *mut u8, 1224) };
        value[..64].copy_from_slice(id);
        if kind == 3 {
            if call(&ctl, 0xc4c8_5512, value.as_mut_ptr()).is_err() {
                continue;
            }
            let now = get32(value, 72);
            let mut names = vec![];
            for item in 0..get32(info, 80) {
                put32(info, 84, item);
                names.push(if call(&ctl, 0xc110_5511, info.as_mut_ptr()).is_ok() { text(&info[88..152]) } else { String::new() });
            }
            let item = match set {
                Set::First => 0,
                Set::Microphone => input(&names, now)?,
                _ => continue,
            };
            for i in 0..count.min(128) {
                put32(value, 72 + 4 * i, item);
            }
        } else if kind == 1 || kind == 2 {
            let (low, high) = if kind == 1 { (0, 1) } else { (long(80), long(88)) };
            let v = match set {
                _ if !on => 0,
                Set::Part(0, _) => low,
                Set::Part(..) if kind == 1 => 1,
                Set::Part(a, b) => low + (high - low) * a / b,
                Set::Boost if high - low >= 2 => low + 1,
                _ => continue,
            };
            volume |= kind == 2 && matches!(set, Set::Part(1.., _));
            for i in 0..count.min(128) {
                value[72 + 8 * i..80 + 8 * i].copy_from_slice(&v.to_ne_bytes());
            }
        } else {
            continue;
        }
        let _ = call(&ctl, 0xc4c8_5513, value.as_mut_ptr());
    }
    Ok(volume)
}

/// Which input to record: the one that is chosen, if it is a microphone, or the first that
/// is one, or a line input; never the card's own output.
fn input(names: &[String], now: u32) -> Res<u32> {
    let mic = |n: &str| n.contains("Mic");
    if names.get(now as usize).map_or(false, |n| mic(n)) {
        return Ok(now);
    }
    names.iter().position(|n| mic(n))
        .or_else(|| names.iter().position(|n| n.contains("Line")))
        .map(|i| i as u32)
        .ok_or_else(|| "this sound card has no microphone input".into())
}

// ------------------------------------------------------------------ the stream of samples

struct Stream {
    f: File,
    rate: u32,
    channels: usize,
    width: usize, // bytes in one sample: 2, 3 or 4 (little-endian)
    period: usize,
}

/// struct snd_pcm_hw_params: three masks, then twelve ranges at 260, 12 bytes each.
fn ask(format: u32, rate: u32, channels: u32) -> [u64; 76] {
    let mut words = [0u64; 76];
    let p = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, 608) };
    p[4..260].fill(0xff);
    for (at, bit) in [(4, 3), (36, format)] {
        // interleaved read and write; the format
        p[at..at + 32].fill(0);
        put32(p, at + 4 * (bit as usize / 32), 1 << (bit % 32));
    }
    for i in 0..12 {
        // (channels, rate, period and buffer in microseconds; the rest: whatever fits)
        let (low, high) = match i {
            2 => (channels, channels),
            3 => (rate, rate),
            4 => (5_000, 100_000),
            8 => (100_000, 500_000),
            _ => (0, u32::MAX),
        };
        put32(p, 260 + 12 * i, low);
        put32(p, 264 + 12 * i, high);
    }
    put32(p, 512, u32::MAX); // rmask: look at everything
    words
}

fn open(card: u32, dev: u32, way: &str) -> Res<Stream> {
    let path = format!("/dev/snd/pcmC{}D{}{}", card, dev, if way == "capture" { "c" } else { "p" });
    let f = OpenOptions::new().read(way == "capture").write(way != "capture").custom_flags(O_NONBLOCK).open(&path)
        .map_err(|e| match e.raw_os_error() {
            Some(EAGAIN) | Some(16) => "the sound card is in use by something else".to_string(),
            _ => format!("{} does not open ({})", path, e),
        })?;
    // what nearly every card can do comes first; formats S16_LE, S32_LE, S24_3LE
    for rate in [48000, 44100, 16000, 32000, 96000, 8000] {
        for channels in [2, 1, 4] {
            for (format, width) in [(2, 2), (10, 4), (32, 3)] {
                let mut p = ask(format, rate, channels);
                if call(&f, 0xc260_4111, p.as_mut_ptr() as *mut u8).is_ok() {
                    call(&f, 0x4140, std::ptr::null_mut()).map_err(|e| format!("the sound card does not get ready (error {})", e))?;
                    let b = unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, 608) };
                    return Ok(Stream { f, rate, channels: channels as usize, width, period: get32(b, 260 + 12 * 5).max(1) as usize });
                }
            }
        }
    }
    Err("the sound card offers no kind of sound AIOS knows".into())
}

impl Stream {
    /// Moves up to `frames` frames; 0 when the card has nothing (or no room) just now.
    fn go(&self, n: u32, buf: &mut [u8], frames: usize) -> Res<usize> {
        let mut x = [0u64, buf.as_mut_ptr() as u64, frames as u64]; // struct snd_xferi
        match call(&self.f, n, x.as_mut_ptr() as *mut u8) {
            Ok(()) => Ok(x[0] as usize),
            Err(EAGAIN) => Ok(0),
            // the card ran dry (or over) because this computer was busy: go on from here
            Err(EPIPE) => {
                call(&self.f, 0x4140, std::ptr::null_mut()).map_err(|e| format!("the sound card stopped (error {})", e))?;
                if n == READ {
                    let _ = call(&self.f, 0x4142, std::ptr::null_mut());
                }
                Ok(0)
            }
            Err(e) => Err(format!("the sound card stopped (error {})", e)),
        }
    }
}
const READ: u32 = 0x8018_4151;
const WRITE: u32 = 0x4018_4150;

fn sample(b: &[u8]) -> f32 {
    // the top bytes of a 32-bit number, whatever the width; 8-bit WAV counts from 128
    match b.len() {
        1 => (b[0] as f32 - 128.0) / 128.0,
        2 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
        3 => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2147483648.0,
        _ => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
    }
}
fn short(x: f32) -> i16 {
    (x * 32767.0).round().clamp(-32768.0, 32767.0) as i16
}

/// Another number of samples a second: each new sample is the old ones around it, weighed by
/// a windowed sinc that lets nothing through above half the lower rate.
struct Resample {
    up: u64,
    down: u64,
    n: u64,        // samples given so far
    first: u64,    // which input sample old[0] is (HALF silent ones come before the first)
    old: Vec<f32>,
    half: usize,
    weights: Vec<Vec<f32>>, // for each place between two input samples, made when needed
}
impl Resample {
    fn new(from: u32, to: u32) -> Resample {
        let (mut a, mut b) = (from as u64, to as u64);
        while b > 0 {
            (a, b) = (b, a % b);
        }
        let (up, down) = (to as u64 / a, from as u64 / a);
        let half = (16.0 * (from as f64 / to as f64).max(1.0)).ceil() as usize;
        Resample { up, down, n: 0, first: 0, old: vec![0.0; half], half, weights: vec![vec![]; up as usize] }
    }
    fn push(&mut self, new: &[f32]) -> Vec<f32> {
        if self.up == self.down {
            return new.to_vec();
        }
        self.old.extend_from_slice(new);
        let mut out = vec![];
        loop {
            // old[at .. at + 2 half] are the samples around this one
            let at = (self.n * self.down / self.up - self.first) as usize + 1;
            if at + 2 * self.half > self.old.len() {
                break;
            }
            let phase = (self.n * self.down % self.up) as usize;
            if self.weights[phase].is_empty() {
                let cut = (self.up as f64 / self.down as f64).min(1.0) * 0.92;
                let w: Vec<f64> = (0..2 * self.half).map(|i| {
                    let x = i as f64 + 1.0 - self.half as f64 - phase as f64 / self.up as f64;
                    let y = std::f64::consts::PI * x * cut;
                    let sinc = if y.abs() < 1e-9 { 1.0 } else { y.sin() / y };
                    sinc * (0.5 + 0.5 * (std::f64::consts::PI * x / self.half as f64).cos())
                }).collect();
                let sum: f64 = w.iter().sum();
                self.weights[phase] = w.iter().map(|x| (x / sum) as f32).collect();
            }
            out.push(self.old[at..].iter().zip(&self.weights[phase]).map(|(a, b)| a * b).sum());
            self.n += 1;
        }
        // forget what no later sample needs
        let gone = ((self.n * self.down / self.up - self.first) as usize).min(self.old.len());
        self.old.drain(..gone);
        self.first += gone as u64;
        out
    }
}

// ------------------------------------------------------------------ the sign on the screen

const TICK: Duration = Duration::from_millis(100);
/// How long of each tick programs may write to the screen; the rest of it the sign stands.
const WINDOW: Duration = Duration::from_millis(15);

/// The top line of the text screen that is being looked at, written into the screen's own
/// memory (/dev/vcsa), where no program's escape codes or scrolling region matter.
struct Sign {
    who: String,
    screen: File,
    last: Vec<u8>,    // the characters as last drawn
    shown_on: String, // the screen they were drawn on
    hidden: u32,
    held: Option<File>, // the screen on which programs' writing waits just now
    serial: Option<File>, // where the owner looks when it is not the screen
}

fn looked_at() -> String {
    std::fs::read_to_string("/sys/class/tty/tty0/active").unwrap_or_default().trim().to_string()
}

impl Sign {
    fn new(who: &str) -> Res<Sign> {
        let who: String = who.chars().filter(|c| c.is_ascii_alphanumeric() || " -.".contains(*c)).take(24).collect();
        let screen = OpenOptions::new().read(true).write(true).open("/dev/vcsa")
            .map_err(|e| format!("the sign cannot be shown on the screen ({}), so the microphone stays closed", e))?;
        let consoles = std::fs::read_to_string("/sys/class/tty/console/active").unwrap_or_default();
        let serial = consoles.split_whitespace().last().filter(|c| !c.starts_with("tty0"))
            .and_then(|c| OpenOptions::new().write(true).open(format!("/dev/{}", c)).ok());
        let mut s = Sign { who, screen, last: vec![], shown_on: String::new(), hidden: 0, held: None, serial };
        if let Some(f) = &mut s.serial {
            let _ = write!(f, "\r\n*** MICROPHONE OPEN: {} is listening ***\r\n", s.who);
        }
        Ok(s)
    }

    /// Lets programs write to the screen (they wait meanwhile, and lose nothing), or not.
    fn hold(&mut self, on: bool) {
        // (TCXONC: 0 stops the output of a terminal, 1 lets it go on)
        if let Some(tty) = self.held.take() {
            let _ = call(&tty, 0x540a, 1 as *mut u8);
        }
        if on {
            self.held = OpenOptions::new().read(true).write(true).custom_flags(O_NOCTTY | O_NONBLOCK).open(format!("/dev/{}", looked_at())).ok();
            if let Some(tty) = &self.held {
                let _ = call(tty, 0x540a, std::ptr::null_mut());
            }
        }
    }

    /// Whether the last sign is still there, then the new one; an error closes the microphone.
    fn show(&mut self, left: u64, tick: u64) -> Res<()> {
        let bad = |e| format!("the sign cannot be shown on the screen ({}), so the microphone was closed", e);
        self.hold(true);
        if let Ok(tty) = File::open("/dev/tty0") {
            let mut mode = 0u64;
            // graphics hide the text screen; and a screen that was blanked is lit again
            if call(&tty, 0x4b3b, &mut mode as *mut u64 as *mut u8).is_ok() && mode as u32 != 0 {
                return Err("something covers the text screen, so the microphone was closed".into());
            }
            let _ = call(&tty, 0x541c, [4u8].as_mut_ptr());
            // the ordinary colours: a program could have made the sign black on black
            #[rustfmt::skip]
            let mut colours: [u8; 48] = [0,0,0, 170,0,0, 0,170,0, 170,85,0, 0,0,170, 170,0,170, 0,170,170, 170,170,170,
                85,85,85, 255,85,85, 85,255,85, 255,255,85, 85,85,255, 255,85,255, 85,255,255, 255,255,255];
            let _ = call(&tty, 0x4b71, colours.as_mut_ptr());
        }
        let on = looked_at();
        let mut head = [0u8; 4];
        self.screen.seek(SeekFrom::Start(0)).and_then(|_| self.screen.read_exact(&mut head)).map_err(bad)?;
        let columns = head[1] as usize;
        if on == self.shown_on && self.last.len() == columns {
            let mut now = vec![0u8; 2 * columns];
            self.screen.read_exact(&mut now).map_err(bad)?;
            // (a line or two scrolled past is nobody hiding it; covered most of the time is)
            if now.iter().step_by(2).eq(self.last.iter()) {
                self.hidden = self.hidden.saturating_sub(1);
            } else {
                self.hidden += 1;
                if self.hidden >= 15 {
                    return Err("something kept covering the sign on the screen, so the microphone was closed".into());
                }
            }
        }
        let line = format!(" *** MICROPHONE OPEN: {} is listening, {} s left *** ", self.who, left);
        self.last = line.bytes().chain(std::iter::repeat(b' ')).take(columns).collect();
        self.shown_on = on;
        // white on red and black on white in turn, so that no one pair of colours hides it
        let colour = if tick / 5 % 2 == 0 { 0x4f } else { 0x70 };
        let cells: Vec<u8> = self.last.iter().flat_map(|c| [*c, colour]).collect();
        self.screen.seek(SeekFrom::Start(4)).and_then(|_| self.screen.write_all(&cells)).map_err(bad)
    }
}

impl Drop for Sign {
    fn drop(&mut self) {
        self.hold(false);
        // taken off every screen it was drawn on
        for n in 1..=63 {
            let Ok(mut f) = OpenOptions::new().read(true).write(true).open(format!("/dev/vcsa{}", n)) else { continue };
            let mut head = [0u8; 4];
            if f.read_exact(&mut head).is_err() {
                continue;
            }
            let mut line = vec![0u8; 2 * head[1] as usize];
            if f.read_exact(&mut line).is_ok() && line.iter().step_by(2).copied().collect::<Vec<u8>>().starts_with(b" *** MICROPHONE OPEN: ") {
                line = [b' ', 7].repeat(head[1] as usize);
                let _ = f.seek(SeekFrom::Start(4)).and_then(|_| f.write_all(&line));
            }
        }
        if let Some(f) = &mut self.serial {
            let _ = write!(f, "\r\n*** microphone closed ***\r\n");
        }
    }
}

// ------------------------------------------------------------------ recording

/// Shuts the microphone's own switch again, however the recording ended.
struct Shut(u32);
impl Drop for Shut {
    fn drop(&mut self) {
        let _ = mixer(self.0, "capture", false);
    }
}

fn record(seconds: u64, who: &str, mut take: impl FnMut(&[i16]) -> Res<()>, ready: impl FnOnce() -> Res<()>) -> Res<()> {
    let (c, d) = card("capture")?;
    let s = open(c, d, "capture")?;
    // the sign first: nothing is heard without it
    let mut sign = Sign::new(who)?;
    sign.show(seconds, 0)?;
    let _shut = Shut(c);
    mixer(c, "capture", true)?;
    ready()?;
    call(&s.f, 0x4142, std::ptr::null_mut()).map_err(|e| format!("the microphone does not start (error {})", e))?;
    let start = Instant::now();
    let limit = Duration::from_secs(seconds);
    let mut left = seconds as usize * 16000;
    let mut resample = Resample::new(s.rate, 16000);
    let frame = s.channels * s.width;
    let mut buf = vec![0u8; s.period * frame];
    let (mut tick, mut heard) = (0, Instant::now());
    while left > 0 && !STOP.load(Ordering::SeqCst) {
        let past = start.elapsed();
        // (the last samples come out of the card a moment after they were heard)
        if past >= limit + Duration::from_millis(500) {
            break;
        }
        if past.as_millis() as u64 / TICK.as_millis() as u64 > tick {
            tick = past.as_millis() as u64 / TICK.as_millis() as u64;
            sign.show((limit.saturating_sub(past).as_millis() as u64).div_ceil(1000), tick)?;
        } else if sign.held.is_some() && past.as_millis() % TICK.as_millis() >= (TICK - WINDOW).as_millis() {
            sign.hold(false);
        }
        let got = s.go(READ, &mut buf, s.period)?;
        if got == 0 {
            if heard.elapsed() > Duration::from_secs(3) {
                return Err("the microphone gives no sound at all".into());
            }
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        heard = Instant::now();
        // the first two channels together (on a stereo microphone they are left and right)
        let ears = s.channels.min(2);
        let mono: Vec<f32> = buf[..got * frame].chunks_exact(frame)
            .map(|f| f.chunks_exact(s.width).take(ears).map(sample).sum::<f32>() / ears as f32).collect();
        let mut out: Vec<i16> = resample.push(&mono).into_iter().map(short).collect();
        out.truncate(left);
        left -= out.len();
        take(&out)?;
    }
    if STOP.load(Ordering::SeqCst) {
        return Err("stopped: nothing was kept".into());
    }
    Ok(())
}

fn bytes(s: &[i16]) -> Vec<u8> {
    s.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn record_file(seconds: u64, who: &str, path: &str) -> Res<String> {
    if std::fs::symlink_metadata(path).is_ok() {
        return Err(format!("{} is there already, and a recording never replaces a file: give another name", path));
    }
    let folder = std::path::Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    if !folder.is_dir() {
        return Err(format!("there is no folder {}", folder.display()));
    }
    let mut all: Vec<i16> = vec![];
    record(seconds, who, |s| { all.extend_from_slice(s); Ok(()) }, || Ok(()))?;
    let n = 2 * all.len() as u32;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + n).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(16000u32.to_le_bytes());
    wav.extend(32000u32.to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend(n.to_le_bytes());
    wav.extend(bytes(&all));
    // (create_new: a file or link made meanwhile is not written over either)
    OpenOptions::new().write(true).create_new(true).mode(0o600).open(path).and_then(|mut f| f.write_all(&wav))
        .map_err(|e| format!("{} could not be written ({})", path, e))?;
    let peak = all.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0) as f32 / 327.68;
    Ok(format!("recorded {:.1} s in {}; the loudest moment was {:.0} % of the most it can hold{}", all.len() as f32 / 16000.0, path, peak,
               if peak < 0.5 { ": that is silence, so perhaps not the right microphone" } else { "" }))
}

fn record_socket(seconds: u64, who: &str, path: &str) -> Res<String> {
    let to = UnixStream::connect(path).map_err(|e| format!("nobody listens at {} ({})", path, e))?;
    // a listener that does not take the sound must not hold the microphone open
    to.set_write_timeout(Some(Duration::from_secs(1))).map_err(|e| e.to_string())?;
    let gone = |_| "the listener went away".to_string();
    let (mut frame, mut begun) = (vec![], false);
    let r = record(seconds, who, |s| {
        for x in s {
            frame.extend_from_slice(&x.to_le_bytes());
            if frame.len() == 1600 {
                frame.push(b'\n');
                (&to).write_all(&frame).map_err(gone)?;
                frame.clear();
            }
        }
        Ok(())
    }, || {
        begun = true;
        (&to).write_all(b"ok\n").map_err(gone)
    });
    // (once there is sound on the connection its end says enough)
    if let (Err(e), false) = (&r, begun) {
        let _ = writeln!(&to, "{}", e);
    }
    r.map(|_| "done".into())
}

// ------------------------------------------------------------------ playing

/// A PCM WAV file: (samples a second, the channels, each -1 to 1).
fn read_wav(b: &[u8]) -> Res<(u32, Vec<Vec<f32>>)> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("this is not a WAV file".into());
    }
    let short_at = |f: &[u8], i: usize| u16::from_le_bytes([f[i], f[i + 1]]) as usize;
    let (mut at, mut format) = (12, None);
    while at + 8 <= b.len() {
        let n = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &b[at + 8..(at + 8).saturating_add(n).min(b.len())];
        if &b[at..at + 4] == b"fmt " && body.len() >= 16 {
            // 1: PCM; 0xFFFE: PCM in the longer form, when its own field says so
            let kind = if short_at(body, 0) == 0xfffe && body.len() >= 26 { short_at(body, 24) } else { short_at(body, 0) };
            format = Some((kind, short_at(body, 2), u32::from_le_bytes(body[4..8].try_into().unwrap()), short_at(body, 14)));
        } else if &b[at..at + 4] == b"data" {
            let Some((1, channels @ 1..=32, rate @ 4000..=384000, bits @ (8 | 16 | 24 | 32))) = format else {
                return Err("AIOS plays PCM WAV files of 8, 16, 24 or 32 bits".into());
            };
            let width = bits / 8;
            let mut out = vec![vec![]; channels.min(2)];
            for f in body.chunks_exact(width * channels) {
                for (c, o) in out.iter_mut().enumerate() {
                    o.push(sample(&f[c * width..(c + 1) * width]));
                }
            }
            return if out[0].is_empty() { Err("there is no sound in this file".into()) } else { Ok((rate, out)) };
        }
        at = (at + 8).saturating_add(n).saturating_add(n & 1);
    }
    Err("there is no sound in this file".into())
}

fn play(path: &str) -> Res<String> {
    let b = std::fs::read(path).map_err(|e| format!("{} cannot be read ({})", path, e))?;
    let (rate, sound) = read_wav(&b).map_err(|e| format!("{}: {}", path, e))?;
    let seconds = sound[0].len() as f32 / rate as f32;
    let (c, d) = card("playback")?;
    let s = open(c, d, "playback")?;
    // a card without a volume of its own: the samples are made quieter instead
    let part = if mixer(c, "playback", true)? { 1.0 } else { 0.35 };
    let channels: Vec<Vec<f32>> = sound.iter().map(|x| {
        let mut r = Resample::new(rate, s.rate);
        let mut y = r.push(x);
        y.extend(r.push(&vec![0.0; r.half + 1])); // the last samples, out of the filter
        y
    }).collect();
    // (silence to the end of the last period: some cards give the end of it only in whole ones)
    let frames = channels[0].len().next_multiple_of(s.period);
    let mut out = Vec::with_capacity(frames * s.channels * s.width);
    for i in 0..frames {
        for ch in 0..s.channels {
            // (one channel goes to both sides; the card's third and fourth stay silent)
            let x = if ch < 2 { channels[ch.min(channels.len() - 1)].get(i).copied().unwrap_or(0.0) * part } else { 0.0 };
            let v = (short(x) as i32) << 16;
            out.extend_from_slice(&v.to_le_bytes()[4 - s.width..]);
        }
    }
    let frame = s.channels * s.width;
    let (mut at, mut moved) = (0, Instant::now());
    while at < out.len() {
        if STOP.load(Ordering::SeqCst) {
            return Err("stopped".into()); // (the kernel drops what is left when the file closes)
        }
        let got = s.go(WRITE, &mut out[at..], (frames - at / frame).min(s.period))?;
        if got > 0 {
            at += got * frame;
            moved = Instant::now();
        } else if moved.elapsed() > Duration::from_secs(3) {
            return Err("the sound card does not play".into());
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    // the last half second is still in the card
    while !STOP.load(Ordering::SeqCst) && moved.elapsed() < Duration::from_secs(3) {
        match call(&s.f, 0x4144, std::ptr::null_mut()) {
            Err(EAGAIN) => std::thread::sleep(Duration::from_millis(10)),
            _ => break,
        }
    }
    Ok(format!("played {:.1} s", seconds))
}

fn main() {
    for n in [1, 2, 15] {
        unsafe { signal(n, stop as extern "C" fn(i32) as usize) };
    }
    let a: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = a.iter().map(|x| x.as_str()).collect();
    let r = match a[..] {
        ["play", path] => play(path),
        ["record", seconds, who, to] => match seconds.parse() {
            Ok(n @ 1..=600) => match std::fs::metadata(to) {
                Ok(m) if m.file_type().is_socket() => record_socket(n, who, to),
                _ => record_file(n, who, to),
            },
            _ => Err("a recording takes a whole number of seconds, 1 to 600".into()),
        },
        _ => Err("usage: aios-sound play FILE.wav | aios-sound record SECONDS WHO TO".into()),
    };
    match r {
        Ok(said) => println!("{}", said),
        Err(why) => {
            eprintln!("aios-sound: {}", why);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_right_card() {
        let laptop = "00-03: HDMI 0 : HDMI 0 : playback 1\n01-00: ALC269VC Analog : ALC269VC Analog : playback 1 : capture 1\n";
        assert_eq!(choose(laptop, "playback", |_| false), Some((1, 0)));
        assert_eq!(choose(laptop, "capture", |_| false), Some((1, 0)));
        let usb = format!("{}02-00: USB Audio : USB Audio : playback 1 : capture 1\n", laptop);
        assert_eq!(choose(&usb, "capture", |c| c == 2), Some((2, 0)));
        assert_eq!(choose("00-03: HDMI 0 : HDMI 0 : playback 1\n", "playback", |_| false), Some((0, 3)));
        assert_eq!(choose("00-03: HDMI 0 : HDMI 0 : playback 1\n", "capture", |_| false), None);
        assert_eq!(choose("", "capture", |_| false), None);
    }

    #[test]
    fn never_the_loudest_never_its_own_output() {
        assert_eq!(wanted("Master Playback Volume", "playback", true), Some(Set::Part(3, 4)));
        assert_eq!(wanted("Speaker Playback Volume", "playback", true), Some(Set::Part(1, 1)));
        assert_eq!(wanted("PCM Playback Volume", "playback", false), Some(Set::Part(3, 4)));
        assert_eq!(wanted("Internal Mic Playback Volume", "playback", true), Some(Set::Part(0, 1)));
        assert_eq!(wanted("Line Out Playback Switch", "playback", true), Some(Set::Part(1, 1)));
        assert_eq!(wanted("Capture Volume", "playback", true), None);
        assert_eq!(wanted("Mix Capture Switch", "capture", false), Some(Set::Part(0, 1)));
        assert_eq!(wanted("Loopback Mixing", "capture", false), Some(Set::First));
        assert_eq!(wanted("Mic Boost Volume", "capture", false), Some(Set::Boost));
        let names = |l: &[&str]| l.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(input(&names(&["Mix", "Internal Mic", "Mic"]), 0), Ok(1));
        assert_eq!(input(&names(&["Internal Mic", "Mic"]), 1), Ok(1));
        assert_eq!(input(&names(&["Mix", "Line"]), 0), Ok(1));
        assert!(input(&names(&["Mix", "CD"]), 0).is_err());
    }

    fn tone(rate: u32, hz: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32 * 0.5).collect()
    }

    /// The same tone, at its place, in pieces of any size; and what is too high is gone.
    #[test]
    fn another_rate() {
        for (from, to) in [(48000, 16000), (44100, 16000), (8000, 16000), (16000, 48000), (22050, 48000), (96000, 16000), (16000, 16000)] {
            let x = tone(from, 440.0, from as usize);
            let mut r = Resample::new(from, to);
            let mut y = vec![];
            for piece in x.chunks(997) {
                y.extend(r.push(piece));
            }
            assert!(y.len() as i64 > to as i64 - 200 && y.len() <= to as usize, "{} to {}: {}", from, to, y.len());
            let want = tone(to, 440.0, y.len());
            let worst = y.iter().zip(&want).skip(200).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 0.003, "{} to {}: {}", from, to, worst);
        }
        let mut r = Resample::new(48000, 16000);
        let y = r.push(&tone(48000, 11000.0, 48000));
        assert!(y.iter().skip(200).all(|v| v.abs() < 0.003));
    }

    #[test]
    fn wav_files() {
        let mut w = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x80\xbb\0\0\0\xee\x02\0\x04\0\x10\0data\x08\0\0\0".to_vec();
        w.extend(bytes(&[16384, -16384, 0, 32767]));
        let (rate, s) = read_wav(&w).unwrap();
        assert_eq!((rate, s[0].as_slice(), s[1][0]), (48000, &[0.5f32, 0.0][..], -0.5));
        for n in 0..w.len() {
            let _ = read_wav(&w[..n]); // cut short anywhere: an answer, never a crash
        }
        for at in 0..44 {
            for v in [0, 1, 0x7f, 0xff] {
                let mut x = w.clone();
                x[at] = v;
                let _ = read_wav(&x);
            }
        }
    }
}
