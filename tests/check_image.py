#!/usr/bin/env python3
"""The founder's USB image (tools/make_usb_image.sh) on emulated computers like the ones it
must start on (decisions 210 to 213). Needs qemu-system-x86_64; the image is only read.

    python3 tests/check_image.py OUT cpu MODEL...      old processors, emulated in software
    python3 tests/check_image.py OUT memory MB...      this much memory
    python3 tests/check_image.py OUT screen NAME...    the whole start, by screen and keyboard
    python3 tests/check_image.py OUT disk              beside disks that hold data

OUT is the folder make_usb_image.sh wrote (aios-usb.img, vmlinuz, aios.cpio.gz,
stick-id.txt). `cpu`, `memory` and `disk` start the image's own kernel and initramfs with
the self-test (aios.test) and the stick plugged in. `screen` starts the stick itself, as
the firmware would, and uses it as a person does: it types on the emulated keyboard, reads
the characters on the screen (the kernel's own copy, /dev/vcs1, sent out through the
serial port by a typed command) and saves pictures of it, screen-NAME-*.png. In every one
of them a disk with data stands beside the stick, and must be byte for byte the same after.
"""
import hashlib, json, os, pathlib, re, shutil, socket, subprocess, sys, tempfile, time

OVMF = pathlib.Path("/usr/share/OVMF")
KVM = os.access("/dev/kvm", os.W_OK)
OUT, FAILURES = pathlib.Path(), []
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
KEYS = {" ": "spc", "\n": "ret", "-": "minus", "=": "equal", "[": "bracket_left", "]": "bracket_right", "\\": "backslash",
        ";": "semicolon", "'": "apostrophe", ",": "comma", ".": "dot", "/": "slash", "`": "grave_accent"}


def check(what, ok, log=""):
    print(("ok      " if ok else "FAILED  ") + what, flush=True)
    if not ok:
        FAILURES.append(what)
        print("    it said: ..." + log[-3000:].replace("\r", "").replace("\n", "\n    "), flush=True)


class Machine:
    """An emulated computer; its serial line goes to a file, and QMP controls it."""

    def __init__(self, name, *args):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.log = pathlib.Path(f"boot-{name}.log")
        self.log.write_bytes(b"")
        self.p = subprocess.Popen(["qemu-system-x86_64", "-display", "none", "-nic", "none", "-no-reboot", "-serial", f"file:{self.log}",
                                   "-qmp", f"unix:{self.dir}/qmp,server=on,wait=off", *map(str, args)])
        self.s = socket.socket(socket.AF_UNIX)
        for _ in range(100):
            try:
                self.s.connect(f"{self.dir}/qmp")
                break
            except OSError:
                time.sleep(0.1)
        self.f = self.s.makefile("rw")
        self.f.readline()
        self.qmp("qmp_capabilities")

    def qmp(self, command, **arguments):
        self.f.write(json.dumps({"execute": command, "arguments": arguments}) + "\n")
        self.f.flush()
        while True:
            line = self.f.readline()
            if not line:
                raise EOFError("the machine is gone")
            r = json.loads(line)
            if "return" in r or "error" in r:
                return r.get("return")

    def text(self):
        return self.log.read_bytes().decode("utf-8", "replace")

    def key(self, *names):
        self.qmp("send-key", keys=[{"type": "qcode", "data": n} for n in names], **{"hold-time": 30})
        time.sleep(0.07)

    def type(self, text):
        for c in text:
            low = SHIFTED.get(c, c.lower())
            name = KEYS.get(low, low)
            self.key(*(["shift"] if low != c else []), name)

    def picture(self, name):
        self.qmp("screendump", filename=str(pathlib.Path(name).resolve()), format="png")

    def vga_text(self):
        """The characters in the VGA's text memory (a BIOS start, before the kernel)."""
        f = self.dir / "vga"
        self.qmp("pmemsave", val=0xb8000, size=0x8000, filename=str(f))
        return f.read_bytes()[::2].decode("latin-1")

    def reads(self):
        """What was read from and written to each disk: {name: (reads, bytes, writes)}."""
        return {b["device"]: (b["stats"]["rd_operations"], b["stats"]["rd_bytes"], b["stats"]["wr_operations"]) for b in self.qmp("query-blockstats")}

    def over(self, seconds=0):
        try:
            self.p.wait(seconds)
            return True
        except subprocess.TimeoutExpired:
            return False

    def end(self):
        self.p.kill()
        self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def laptop_disk():
    """A disk like a laptop's: a partition table and an NTFS file system with files."""
    d = pathlib.Path("laptop-disk.img")
    if not d.exists():
        subprocess.run(["truncate", "-s", "128M", d], check=True)
        subprocess.run(["sfdisk", "-q", d], input="label: dos\nstart=2048, type=7, bootable\n", text=True, check=True)
        part = pathlib.Path("laptop-part.img")
        subprocess.run(["truncate", "-s", "127M", part], check=True)
        subprocess.run(["mkfs.ntfs", "-q", "-F", "-L", "Windows", part], check=True, stdout=subprocess.DEVNULL)
        pathlib.Path("letter.txt").write_text("The owner's own letter. " * 40000)
        subprocess.run(["ntfscp", part, "letter.txt", "letter.txt"], check=True, stdout=subprocess.DEVNULL)
        with open(d, "r+b") as f:
            f.seek(1 << 20)
            f.write(part.read_bytes())
        part.unlink()
    return d


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def stick(controller, *boot):
    return ["-device", {"xhci": "qemu-xhci,id=usb", "ehci": "usb-ehci,id=usb"}[controller],
            "-drive", f"if=none,id=stick,format=raw,readonly=on,file={OUT / 'aios-usb.img'}", "-device", ",".join(["usb-storage,bus=usb.0,drive=stick", *boot])]


def disk(kind, name="laptop", path=None):
    drive = f"if=none,id={name},format=raw,file={path or laptop_disk()}"
    if kind == "emmc":
        return ["-device", "sdhci-pci", "-drive", drive, "-device", f"sd-card,drive={name}"]
    if kind == "ahci":
        return ["-device", "ahci,id=sata", "-drive", drive, "-device", f"ide-hd,bus=sata.0,drive={name}"]
    return ["-drive", drive, "-device", {"ide": f"ide-hd,bus=ide.0,drive={name}", "nvme": f"nvme,serial=laptop1,drive={name}"}[kind]]


def self_test(name, seconds, *args):
    """The image's kernel and initramfs with the self-test, the stick in; its console."""
    line = f"console=tty0 console=ttyS0,115200 quiet aios.test panic=-1 libata.force=disable aios.stick={(OUT / 'stick-id.txt').read_text().strip()}"
    m = Machine(name, "-kernel", OUT / "vmlinuz", "-initrd", OUT / "aios.cpio.gz", "-append", line, *args)
    begun, seen = time.time(), {}
    while not m.over(1) and time.time() - begun < seconds:
        try:
            seen = m.reads()
        except (EOFError, OSError):
            break
    ended = m.over(5)
    m.end()
    text = m.text().replace("\r", "")
    print(f"        {name}: {time.time() - begun:.0f} s", *re.findall(r"^(?:chose|model answer|memory  |speed  |processor|disks).*", text, re.M), sep="\n        ")
    return text, ended, seen


WANT = ["=== AIOS: ready", "the models are read from the stick", "answer 1: At 100 degrees Celsius", "chose ", "signatures checked",
        "model answer: .*Paris", "petal answer: [A-Za-z]", "petal secrets: hidden", "petal guards: seccomp 2", r"disks +seen by AIOS: sda \(USB\); stick: /dev/sda1"]


def missing(text):
    return [w for w in WANT if not re.search(w, text)]


def cpus(models):
    for cpu in models:
        # (software emulation: the only kind that really refuses what the processor lacks)
        text, ended, _ = self_test(f"cpu-{cpu}", 5400, "-accel", "tcg,thread=multi", "-cpu", cpu, "-smp", 4, "-m", 4096, *stick("ehci"), *disk("ide"))
        check(f"{cpu}: starts, checks, answers and switches off", ended and not missing(text), f"missing {missing(text)}\n{text}")


def memory(sizes):
    for mb in sizes:
        accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
        text, ended, _ = self_test(f"memory-{mb}", 3600, *accel, "-smp", 2, "-m", mb, *stick("xhci"), *disk("nvme"))
        check(f"{mb} MB: starts, checks, answers and switches off", ended and not missing(text), f"missing {missing(text)}\n{text}")


def disks():
    before = sha(laptop_disk())
    shutil.copy(laptop_disk(), "second-disk.img")
    accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
    for first, second in (("ide", "nvme"), ("ahci", "emmc")):
        text, ended, seen = self_test(f"disk-{first}-{second}", 3600, *accel, "-smp", 2, "-m", 4096, *stick("xhci"),
                                      *disk(first), *disk(second, "other", "second-disk.img"))
        check(f"{first} and {second} disks beside it: AIOS starts", ended and not missing(text), f"missing {missing(text)}\n{text}")
        for n, kind in (("laptop", first), ("other", second)):
            check(f"the {kind} disk: not one read and not one write {seen.get(n)}", seen.get(n, (1, 1, 1))[0::2] == (0, 0), str(seen))
        check("the stick was read, so reads are counted, and never written", seen["stick"][0] > 100 and seen["stick"][2] == 0, str(seen))
    check("both disks are byte for byte the same", sha(laptop_disk()) == before == sha("second-disk.img"))


def firmware(kind, tmp):
    if kind == "bios":
        return []
    code, variables = {"uefi": ("OVMF_CODE_4M.fd", "OVMF_VARS_4M.fd"), "secure": ("OVMF_CODE_4M.secboot.fd", "OVMF_VARS_4M.ms.fd"),
                       "uefi32": ("OVMF32_CODE_4M.secboot.fd", "OVMF32_VARS_4M.fd")}[kind]
    shutil.copy(OVMF / variables, tmp / "vars.fd")
    smm = [] if kind == "uefi" else ["-global", "driver=cfi.pflash01,property=secure,value=on", "-global", "ICH9-LPC.disable_s3=1"]
    return [*smm, "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={OVMF / code}", "-drive", f"if=pflash,format=raw,unit=1,file={tmp / 'vars.fd'}"]


# name: firmware, machine, the stick's USB controller, keyboard, the laptop's disk, what aios-report must say
SCREENS = {
    "bios-ps2": ("bios", "pc", "ehci", "ps2", "ide", [r"firmware +BIOS", r"screen +VGA text", r"keyboard +.*\(PS/2\)"]),
    "bios-usb": ("bios", "q35", "ehci", "usb", "ahci", [r"firmware +BIOS", r"keyboard +.*\(USB\)"]),
    "uefi-ps2": ("uefi", "q35", "xhci", "ps2", "nvme", [r"firmware +UEFI \(64-bit\)", r"screen +(?!VGA text)\w+", r"keyboard +.*\(PS/2\)", "secure +off"]),
    "uefi-usb": ("uefi", "q35", "xhci", "usb", "ahci", [r"firmware +UEFI \(64-bit\)", r"keyboard +.*\(USB\)"]),
    "secure-ps2": ("secure", "q35", "xhci", "ps2", "nvme", [r"firmware +UEFI", r"secure +on \(the firmware checked the boot loader"]),
    "uefi32-ps2": ("uefi32", "q35", "xhci", "ps2", "ahci", [r"firmware +UEFI \(32-bit\)"]),
}


def start_by_screen(name):
    """Starts the stick and works at the keyboard; what went wrong, or None if the firmware
    did not find the stick (this emulated UEFI misses the same stick in some starts)."""
    fw, machine, usb, keyboard, inside, says = SCREENS[name]
    tmp = pathlib.Path(tempfile.mkdtemp())
    accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
    options = {"secure": ",smm=on", "uefi32": ",smm=on"}.get(fw, "") + (",i8042=off" if keyboard == "usb" else "")
    m = Machine(f"screen-{name}", "-machine", machine + options, *accel, "-smp", 2, "-m", 4096, "-vga", "std", *firmware(fw, tmp), *stick(usb, "bootindex=0"),
                *(["-device", "usb-kbd,bus=usb.0"] if keyboard == "usb" else []), *disk(inside))
    try:
        # the second screen is open long before the model is loaded: read the first from there
        # (no key before GRUB has read the kernel and the initramfs: one would stop its countdown)
        begun, files = time.time(), sum((OUT / f).stat().st_size for f in ("vmlinuz", "aios.cpio.gz"))
        while m.reads()["stick"][1] < files and time.time() - begun < 300:
            time.sleep(1)
            if name.startswith("bios") and "computer's own disk is not touched" in m.vga_text():
                m.picture(f"screen-{name}-menu.png")
        loaded = m.reads()["stick"][1] >= files
        while loaded and "second-screen-2" not in m.text() and time.time() - begun < 480:
            time.sleep(5)
            m.key("alt", "f2")
            m.type("echo second-screen-$((1+1)) >/dev/ttyS0\n")
        if "second-screen-2" not in m.text():
            m.picture(f"screen-{name}-stopped.png")
            return None
        print(f"        {name}: the second screen answers after {time.time() - begun:.0f} s", flush=True)
        at_start = m.reads()["laptop"]
        while "=== AIOS: ready" not in m.text() and time.time() - begun < 1800:
            time.sleep(10)
            m.type("cat /dev/vcs1 >/dev/ttyS0\n")
        check(f"{name}: AIOS is ready", "=== AIOS: ready" in m.text() and re.search("model answer: .*Paris", m.text()), m.text())
        m.key("alt", "f1")
        time.sleep(1)
        m.picture(f"screen-{name}-ready.png")
        m.type("clear; aios-report | tee /dev/ttyS0\n")
        time.sleep(8)
        m.picture(f"screen-{name}-report.png")
        report = m.text().split("======== AIOS report")[-1]
        print("        " + report.replace("\r", "").replace("\n", "\n        "), flush=True)
        for w in [*says, r"disks +seen by AIOS: sda \(USB\); stick: /dev/sda1", r"model +chose Ternary", r"speed +first answer: \d+ words"]:
            check(f"{name}: aios-report says {w!r}", re.search(w, report), report)
        lines = report.replace("\r", "").split("==================================================================")[0].count("\n") + 1
        check(f"{name}: the report fits a screen of 25 lines ({lines})", lines <= 24, report)
        m.type("nunnc run /usr/share/aios/examples/hello.nn >/dev/ttyS0\nsleep 1000\n")
        time.sleep(4)
        m.key("ctrl", "c")
        m.type("exit\n")
        time.sleep(2)
        m.type("echo still-$((40+2)) >/dev/ttyS0\n")
        time.sleep(2)
        check(f"{name}: Ctrl+C stops a program, and leaving the shell opens another", "still-42" in m.text(), m.text())
        now = m.reads()["laptop"]
        check(f"{name}: the laptop's disk was not read once AIOS ran, nor ever written {at_start} {now}", now == at_start and now[2] == 0)
        check(f"{name}: the stick was never written", m.reads()["stick"][2] == 0)
        m.type("poweroff\n")
        check(f"{name}: poweroff switches the computer off", m.over(40))
        return True
    except (EOFError, OSError) as e:
        check(f"{name}: the machine keeps running ({e})", False, m.text())
        return True
    finally:
        m.end()
        shutil.rmtree(tmp, ignore_errors=True)


def screens(names):
    before = sha(laptop_disk())
    for name in names:
        for _ in range(6 if not name.startswith("bios") else 1):
            if start_by_screen(name):
                break
            print(f"        {name}: not started, once more", flush=True)
        else:
            check(f"{name}: starts from the stick", False)
    if "bios-ps2" in names:
        # a 32-bit processor: GRUB must say so in plain words
        m = Machine("cpu-32bit", "-accel", "tcg", "-cpu", "coreduo", "-m", 1024, *stick("ehci", "bootindex=0"))
        said = ""
        for _ in range(60):
            time.sleep(2)
            said = m.vga_text()
            if "32-bit" in said:
                break
        m.picture("screen-32bit.png")
        m.end()
        check("a 32-bit processor is told so in plain words", "its processor is a 32-bit one" in said and "Nothing on this computer was changed" in said, said)
    check("the laptop's disk is byte for byte the same", sha(laptop_disk()) == before)


def main():
    global OUT
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    OUT = pathlib.Path(sys.argv[1]).resolve()
    what, rest = sys.argv[2], sys.argv[3:]
    if what == "cpu":
        cpus(rest)
    elif what == "memory":
        memory(rest)
    elif what == "disk":
        disks()
    elif what == "screen":
        screens(rest or SCREENS)
    else:
        sys.exit(__doc__)
    print(f"{len(FAILURES)} findings")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
