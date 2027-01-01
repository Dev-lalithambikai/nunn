#!/usr/bin/env python3
"""The founder's USB image (tools/make_usb_image.sh) on emulated computers like the ones it
must start on (decisions 210 to 213). Needs qemu-system-x86_64; the image is only read.

    python3 tests/check_image.py OUT cpu MODEL...      old processors, emulated in software
    python3 tests/check_image.py OUT memory MB...      this much memory
    python3 tests/check_image.py OUT screen NAME...    the whole start, by screen and keyboard
    python3 tests/check_image.py OUT disk              beside disks that hold data
    python3 tests/check_image.py OUT keep              aios-keep, on a copy of the stick (needs mtools)
    python3 tests/check_image.py OUT lock              the lock screen, on a copy of the stick (needs mtools)
    python3 tests/check_image.py - pins                drivers only from the pinned package

OUT is the folder make_usb_image.sh wrote (aios-usb.img, vmlinuz, aios.cpio.gz,
stick-id.txt). `cpu`, `memory` and `disk` start the image's own kernel and initramfs with
the self-test (aios.test) and the stick plugged in. `screen` starts the stick itself, as
the firmware would, and uses it as a person does: it types on the emulated keyboard, reads
the characters on the screen (the kernel's own copy, /dev/vcs1, sent out through the
serial port by a typed command) and saves pictures of it, screen-NAME-*.png. In every one
of them a disk with data stands beside the stick, and must be byte for byte the same after.
"""
import hashlib, json, mmap, os, pathlib, re, shutil, socket, subprocess, sys, tempfile, time

OVMF = pathlib.Path("/usr/share/OVMF")
KVM = os.access("/dev/kvm", os.W_OK)
OUT, FAILURES = pathlib.Path(), []
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
KEYS = {" ": "spc", "\n": "ret", "-": "minus", "=": "equal", "[": "bracket_left", "]": "bracket_right", "\\": "backslash",
        ";": "semicolon", "'": "apostrophe", ",": "comma", ".": "dot", "/": "slash", "`": "grave_accent"}
PIN, WAITING = "7391", "aios-lock: waiting for the PIN"   # (the second is what /init says on the serial line)


def unlock(m, first):
    """Types the PIN on the first screen: twice at a stick's first start."""
    time.sleep(5)
    m.key("alt", "f1")
    time.sleep(1)
    for _ in range(2 if first else 1):
        m.type(PIN + "\n")
        time.sleep(3)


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

    def failed(self):
        """How many reads of the stick gave an error."""
        return next(b["stats"]["failed_rd_operations"] for b in self.qmp("query-blockstats") if b["device"] == "stick")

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


def bad_stick(times):
    """The options of stick() for one that gives an error in the middle of the initramfs, this
    many times (0: always). GRUB and the BIOS ask 10 to 31 times before they give up a read,
    by the machine this runs on: 60 stop the first start always, and at most six."""
    initramfs = (OUT / "aios.cpio.gz").read_bytes()
    with open(OUT / "aios-usb.img", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        sector = image.find(initramfs[len(initramfs) // 2 & ~4095:][:4096]) // 512
    assert sector > 2048
    rules = "".join(f",file.inject-error.{i}.event=read_aio,file.inject-error.{i}.errno=5,file.inject-error.{i}.sector={sector}"
                    f",file.inject-error.{i}.once={'on' if times else 'off'}" for i in range(times or 1))
    drive = f"if=none,id=stick,format=raw,readonly=on,file.driver=blkdebug,file.image.driver=file,file.image.filename={OUT / 'aios-usb.img'}{rules}"
    return ["-device", "usb-ehci,id=usb", "-drive", drive, "-device", "usb-storage,bus=usb.0,drive=stick,bootindex=0"]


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
    code, variables = {"uefi": ("OVMF_CODE_4M.fd", "OVMF_VARS_4M.fd"), "uefi-off": ("OVMF_CODE_4M.secboot.fd", "OVMF_VARS_4M.fd"),
                       "secure": ("OVMF_CODE_4M.secboot.fd", "OVMF_VARS_4M.ms.fd"),
                       "uefi32": ("OVMF32_CODE_4M.secboot.fd", "OVMF32_VARS_4M.fd")}[kind]
    shutil.copy(OVMF / variables, tmp / "vars.fd")
    smm = [] if kind == "uefi" else ["-global", "driver=cfi.pflash01,property=secure,value=on", "-global", "ICH9-LPC.disable_s3=1"]
    return [*smm, "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={OVMF / code}", "-drive", f"if=pflash,format=raw,unit=1,file={tmp / 'vars.fd'}"]


# name: firmware, machine, the stick's USB controller, keyboard, the laptop's disk, what aios-report must say
SCREENS = {
    "bios-ps2": ("bios", "pc", "ehci", "ps2", "ide", [r"firmware +BIOS", r"screen +VGA text", r"secure +none \(started by a BIOS", r"keyboard +.*\(PS/2\)"]),
    "bios-usb": ("bios", "q35", "ehci", "usb", "ahci", [r"firmware +BIOS", r"keyboard +.*\(USB\)"]),
    "uefi-ps2": ("uefi", "q35", "xhci", "ps2", "nvme", [r"firmware +UEFI \(64-bit\)", r"screen +(?!VGA text)\w+", r"keyboard +.*\(PS/2\)", r"secure +none \(this computer's UEFI"]),
    "uefi-usb": ("uefi-off", "q35", "xhci", "usb", "ahci", [r"firmware +UEFI \(64-bit\)", r"keyboard +.*\(USB\)", r"secure +off \(nobody"]),
    "secure-ps2": ("secure", "q35", "xhci", "ps2", "nvme", [r"firmware +UEFI", r"secure +on \(the firmware checked the boot loader"]),
    # (by hand only: Ubuntu 24.04's ovmf-ia32 crashes before it reads the stick, newer Ubuntus have none)
    "uefi32-ps2": ("uefi32", "q35", "xhci", "ps2", "ahci", [r"firmware +UEFI \(32-bit\)"]),
    # the menu's other lines, for a computer the first one does not work on
    "bios-line3": ("bios", "pc", "ehci", "ps2", "ide", [r"stick: not used"]),
    "uefi-line2": ("uefi", "q35", "xhci", "ps2", "nvme", [r"screen +(?!VGA text)\w+"]),
    "bios-line4": ("bios", "pc", "ehci", "ps2", "ide", [r"screen +VGA text"]),
    "uefi-line3": ("uefi", "q35", "xhci", "ps2", "nvme", [r"stick: not used"]),
    # a stick that cannot be read at first: the menu says so, and Esc starts again (decision 216)
    "bios-badread": ("bios", "pc", "ehci", "ps2", "ide", [r"screen +VGA text"]),
    # one that gives nothing for 20 seconds: the BIOS gives up after 5, and finds it only at a new start
    "bios-stall": ("bios", "pc", "ehci", "ps2", "ide", [r"screen +VGA text"]),
}


def writing(png):
    """Whether a QEMU screen picture (8-bit PNG, any filter) is mostly dark with light text."""
    import zlib
    d, at, data = pathlib.Path(png).read_bytes(), 8, b""
    width, height, depth, kind = int.from_bytes(d[16:20], "big"), int.from_bytes(d[20:24], "big"), d[24], d[25]
    while at < len(d):
        n = int.from_bytes(d[at:at + 4], "big")
        if d[at + 4:at + 8] == b"IDAT":
            data += d[at + 8:at + 8 + n]
        at += 12 + n
    raw, bpp = zlib.decompress(data), {2: 3, 6: 4, 0: 1, 3: 1}[kind] * depth // 8
    stride, before, light = width * bpp, bytes(width * bpp), 0
    for y in range(height):
        f, row = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride if f else 0):
            a, b, c = row[x - bpp] if x >= bpp else 0, before[x], before[x - bpp] if x >= bpp else 0
            near = min((abs(b - c), 0, a), (abs(a - c), 1, b), (abs(a + b - 2 * c), 2, c))[2]
            row[x] = (row[x] + (0, a, b, (a + b) // 2, near)[f]) & 255
        light += sum(v > 120 for v in row[::bpp])
        before = bytes(row)
    share = light / (width * height)
    print(f"        {png}: {width} x {height}, {100 * share:.1f}% light", flush=True)
    return 0.005 < share < 0.4


def start_by_screen(name):
    """Starts the stick and works at the keyboard; what went wrong, or None if the firmware
    did not find the stick (this emulated UEFI misses the same stick in some starts)."""
    fw, machine, usb, keyboard, inside, says = SCREENS[name]
    tmp = pathlib.Path(tempfile.mkdtemp())
    accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
    options = ("" if fw in ("bios", "uefi") else ",smm=on") + (",i8042=off" if keyboard == "usb" else "")
    m = Machine(f"screen-{name}", "-machine", machine + options, *accel, "-smp", 2, "-m", 4096, "-vga", "std", *firmware(fw, tmp), *(bad_stick(60) if name == "bios-badread" else stick(usb, "bootindex=0")),
                *(["-device", "usb-kbd,bus=usb.0"] if keyboard == "usb" else []), *disk(inside))
    try:
        # the second screen is open long before the model is loaded: read the first from there
        # (no key before GRUB has read the kernel and the initramfs: one would stop its countdown)
        # (a BIOS start that says the stick could not be read: Esc, as it says, at most twice; with the 60 errors of
        # bios-badread as often as it takes to use them up)
        m.qmp("set-action", reboot="reset")
        begun, files = time.time(), sum((OUT / f).stat().st_size for f in ("vmlinuz", "aios.cpio.gz"))
        stall, again, before = name == "bios-stall", 0, 0
        most = 12 if name == "bios-badread" else 2
        down, patience = int(name[-1]) - 1 if "-line" in name else 0, 300
        if down == 2:
            # and the models: a BIOS reads USB 2 slowly (150 s, or 370 MB in 300 s, on two runners)
            files, patience = (OUT / "aios-usb.img").stat().st_size * 85 // 100, 1500
        line = down

        def unread():
            """Whether GRUB said the stick could not be read; then Esc was pressed."""
            shown = m.vga_text() if fw == "bios" and again < most else ""
            if "could not be read from the stick" not in shown:
                return False
            print(f"        {name}: after {time.time() - begun:.0f} s and {m.reads()['stick'][1] - before} bytes:", *re.findall(r"error: [^\0]{1,60}", shown), flush=True)
            m.picture(f"screen-{name}-unread.png")
            m.key("esc")
            time.sleep(2)
            return True
        loaded, load_time, pinned = False, 0, False
        while "second-screen-2" not in m.text() and time.time() - begun < (load_time + 456 if loaded else patience) and "ExceptionData" not in m.text():
            time.sleep(5 if loaded else 1)
            if unread():
                again, before, begun, down, loaded, pinned = again + 1, m.reads()["stick"][1], time.time(), line, False, False
            if stall and m.reads()["stick"][1] > files // 2:
                stall = False
                for rate in (512, 0):
                    m.qmp("block_set_io_throttle", device="stick", bps=0, bps_rd=rate, bps_wr=0, iops=0, iops_rd=0, iops_wr=0)
                    time.sleep(20 if rate else 0)
            if not pinned and WAITING in m.text():
                # (nothing reads the second screen yet; this stick cannot be written, so a new PIN every time)
                m.key("alt", "f2")
                m.type("echo before-the-pin-$((1+1)) >/dev/ttyS0\n")
                unlock(m, True)
                pinned = True
            if loaded and pinned:
                m.key("alt", "f2")
                m.type("echo second-screen-$((1+1)) >/dev/ttyS0\n")
            elif "computer's own disk is not touched" in (m.vga_text() if fw == "bios" else m.text()):
                m.picture(f"screen-{name}-menu.png")
                for k in ["down"] * down + ["ret"] * (down > 0):
                    m.key(k)
                down = 0
            if not loaded and m.reads()["stick"][1] - before >= files:
                loaded, load_time = True, time.time() - begun
        if "second-screen-2" not in m.text():
            m.picture(f"screen-{name}-stopped.png")
            print(f"        {name}: read {m.reads()['stick'][1]} bytes of the stick; the firmware's last words: {m.text()[-600:]!r}", flush=True)
            if fw == "bios":
                shown = m.vga_text()   # rows of 80, the scrolled ones too
                print("        on the screen:", *[r for r in (shown[i:i + 80].rstrip(" \0") for i in range(0, len(shown), 80)) if r], sep="\n        | ", flush=True)
            return None
        print(f"        {name}: the second screen answers after {time.time() - begun:.0f} s", flush=True)
        if name in ("bios-badread", "bios-stall"):
            check(f"{name}: the menu said the stick could not be read, and Esc started again", again > 0, f"{m.failed()} reads failed")
        check(f"{name}: no shell on the second screen before the PIN", pinned and "before-the-pin-2" not in m.text(), m.text())
        at_start = m.reads()["laptop"]
        while "=== AIOS: ready" not in m.text() and time.time() - begun < load_time + 1800:
            time.sleep(10)
            m.type("cat /dev/vcs1 >/dev/ttyS0\n")
        check(f"{name}: AIOS is ready", "=== AIOS: ready" in m.text() and re.search("model answer: .*Paris", m.text()), m.text())
        m.key("alt", "f1")
        time.sleep(1)
        m.picture(f"screen-{name}-ready.png")
        m.type("clear; aios-report | tee /dev/ttyS0\n")
        time.sleep(8)
        m.picture(f"screen-{name}-report.png")
        check(f"{name}: the picture of the screen shows writing", writing(f"screen-{name}-report.png"))
        report = m.text().split("======== AIOS report")[-1]
        print("        " + report.replace("\r", "").replace("\n", "\n        "), flush=True)
        for w in [*says, r"disks +seen by AIOS: sda \(USB\); stick: " + ("not used" if name.endswith("line3") else "/dev/sda1"), r"model +chose " + ("SmolLM2" if name.endswith("line4") else "Ternary"), r"speed +first answer: \d+ words in \d+ s: .*Paris"]:
            check(f"{name}: aios-report says {w!r}", re.search(w, report), report)
        lines = report.replace("\r", "").split("==================================================================")[0].count("\n") + 1
        check(f"{name}: the report fits a screen of 25 lines ({lines})", lines <= 24, report)
        m.type("echo any-keyboard-$(cat /sys/module/hid/parameters/ignore_special_drivers) >/dev/ttyS0\n")
        time.sleep(1)
        check(f"{name}: the plain driver takes every USB keyboard", "any-keyboard-1" in m.text(), m.text())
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
    if "bios-badread" in names:
        # a stick that stays unreadable: plain words, and no kernel without its initramfs
        m = Machine("bad-stick", *(["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]), "-m", 4096, "-vga", "std", *bad_stick(0))
        said, begun = "", time.time()
        while "could not be read from the stick" not in said and "panic" not in said and time.time() - begun < 300:
            time.sleep(2)
            said = m.vga_text()
        time.sleep(15)   # and it stays so
        print(f"        {m.failed()} reads failed", flush=True)
        said = m.vga_text()
        m.picture("screen-bad-stick.png")
        m.end()
        check("a stick that cannot be read: said in plain words, and nothing is started",
              "could not be read from the stick" in said and "Nothing on this computer was changed" in said and "Linux version" not in said and "panic" not in said, said)
    check("the laptop's disk is byte for byte the same", sha(laptop_disk()) == before)


def keep():
    """aios-keep: files are there at the next start, until off; nothing else on the stick changes."""
    copy, before = pathlib.Path("stick-copy.img"), sha(laptop_disk())
    shutil.copy(OUT / "aios-usb.img", copy)
    accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
    line = f"console=tty0 quiet libata.force=disable aios.stick={(OUT / 'stick-id.txt').read_text().strip()}"

    def others():
        """The stick's own files: {name: SHA-256}."""
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["mcopy", "-s", "-n", "-i", f"{copy}@@1M", "::/EFI", "::/boot", "::/models", t], check=True)
            return {str(p.relative_to(t)): sha(p) for p in pathlib.Path(t).rglob("*") if p.is_file()}

    def start(n, *typed):
        """One start: types each command on the second screen, waits for its last word."""
        m = Machine(f"keep-{n}", "-kernel", OUT / "vmlinuz", "-initrd", OUT / "aios.cpio.gz", "-append", line, *accel, "-smp", 2, "-m", 4096,
                    "-device", "qemu-xhci,id=usb", "-drive", f"if=none,id=stick,format=raw,file={copy}", "-device", "usb-storage,bus=usb.0,drive=stick", *disk("ide"))
        try:
            begun = time.time()
            while WAITING not in m.text() and time.time() - begun < 300:
                time.sleep(1)
            unlock(m, n == 1)
            while "up-2" not in m.text() and time.time() - begun < 300:
                time.sleep(3)
                m.key("alt", "f2")
                m.type("[ -e /run/aios/stick.txt ] && [ -d /root/files ] && sleep 1 && echo up-$((1+1)) >/dev/ttyS0\n")
            for i, c in enumerate(typed):
                m.type(f"( {c} ) >/dev/ttyS0 2>&1; echo end-$(({i}+100)) >/dev/ttyS0\n")
                until = time.time() + 120
                while f"end-{i + 100}" not in m.text() and time.time() < until:
                    time.sleep(1)
            mounted = m.reads()
            m.type("poweroff\n")
            m.over(40)
            return m.text(), mounted
        finally:
            m.end()
    stick_files = others()
    t, seen = start(1, "ls /root/files; grep aios/stick /proc/mounts", "mkdir /root/files/notes; echo my own words > /root/files/notes/one.txt; echo x > /root/files/two.txt",
                             "aios-keep", "echo bad > '/root/files/a:b'; aios-keep; rm /root/files/a:b", "aios-keep nonsense", "grep aios/stick /proc/mounts")
    check("aios-keep says what it kept", "kept on the stick: 2 files" in t, t)
    check("a name the stick cannot hold: said, and the last copy stays", "NOT saved" in t, t)
    check("an unknown word does nothing", "use: aios-keep" in t, t)
    check("the stick is read-only before and after", len(re.findall(r"aios/stick vfat ro,", t)) == 2, t)
    check("the computer's own disk was not touched", seen["laptop"][0] == seen["laptop"][2] == 0, str(seen))
    t, _ = start(2, "cat /root/files/notes/one.txt; ls /root/files", "aios-keep off")
    check("the next start has the files", "my own words" in t and "two.txt" in t, t)
    t, _ = start(3, "ls -A /root/files | wc -l", "ls /run/aios/stick")
    check("after off they are gone", "my own words" not in t and re.search(r"^0\r?$", t, re.M) and "my-files" not in t, t)
    check("every other file on the stick is the same", others() == stick_files and len(stick_files) > 8, str(stick_files))
    check("the computer's own disk is byte for byte the same", sha(laptop_disk()) == before)


def lock():
    """The lock screen on a stick that can be written: first start, later ones, and ways round it."""
    copy = pathlib.Path("stick-lock.img")
    shutil.copy(OUT / "aios-usb.img", copy)
    accel = ["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]
    line = f"console=tty0 quiet libata.force=disable aios.stick={(OUT / 'stick-id.txt').read_text().strip()}"
    usb = ["-device", "qemu-xhci,id=usb", "-drive", f"if=none,id=stick,format=raw,file={copy}"]

    def state():
        """lock/pins on the stick, "" when there is none."""
        return subprocess.run(["mtype", "-i", f"{copy}@@1M", "::/lock/pins"], capture_output=True, text=True, errors="replace").stdout

    def put(text):
        pathlib.Path("pins.put").write_text(text)
        subprocess.run(["mcopy", "-o", "-i", f"{copy}@@1M", "pins.put", "::/lock/pins"], check=True)

    def until(what, seconds=120):
        end = time.time() + seconds
        while not what() and time.time() < end:
            time.sleep(1)
        return what()

    def start(n):
        m = Machine(f"lock-{n}", "-kernel", OUT / "vmlinuz", "-initrd", OUT / "aios.cpio.gz", "-append", line, *accel, "-smp", 2, "-m", 4096,
                    *usb, "-device", "usb-storage,bus=usb.0,drive=stick")
        check(f"start {n}: the lock screen waits", until(lambda: WAITING in m.text(), 300), m.text())
        time.sleep(5)
        return m

    def typed(m, *lines):
        for x in lines:
            m.type(x + "\n")
            time.sleep(4)

    def shell(m, mark):
        """Whether a shell on the second screen does what is typed."""
        m.key("alt", "f2")
        time.sleep(1)
        m.type(f"echo {mark}-$((1+1)) >/dev/ttyS0\n")
        time.sleep(3)
        m.key("alt", "f1")
        time.sleep(1)
        return f"{mark}-2" in m.text()

    m = start(1)
    for keys in (("ctrl", "c"), ("ctrl", "z"), ("ctrl", "backslash"), ("ctrl", "d"), ("alt", "sysrq", "e"), ("alt", "sysrq", "i"), ("ret",), ("ret",)):
        m.key(*keys)
        time.sleep(1)
    check("keys and an empty line give no shell and set no PIN", not shell(m, "keys") and state() == "" and not m.over(0), m.text())
    typed(m, "12", "12", PIN, PIN + "5")
    check("a short PIN, or two different ones, set nothing", not shell(m, "short") and state() == "", m.text() + state())
    typed(m, PIN, PIN)
    check("the same PIN twice: saved on the stick", until(lambda: state().startswith("aios-pins 1")) and PIN not in state(), state())
    check("... and then there is a shell", shell(m, "set"), m.text())
    m.end()

    m = start(2)
    for i in range(1, 6):
        typed(m, "0000")
        until(lambda: f"\nwrong {i}\n" in state())
    check("five wrong PINs are counted on the stick, with a wait", "\nwrong 5\n" in state() and "\nwait_until 0\n" not in state(), state())
    check("... and give no shell", not shell(m, "wrong"), m.text())
    m.end()      # (the power goes)

    # (a long wait instead of the 30 s, which a slow start would outlast)
    put(re.sub(r"wait_until \d+", f"wait_until {int(time.time()) + 1800}", state()))
    m = start(3)
    typed(m, PIN)
    check("the wait holds after a restart: the right PIN gives no shell", not shell(m, "wait"), m.text() + state())
    m.end()

    put(re.sub(r"wait_until \d+", "wait_until 0", state()))
    m = start(4)
    typed(m, PIN)
    check("after the wait the PIN unlocks", shell(m, "owner") and until(lambda: "\nwrong 0\n" in state()), m.text() + state())
    m.end()

    put("unlocked\n")
    m = start(5)
    typed(m, PIN, PIN)
    check("a damaged state on the stick: no shell, no new PIN", not shell(m, "damaged") and state() == "unlocked\n", m.text() + state())
    m.end()

    m = Machine("lock-grub", *accel, "-m", 2048, "-vga", "std", *usb, "-device", "usb-storage,bus=usb.0,drive=stick,bootindex=0")
    check("GRUB's menu", until(lambda: "computer's own disk is not touched" in m.vga_text()), m.vga_text())
    for key in ("e", "c"):
        m.key(key)
        time.sleep(3)
        shown = m.vga_text()
        check(f"GRUB: '{key}' asks for a name nobody has, so no line can be changed", "username" in shown.lower(), shown)
        m.key("esc")
        time.sleep(3)
    m.end()


def pins():
    """tools/get_modules.sh gives no drivers from a package with another SHA-256."""
    root = pathlib.Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / "tools").mkdir()
        (t / "aios/image").mkdir(parents=True)
        shutil.copy(root / "tools/get_modules.sh", t / "tools")
        (t / "evil.deb").write_bytes(b"another package")
        for what, line, code in (("another package", f"{os.uname().machine} 9.9.9 {'0' * 64} file://{t}/evil.deb", 1),
                                 ("a broken line", f"{os.uname().machine} 9.9.9 file://{t}/evil.deb", 1), ("no line for this machine", "m68k 9.9.9 x y", 0)):
            (t / "aios/image/modules.pin").write_text(line + "\n")
            r = subprocess.run(["sh", t / "tools/get_modules.sh", t / "out"], capture_output=True, text=True)
            left = list((t / "out").iterdir()) if (t / "out").exists() else []
            check(f"{what}: no drivers", r.returncode == code and r.stdout == "" and not left, f"{r} {left}")
    kernel, modules = [[l.split() for l in (root / "aios/image" / f).read_text().splitlines() if l.startswith("x86_64 ")] for f in ("kernel.pin", "modules.pin")]
    check("both pins name one kernel", len(kernel) == len(modules) == 1 and kernel[0][1] == modules[0][1] and len(modules[0][2]) == 64, f"{kernel} {modules}")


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
    elif what == "keep":
        keep()
    elif what == "lock":
        lock()
    elif what == "pins":
        pins()
    elif what == "screen":
        screens(rest or [n for n in SCREENS if n != "uefi32-ps2"])
    else:
        sys.exit(__doc__)
    print(f"{len(FAILURES)} findings")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
