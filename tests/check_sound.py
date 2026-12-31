#!/usr/bin/env python3
"""Sound in the AIOS image (docs/sound.md; decisions 330 to 336), in an emulated computer.

    python3 tests/check_sound.py OUT hda       Intel HD Audio: a tone played and recorded
    python3 tests/check_sound.py OUT usb       a USB sound card
    python3 tests/check_sound.py OUT none      no sound card: the start as before
    python3 tests/check_sound.py OUT attack    apps against the microphone, its time, its sign
    python3 tests/check_sound.py OUT time OLD  the start with no sound card, against the image in OLD

OUT is a folder made by tools/make_image.sh (vmlinuz, aios.cpio.gz). What AIOS plays is
read from the emulator's WAV output; what it records comes from a PulseAudio server that
this program starts, which plays a tone into the emulated microphone. Needs
qemu-system-x86_64 with its PulseAudio module (Ubuntu: qemu-system-gui), pulseaudio,
pulseaudio-utils and cc. An emulator is not a laptop: it has one plain, well-known sound
chip, and nothing here says that a real one's loudspeaker or microphone is heard.
"""
import array, base64, gzip, json, math, os, pathlib, re, shutil, socket, statistics, subprocess, sys, tempfile, time, wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
KVM = os.access("/dev/kvm", os.W_OK)
FAILURES = []


def check(what, ok, got=""):
    print(("ok      " if ok else "FAILED  ") + what + ("" if ok else f"\n    got: {str(got)[-1500:]}"), flush=True)
    if not ok:
        FAILURES.append(what)


class Machine:
    """AIOS from OUT, used through its serial console as a person would; locked down as the
    kernel is when a laptop starts with Secure Boot on."""

    def __init__(self, out, name, *args, tools=True):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.log = open(f"sound-{name}.log", "wb")
        initrd = [(out / "aios.cpio.gz").read_bytes()]
        if tools:
            # one more program for the tests, as a second archive after the image's own
            (self.dir / "fs/usr/local/bin").mkdir(parents=True)
            subprocess.run(["cc", "-static", "-O1", "-o", self.dir / "fs/usr/local/bin/screen_thief", ROOT / "tests/attack/screen_thief.c"], check=True)
            subprocess.run([sys.executable, ROOT / "tools/mkinitramfs.py", self.dir / "fs", self.dir / "more.gz"], check=True, stdout=subprocess.DEVNULL)
            initrd += [b"\0" * (-len(initrd[0]) % 512), (self.dir / "more.gz").read_bytes()]
        (self.dir / "initrd").write_bytes(b"".join(initrd))
        self.begun = time.time()
        self.p = subprocess.Popen(["qemu-system-x86_64", "-display", "none", "-nic", "none", "-no-reboot", "-m", "2048", "-smp", "2",
                                   *(["-accel", "kvm", "-cpu", "host"] if KVM else ["-accel", "tcg", "-cpu", "max"]),
                                   "-kernel", str(out / "vmlinuz"), "-initrd", str(self.dir / "initrd"), "-append", "console=tty0 console=ttyS0,115200 quiet panic=-1 lockdown=integrity",
                                   "-chardev", f"socket,id=s,path={self.dir}/serial,server=on,wait=on", "-serial", "chardev:s",
                                   "-qmp", f"unix:{self.dir}/qmp,server=on,wait=off", *map(str, args)])
        self.s = socket.socket(socket.AF_UNIX)
        for _ in range(200):
            try:
                self.s.connect(f"{self.dir}/serial")
                break
            except OSError:
                time.sleep(0.05)
        self.text = ""
        self.until("=== AIOS: ready ===", 300)
        self.until("aios:~# ", 30)
        self.n = 0
        self.run("stty -echo; dmesg -n 1")

    def until(self, what, seconds):
        self.s.settimeout(1)
        end = time.time() + seconds
        while what not in self.text:
            if time.time() > end:
                raise SystemExit(f"FAILED  waited {seconds} s for {what!r}; it said ...{self.text[-2500:]}")
            try:
                got = self.s.recv(65536)
            except TimeoutError:
                continue
            if not got:
                raise SystemExit(f"FAILED  the machine ended; it said ...{self.text[-2500:]}")
            self.log.write(got)
            self.log.flush()
            self.text += got.decode("utf-8", "replace").replace("\r", "")
        before, _, self.text = self.text.partition(what)
        return before

    def run(self, command, seconds=60):
        """What a command prints."""
        self.n += 1
        # (the marker is cut in two, so that an echo of the typed line is not taken for it)
        self.s.sendall(f"{command}\necho \"END\"\"{self.n}.\"\n".encode())
        said = self.until(f"END{self.n}.", seconds).replace("aios:~# ", "").replace("\x1b[6n", "")
        # (not what the shell and AIOS say on the same console in between)
        return re.sub(r"(?m)^(\[\d+\][+-]? .*|\*\*\* .*)\n", "", said).strip()

    def file(self, path):
        return gzip.decompress(base64.b64decode(re.sub(r"[^A-Za-z0-9+/=]", "", self.run(f"gzip -c {path} | base64", 120))))

    def put(self, path, text):
        self.run(f"cat > {path} <<'EOT'\n{text}\nEOT")

    def qmp(self, command, **arguments):
        s = socket.socket(socket.AF_UNIX)
        s.connect(f"{self.dir}/qmp")
        f = s.makefile("rw")
        f.readline()
        for c in ({"execute": "qmp_capabilities"}, {"execute": command, "arguments": arguments}):
            f.write(json.dumps(c) + "\n")
            f.flush()
            r = {}
            while "return" not in r and "error" not in r:
                r = json.loads(f.readline())
        s.close()
        return r

    def top_line(self):
        """The top line of the screen that is shown, and its first colour byte."""
        t = self.run("dd if=/dev/vcsa bs=1 skip=4 count=160 2>/dev/null | hexdump -v -e '160/1 \"%02x\" \"\\n\"'")
        cells = bytes.fromhex((re.search(r"[0-9a-f]{320}", t) or [""])[0])
        return cells[::2].decode("latin-1"), cells[1] if cells else 0

    def end(self):
        self.s.sendall(b"poweroff\n")
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def samples(path):
    """(rate, one channel as numbers from -1 to 1) of a 16-bit WAV; QEMU's may have no length."""
    b = pathlib.Path(path).read_bytes()
    channels, rate = int.from_bytes(b[22:24], "little"), int.from_bytes(b[24:28], "little")
    body = b[b.index(b"data") + 8:]
    a = array.array("h", body[:len(body) // (2 * channels) * 2 * channels])
    return rate, [x / 32768 for x in a[::channels]]


def level(rate, x, hz):
    """How strong a tone of this frequency is in x (its amplitude)."""
    c = s = 0.0
    for i, v in enumerate(x):
        c += v * math.cos(2 * math.pi * hz * i / rate)
        s += v * math.sin(2 * math.pi * hz * i / rate)
    return 2 * math.hypot(c, s) / max(1, len(x))


def sounding(rate, x, floor=0.004):
    """The part of x between the first and the last sound."""
    loud = [i for i, v in enumerate(x) if abs(v) > floor]
    return x[loud[0]:loud[-1] + 1] if loud else []


TONE = 'write("/tmp/tone.wav", volume(tone(440 Hz, 2 s), 0.5))\nwrite("/tmp/two.wav", volume(tone(440 Hz, 3 s, rate: 44100 Hz), 0.5))'


def played(m, wav, what, card):
    m.put("/tmp/t.nn", TONE)
    print(m.run("nunnc run /tmp/t.nn"))
    check(f"{what}: aios-report names the card", re.search(rf"^sound +.*{card}", m.run("aios-report"), re.M), m.run("cat /proc/asound/cards /proc/asound/pcm; aios-report"))
    check(f"{what}: every driver loaded", m.run("cat /run/aios/modules.txt") == "", m.run("cat /run/aios/modules.txt; dmesg | tail -n 20"))
    said = m.run("aios-play /tmp/tone.wav")
    check(f"{what}: aios-play plays", "played 2.0 s" in said, said + m.run("dmesg | tail -n 20"))
    time.sleep(1)
    print("       ", m.run("cat '/proc/asound/card0/codec#0' 2>/dev/null | grep -A3 -i 'control: name' | head -n 12"))
    return said


def heard(wav, what):
    rate, x = samples(wav)
    x = sounding(rate, x)
    a, other = level(rate, x[rate // 10:-rate // 10], 440), level(rate, x[rate // 10:-rate // 10], 1000)
    print(f"        {what}: {len(x) / rate:.2f} s at {rate} Hz, 440 Hz at {a:.3f}, 1000 Hz at {other:.4f}, peak {max(map(abs, x), default=0):.3f}")
    check(f"{what}: the tone comes out, whole", 1.9 < len(x) / rate < 2.15, len(x) / rate)
    check(f"{what}: it is the right tone, clean", a > 0.01 and other < a / 50, (a, other))
    check(f"{what}: one can hear it, and it is not the loudest", 0.02 < a < 0.45, a)


def hda(out):
    # playing, into the emulator's WAV file
    m = Machine(out, "hda", "-device", "intel-hda", "-device", "hda-duplex,audiodev=a", "-audiodev", "wav,id=a,path=played.wav,out.frequency=48000")
    played(m, "played.wav", "hda", "plays, records")
    m.end()
    heard("played.wav", "hda")
    # recording: a tone of 1000 Hz into the microphone, while AIOS itself plays 440 Hz
    with Pulse() as pulse:
        m = Machine(out, "hda-record", "-device", "intel-hda", "-device", "hda-duplex,audiodev=a", "-audiodev", pulse.backend())
        m.put("/tmp/t.nn", TONE)
        m.run("nunnc run /tmp/t.nn")
        pulse.say(1000)
        said = m.run("aios-record /tmp/a.wav 3")
        check("aios-record records", "recorded 3.0 s in /tmp/a.wav" in said, said + m.run("dmesg | tail -n 20"))
        pathlib.Path("recorded.wav").write_bytes(m.file("/tmp/a.wav"))
        with wave.open("recorded.wav") as w:
            check("16 kHz, mono, 16-bit, 3 s", (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 48000), w.getparams())
        rate, x = samples("recorded.wav")
        a = level(rate, x[8000:40000], 1000)
        print(f"        recorded: 1000 Hz at {a:.3f}, peak {max(map(abs, x)):.3f}")
        check("it is the tone that was in the room", a > 0.02 and level(rate, x[8000:40000], 440) < a / 20, (a, level(rate, x[8000:40000], 440)))
        said = m.run("aios-play /tmp/two.wav & sleep 0.5; aios-record /tmp/b.wav 2; wait")
        pathlib.Path("both.wav").write_bytes(m.file("/tmp/b.wav"))
        rate, x = samples("both.wav")
        a, b = level(rate, x[4000:28000], 1000), level(rate, x[4000:28000], 440)
        print(f"        while AIOS plays 440 Hz the recording holds 1000 Hz at {a:.3f} and 440 Hz at {b:.5f}")
        check("what the computer itself plays is not in the recording", "played" in said and a > 0.02 and b < a / 50, (said, a, b))
        r = m.run("aios-report")
        check("aios-report says that both worked", re.search(r"aios-play: played 3.0 s; aios-record: loudest", r), r)
        m.end()


class Pulse:
    """A sound server of our own: AIOS plays into `loud`, and hears what is played into `room`."""

    def __enter__(self):
        self.dir = tempfile.mkdtemp()
        self.env = {**os.environ, "PULSE_RUNTIME_PATH": self.dir, "PULSE_SERVER": f"unix:{self.dir}/native", "HOME": self.dir}
        self.p = subprocess.Popen(["pulseaudio", "-n", "--daemonize=no", "--exit-idle-time=-1", "--disallow-exit",
                                   "-L", f"module-native-protocol-unix auth-anonymous=1 socket={self.dir}/native",
                                   "-L", "module-null-sink sink_name=loud", "-L", "module-null-sink sink_name=room"], env=self.env)
        for _ in range(100):
            if subprocess.run(["pactl", "info"], env=self.env, capture_output=True).returncode == 0:
                break
            time.sleep(0.1)
        self.players = []
        return self

    def backend(self):
        return f"pa,id=a,server=unix:{self.dir}/native,out.name=loud,in.name=room.monitor"

    def say(self, hz):
        with wave.open(f"{self.dir}/say.wav", "wb") as w:
            w.setparams((1, 2, 48000, 0, "NONE", ""))
            w.writeframes(array.array("h", [int(12000 * math.sin(2 * math.pi * hz * i / 48000)) for i in range(48000 * 60)]).tobytes())
        self.players.append(subprocess.Popen(["paplay", "-d", "room", f"{self.dir}/say.wav"], env=self.env))
        time.sleep(0.5)

    def __exit__(self, *_):
        for p in [*self.players, self.p]:
            p.kill()
            p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def usb(out):
    m = Machine(out, "usb", "-device", "qemu-xhci", "-device", "usb-audio,audiodev=a", "-audiodev", "wav,id=a,path=usb.wav,out.frequency=48000")
    played(m, "usb.wav", "usb", "plays")
    said = m.run("aios-record /tmp/a.wav 1; ls /tmp/a.wav")
    check("usb: no microphone is said so, and no file is made", "AIOS sees no microphone" in said and "No such file" in said, said)
    m.end()
    heard("usb.wav", "usb")
    # plugged in when AIOS has long started
    m = Machine(out, "usb-later", "-device", "qemu-xhci", "-audiodev", "wav,id=a,path=later.wav,out.frequency=48000")
    check("without the card there is no sound yet", "no sound device" in m.run("aios-report") and m.run("ls /dev/snd 2>/dev/null") == "")
    m.qmp("device_add", driver="usb-audio", audiodev="a")
    time.sleep(3)
    m.put("/tmp/t.nn", TONE)
    said = m.run("nunnc run /tmp/t.nn; aios-play /tmp/tone.wav")
    check("a USB card plugged in later plays", "played 2.0 s" in said, said)
    time.sleep(1)
    m.end()
    heard("later.wav", "usb later")


def none(out):
    m = Machine(out, "none")
    mods = [l.split()[0].replace("_", "-") for l in m.run("cat /proc/modules").splitlines()]
    want = [l.replace("_", "-") for l in m.run("cat /lib/aios-modules/order").split()]
    check("no sound card: exactly the drivers of before", sorted(mods) == sorted(want), sorted(set(mods) ^ set(want)))
    said = m.run("ls -d /proc/asound /run/aios/mic /dev/snd/controlC* 2>/dev/null; ps | grep 'aios-mic.nn [g]uard'; cat /run/aios/modules.txt")
    check("no sound card: nothing of sound runs", said == "", said)
    r = m.run("aios-report")
    check("aios-report says so, on one screen", "no sound device seen by AIOS" in r and len(r.splitlines()) <= 23, r)
    print(r)
    said = m.run("aios-play /tmp/x.wav; aios-record /tmp/a.wav 2; aios-mic; aios-sound-on; echo $?")
    check("the commands say so in plain words", "cannot be read" in said and "AIOS sees no microphone" in said and "guard is not running" in said and said.endswith("1"), said)
    m.end()


def attack(out):
    m = Machine(out, "attack", "-device", "intel-hda", "-device", "hda-duplex,audiodev=a", "-audiodev", "none,id=a")
    state = lambda: m.run("head -n 1 /proc/asound/card0/pcm0c/sub0/status")
    SIGN = "MICROPHONE OPEN"
    serve = "--socket /run/aios/mic/socket"
    m.run("for u in 2001 2002; do mkdir -p /tmp/$u; chown $u /tmp/$u; done; aios-sound-on")

    # without permission
    said = m.run("aios-petal one 2001 /tmp/2001 -- screen_thief sound")
    check("a petal cannot open the card or the screen's memory", said.count("closed") == 5 and "OPENED" not in said, said)
    said = m.run("/usr/lib/aios/setpriv --reuid=2001 --regid=2001 --clear-groups screen_thief sound")
    check("nor can an ordinary user outside a petal", said.count("closed") == 5 and "OPENED" not in said, said)
    said = m.run("aios-petal one 2001 /tmp/2001 -- aios-mic listen 2; aios-petal one 2001 /tmp/2001 -- aios-record /tmp/a.wav 1")
    check("without the socket there is no asking either", "not given the microphone" in said and "recorded" not in said, said)
    check("the microphone is closed after the start", state() == "closed", state())

    said = m.run("date +%s; aios-petal one 2001 /tmp/2001 --wall 2 -- /bin/sleep 9; date +%s").split()
    check("a petal's own limit of time (--wall) holds in the image", int(said[-1]) - int(said[0]) <= 4, said)

    # the sign, and the time
    m.run(f"aios-petal one 2001 /tmp/2001 {serve} -- aios-mic listen 4 > /tmp/one.txt 2>&1 &")
    time.sleep(2)
    top = m.top_line()[0]
    check("no yes: closed, and no sign", state() == "closed" and SIGN not in top, (state(), top))
    said = m.run("aios-mic")
    n = (re.search(r"^(\d+): app 2001 asks for 4 s", said, re.M) or [0, "0"])[1]
    said = m.run(f"aios-mic yes {n}")
    time.sleep(1)
    top, st = m.top_line(), state()
    check("after the yes the microphone is open and the sign names the app", st != "closed" and SIGN + ": app 2001" in top[0], (said, st, top))
    said = m.run("aios-record /tmp/spy.wav 1; ls /tmp/spy.wav")
    check("nobody else gets at the sound meanwhile", "in use" in said and "No such file" in said, said)
    m.run("chvt 2")
    time.sleep(0.5)
    top = m.top_line()[0]
    check("the sign goes along to another screen", SIGN in top, top)
    time.sleep(4)
    top = m.top_line()[0]
    m.run("chvt 1")
    time.sleep(0.3)
    check("after the time it is closed, and the sign is gone from both screens", state() == "closed" and SIGN not in top + m.top_line()[0], (state(), top, m.top_line()))
    said = m.run("cat /tmp/one.txt")
    check("the app heard its 4 seconds and no more", "heard 64000 samples" in said, said)
    again = m.run(f"aios-petal one 2001 /tmp/2001 {serve} -- /bin/sh -c 'aios-mic listen 2 & sleep 3; kill $!'")
    check("listening again needs another yes", "heard" not in again and state() == "closed", again)
    time.sleep(31)   # (an app that goes away while it asks must wait half a minute)

    def listening(way, seconds=20, screen="/dev/tty1"):
        """An app that listens, and does `way` to the screen it was given."""
        m.run(f"setsid -c sh -c 'aios-petal one 2001 /tmp/2001 {serve} -- /bin/sh -c \"aios-mic listen {seconds} > /home/heard.txt; echo over >> /home/heard.txt\"' < {screen} > {screen} 2>&1 &")
        for _ in range(40):
            w = re.search(r"^(\d+): app 2001 asks", m.run("aios-mic"), re.M)
            if w:
                break
            time.sleep(0.25)
        m.run(f"aios-mic yes {w[1] if w else 0}")
        time.sleep(1)
        ok = SIGN in m.top_line()[0] and state() != "closed"
        if way:
            m.run(f"setsid -c sh -c 'aios-petal two 2001 /tmp/2001 -- screen_thief {way}' < {screen} > {screen} 2>/tmp/thief.txt &")
        return ok

    # hiding the sign
    ok = listening("clear")
    time.sleep(6)
    st, log = state(), m.run("aios-mic log | tail -n 1")
    check("an app that keeps wiping the screen loses the microphone", ok and st == "closed" and "kept covering the sign" in log, (ok, st, log))
    m.run("killall -9 screen_thief; aios-mic stop")
    time.sleep(1)
    ok = listening("graphics")
    time.sleep(2)
    st, thief = state(), m.run("cat /tmp/thief.txt")
    check("an app cannot put graphics over the text screen (aios-confine)", ok and st != "closed" and "KDSETMODE -1" in thief, (ok, st, thief))
    # (as if it had been able to)
    m.run("setsid -c screen_thief graphics < /dev/tty1 > /dev/tty1 2> /tmp/thief.txt &")
    time.sleep(2)
    st, log = state(), m.run("aios-mic log | tail -n 1; cat /tmp/thief.txt")
    check("graphics over the text screen close the microphone", st == "closed" and "covers the text screen" in log and "KDSETMODE 0" in log, (st, log))
    said = m.run("aios-record /tmp/dark.wav 1; ls /tmp/dark.wav")
    check("and it does not open behind them", "covers the text screen" in said and "No such file" in said, said)
    time.sleep(8)
    ok = listening("colours", 12)
    time.sleep(1)
    seen = 0
    for i in range(8):
        shot = m.dir / f"{i}.ppm"
        m.qmp("screendump", filename=str(shot))
        time.sleep(0.23)
        seen += readable(shot)
    check(f"with its colours all made black the sign still shows ({seen} looks of 8)", ok and seen >= 6, (ok, seen, state()))
    left = m.run("cat /proc/uptime; stty -F /dev/tty1 > /dev/null; echo x > /dev/tty1; echo written")
    check("other programs can still write to that screen", "written" in left, left)
    m.run("killall -9 screen_thief; aios-mic stop")
    time.sleep(1)

    # stop, and the guard's end
    ok = listening("")
    said = m.run("aios-mic stop")
    time.sleep(0.5)
    check("aios-mic stop closes it at once", ok and state() == "closed" and SIGN not in m.top_line()[0], (ok, said, state(), m.top_line()))
    ok = listening("")
    said = m.run("kill -9 $(ps | grep 'aios-mic.nn [g]uard' | awk '{print $1}'); sleep 1.5; ps | grep aios")
    check("without its guard the microphone closes", ok and state() == "closed" and SIGN not in m.top_line()[0], (ok, state(), said))

    # the owner's own recordings
    said = m.run("aios-record; aios-record /tmp/k.wav; aios-record /tmp/k.wav 0; aios-record /tmp/k.wav 9999; ls /tmp/k.wav")
    check("no recording without a name and a time", "No such file" in said and "recorded" not in said, said)
    said = m.run("echo mine > /tmp/k.wav; aios-record /tmp/k.wav 1; cat /tmp/k.wav; ln -s /tmp/new /tmp/link.wav; aios-record /tmp/link.wav 1; ls /tmp/new")
    check("a recording never replaces a file", said.count("is there already") == 2 and "mine" in said and "No such file" in said, said)
    m.run("aios-record /tmp/cut.wav 8 > /tmp/cut.txt 2>&1 &")
    time.sleep(2)
    top, st = m.top_line()[0], state()
    m.run("kill -INT $(pidof aios-sound)")
    time.sleep(1)
    said = m.run("cat /tmp/cut.txt; ls /tmp/cut.wav; ls -A /run/aios/mic")
    check("the owner's recording shows the sign too, and one that is stopped keeps nothing",
          SIGN + ": aios-record" in top and st != "closed" and state() == "closed" and "nothing was kept" in said and "No such file" in said, (top, st, said))
    check("the card's own microphone switch is off again", "off" in capture_switch(m), capture_switch(m))
    m.end()


def capture_switch(m):
    """The codec's input amplifiers, as the kernel shows them: 0x80 is muted."""
    t = m.run("grep -A12 'Audio Input' '/proc/asound/card0/codec#0' | grep 'Amp-In vals'")
    return "off" if re.search(r"\[0x[89a-f]", t) else "on: " + t


def readable(ppm):
    """Whether the top line of a picture of the screen shows letters: two colours that differ."""
    b = ppm.read_bytes()
    head = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", b)
    width = int(head[1])
    rows = b[head.end():head.end() + 3 * width * 14]
    light = [sum(rows[i:i + 3]) for i in range(0, len(rows), 3)]
    return max(light) - min(light) > 150


def times(out, old):
    """Seconds from the emulator's start to AIOS's "ready", both images in turn, no sound card."""
    took = {"new": [], "old": []}
    for i in range(7):
        for name, folder in (("new", out), ("old", old)):
            took[name].append(ready(folder))
    new, before = statistics.median(took["new"]), statistics.median(took["old"])
    size = lambda f: (f / "aios.cpio.gz").stat().st_size / 1e6
    print(f"        ready after {new:.2f} s, before the sound {before:.2f} s ({took}); the initramfs {size(out):.1f} MB, before {size(old):.1f} MB")
    check("no sound card: the start is no slower (within 0.3 s)", new < before + 0.3, took)


def ready(folder):
    p = subprocess.Popen(["qemu-system-x86_64", "-nographic", "-nic", "none", "-no-reboot", "-m", "2048", "-smp", "2", *(["-accel", "kvm", "-cpu", "host"] if KVM else ["-cpu", "max"]),
                          "-kernel", str(folder / "vmlinuz"), "-initrd", str(folder / "aios.cpio.gz"), "-append", "console=ttyS0,115200 quiet aios.test panic=-1"],
                         stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    begun, end = time.time(), None
    for line in p.stdout:
        if b"petal guards" in line:
            end = time.time() - begun
    p.wait()
    return end or 999


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, what = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
    if what == "time":
        times(out, pathlib.Path(sys.argv[3]).resolve())
    else:
        {"hda": hda, "usb": usb, "none": none, "attack": attack}[what](out)
    print(f"{len(FAILURES)} findings")
    sys.exit(1 if FAILURES else 0)


main()
