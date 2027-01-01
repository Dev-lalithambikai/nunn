#!/usr/bin/env python3
"""Starts the kernel in the QEMU emulator and reads what it writes on the serial port.

    sh kernel/build.sh && python3 kernel/tests/run.py

One start goes through every milestone (a line, memory, traps and clock, two tasks taking
turns, programs in petals, hostile programs, messages, memory on request, what petals leave
behind); the others each make the kernel itself do something wrong, or damage a petal's page tables,
which it must report instead of starting again in silence."""
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
KERNEL = HERE / "out" / "kernel.elf"
failed = 0


def start(cpu="max", memory="128M", test=0, seconds=60, extra=()):
    """The kernel's lines, until it stops, is silent for good, or the time is up."""
    command = ["qemu-system-x86_64", "-cpu", cpu, "-m", memory, "-kernel", str(KERNEL),
               "-append", "test=%d" % test, "-display", "none", "-monitor", "none",
               "-serial", "stdio", "-no-reboot", "-net", "none", *extra]
    qemu = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = threading.Timer(seconds, qemu.kill)
    timer.start()
    lines = []
    for raw in qemu.stdout:
        lines.append(raw.decode("ascii", "replace").rstrip())
        # the last thing it says, whichever way it ends
        if re.search(r"^kernel: done|FAILED|BROKEN|is the address it wanted|fault 8 |^stopped at|was damaged|was too small", lines[-1]) \
                and not any("stopped petal" in x for x in lines[-3:]):
            break
    late = not timer.is_alive()
    timer.cancel()
    qemu.kill()
    qemu.wait()
    if late:
        lines.append("(nothing more in %d seconds)" % seconds)
    return lines


def devices_run(name, extra=()):
    """Test 9 with somebody typing: gives the kernel's lines and the text on its screen."""
    work = Path(tempfile.mkdtemp())
    command = ["qemu-system-x86_64", "-cpu", "max", "-m", "128M", "-kernel", str(KERNEL), "-append", "test=9",
               "-display", "none", "-monitor", "none", "-qmp", "unix:%s,server=on,wait=off" % (work / "qmp"),
               "-serial", "stdio", "-no-reboot", "-net", "none", *extra]
    qemu = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = threading.Timer(60, qemu.kill)
    timer.start()
    monitor = socket.socket(socket.AF_UNIX)
    monitor.settimeout(10)
    answers = None

    def tell(order, **arguments):
        """One command of QEMU's machine protocol; its answer, events passed over."""
        monitor.sendall((json.dumps({"execute": order, "arguments": arguments}) + "\n").encode())
        while True:
            answer = json.loads(answers.readline())
            if "return" in answer or "error" in answer:
                return answer

    lines, screen = [], []
    for raw in qemu.stdout:
        lines.append(raw.decode("ascii", "replace").rstrip())
        if lines[-1].endswith("type now"):
            monitor.connect(str(work / "qmp"))
            answers = monitor.makefile("r")
            answers.readline()                  # its greeting
            tell("qmp_capabilities")
            for key in "h", "shift-i", "spc", "4", "2", "ret":
                tell("human-monitor-command", **{"command-line": "sendkey " + key})
                time.sleep(0.15)
        # a petal's fault is expected here: read on to the kernel's last line
        if re.search(r"^kernel: done|FAILED|^kernel: a fault in the kernel|^stopped at|was damaged|was too small", lines[-1]):
            if answers and lines[-1] == "kernel: done":
                answer = tell("pmemsave", val=0xB8000, size=4000, filename=str(work / "screen"))
                if "error" in answer:
                    screen = ["QEMU: %s" % answer["error"]]
                else:
                    cells = (work / "screen").read_bytes()[::2].decode("ascii", "replace")
                    screen = [cells[i:i + 80].rstrip() for i in range(0, 2000, 80)]
            break
    timer.cancel()
    qemu.kill()
    qemu.wait()
    monitor.close()
    shutil.rmtree(work)
    return lines, screen


def expect(name, lines, wanted, forbidden=("BROKEN", "FAILED", "was damaged", "was too small")):
    """Every pattern in `wanted` must match a line, each after the one before."""
    global failed
    at, missing = 0, None
    for pattern in wanted:
        while at < len(lines) and not re.search(pattern, lines[at]):
            at += 1
        if at == len(lines):
            missing = pattern
            break
        at += 1
    bad = [x for x in lines if any(f in x for f in forbidden)]
    if missing or bad:
        failed += 1
        print("FAILED %s: %s" % (name, "no line like /%s/ in its place" % missing if missing else bad[0]))
        print("\n".join("    " + x for x in lines))
    else:
        print("ok     %s" % name)
    return not (missing or bad)


# how each hostile program (programs/attack.nn) must end: the fault that stopped it
FAULTS = {1: "14", 2: "14", 3: "14", 4: "13", 5: "13", 6: "13", 7: "14", 8: "14", 9: "13", 10: "1[23]",
          11: "6", 12: "14", 13: "14", 18: "14", 19: "6", 20: "1", 21: "13"}


def whole_run(name, guards, **how):
    lines = start(**how)
    good = expect(name + ": it starts", lines, [r"^AIOS kernel"])
    good &= expect(name + ": memory", lines, [
        r"^guards of the processor in use: %s$" % guards, r"^memory: \d+ pages of 4 KiB free$",
        r"^memory: every page taken and given back$"])
    good &= expect(name + ": the clock ticks", lines, [r"^clock: 10 ticks came: true$"])
    good &= expect(name + ": cleans its memory while idle", lines, [r"^memory: all of it is clean, after \d+ ticks$"])
    good &= expect(name + ": two tasks take turns", lines, [r"^tasks: 1 and 2 took turns: 5 and [45]$|"
                                                           r"^tasks: 1 and 2 took turns: [45] and 5$"])
    # each petal's lines in its order, the two mixed: neither waited for the other's end
    own = [r"hello, my number is %d$", r"turn 1 sum of squares to 100 is 338350$", r"turn 2 .* is 2686700$",
           r"turn 3 .* is 9045050$", r"goodbye, my number is still %d$"]
    for petal in 1, 2:
        good &= expect(name + ": program %d" % petal, lines,
                       [r"^\[%d\] " % petal + (x % (petal + 6) if "%d" in x else x) for x in own]
                       + [r"^programs: ended with 0 and 0$"])
    good &= expect(name + ": two programs take turns", lines, [r"^\[1\] hello", r"^\[2\] hello", r"^\[1\] goodbye"])
    wanted = []
    for n in range(1, 22):
        if n in FAULTS:
            wanted += [r"^kernel: stopped petal 1 - it did", r"is where it was, fault %s error" % FAULTS[n]]
        if n == 14:
            wanted.append(r"^kernel: stopped petal 1 - it used up its time$")
        if n == 15:
            wanted += [r"^\[1\] refused %d$" % k for k in range(1, 9)]
        if n == 17:
            wanted.append(r"^\[1\] stopped at line \d+: this whole number is too big")
        wanted.append(r"^attack %d ended with %s - the kernel goes on$" % (n, {15: "0", 16: "-1", 17: "1"}.get(n, "-1000")))
    wanted += [r"^\[1\] hello, my number is 9$", r"^a good program still runs after them$"]
    good &= expect(name + ": hostile programs are stopped, the kernel goes on", lines, wanted)
    good &= expect(name + ": giving way early saves no time", lines, [
        r"^kernel: stopped petal 1 - it used up its time$", r"^kernel: stopped petal 1 - it used up its time$",
        r"^kernel: stopped petal 2 - it used up its time$", r"^time: ended with -1000 and -1000$"])
    for petal in 2, 3:
        good &= expect(name + ": petal %d asks the service" % petal, lines,
                       [r"^\[%d\] asked %d and petal 1 said %d$" % (petal, n, 2 * n) for n in (100, 200, 300)]
                       + [r"^messages: ended with 0 0 0$"])
    good &= expect(name + ": no messages without the right", lines,
                   [r"^\[1\] answered 6 questions$"] + [r"^\[1\] refused %d$" % k for k in range(1, 8)]
                   + [r"^kernel: stopped petal 2 - it waits for a message nobody can send$",
                      r"^messages: without rights ended with 0 and -1000$"])
    good &= expect(name + ": a shared page goes one way", lines,
                   [r"^\[2\] read 512 shared numbers, their sum is %d$" % sum(i * i for i in range(512)),
                    r"^kernel: stopped petal 2 - it did", r"is where it was, fault 14 error 7$",
                    r"^0x8040000000 is the address it wanted$", r"^shared memory: ended with 0 and -1000$"])
    good &= expect(name + ": a petal gets no more memory than it may, and all it was promised", lines,
                   [r"^memory limits: too large and started: 0 - pages of their neighbour: 64$",
                    r"^\[1\] hello, my number is 10$", r"^\[1\] goodbye, my number is still 10$"])
    good &= expect(name + ": the clock does not wait for a large program", lines,
                   [r"^clock: ticks while \d+ pages were taken: \d+$",
                    r"^clock: ticks while \d+ more were taken: \d+ - they gave back \d+$"])
    good &= expect(name + ": a petal sees only its own pages", lines,
                   [r"^\[1\] looked at 1520 places, saw 0$", r"^\[1\] asked for 8192 entries of a local table, saw 0$",
                    r"^kinds of pages, flags: ended with 0 and -1000$"])
    good &= expect(name + ": the kernel does not work with a petal's flags", lines,
                   [r"^\[2\] kept its flags$", r"^kernel: stopped petal 2 - it used up its time$", r"^kinds of pages, flags: "])
    good &= expect(name + ": no register leads from petal to petal", lines,
                   [r"^\[[12]\] saw no marks of another petal$"] * 2)
    # memory on request: the hostile one first, its neighbour's lines at any place among its own
    for n, ends, wanted in [
        (31, "-1000", [r"^\[1\] refused %d$" % k for k in range(1, 26)]
             + [r"^kernel: stopped petal 1 - it did", r"fault 14 error 4$", r"^0xc000000000 is the address it wanted$"]),
        (32, "-1000", [r"^kernel: stopped petal 1 - it did", r"fault 14 error 21$", r"^0xc000000000 is the address it wanted$"]),
        (33, "0", [r"^\[1\] refused 1$", r"^\[1\] refused 2$"]),
        (34, "-1000", [r"^\[1\] gave pages back and got others ten times and more, saw no old one$",
                       r"^kernel: stopped petal 1 - it used up its time$"])]:
        its = [x for x in lines if re.search(r"^memory on request: %d " % n, x)]
        part = lines[:lines.index(its[0]) + 1] if its else lines
        start_at = max([i for i, x in enumerate(part[:-1]) if re.search(r"^memory on request: |^\[[12]\] saw no marks", x)] or [0])
        good &= expect(name + ": memory on request, hostile program %d" % n, part[start_at:],
                       wanted + [r"^memory on request: %d ended with %s - its neighbour with 0$" % (n, ends)])
        good &= expect(name + ": its neighbour gets its memory, and only zeros in it", part[start_at:], [
            r"^\[2\] asked for 32 pages, only zeros in them: true$",
            r"^\[2\] primes below 131072 are 12251 and their sum is 761593692$",
            r"^\[2\] gave them back and asked again, only zeros in them: true$"])
    # 6,144 words of its stack, and more: its registers on the kernel's stack
    good &= expect(name + ": an ended petal leaves nothing behind", lines,
                   [r"^secrets: when their petal ends, in words: 6[1-9]\d\d - after a rest: 0$",
                    r"^kernel: stopped petal 2 - it used up its time$",
                    r"^secrets: beside a busy petal, 30 after \d+ ticks: 0$",
                    r"^kernel: stopped petal 2 - it used up its time$",
                    r"^secrets: beside a busy petal, 36 after \d+ ticks: 0$",
                    r"^secrets: of one that lives on, in words: 4096 - when it has given them back: 0$",
                    r"^kernel: stopped petal 1 - it waits for a message nobody can send$"])
    good &= expect(name + ": nothing is lost, and all is clean", lines,
                   [r"^memory: all of it came back: true$", r"^memory: nothing is left in it: true$", r"^kernel: done$"])
    for line in lines:                          # what it measured, for whoever reads this
        if re.search(r"^memory: all of it is clean|^secrets: |^clock: ticks while ", line):
            print("       " + line)
    return good


def main():
    if not whole_run("processor with guards", "true"):
        # what the processor did, for whoever reads this on a build machine
        log = HERE / "out" / "qemu.log"
        start(seconds=20, extra=("-d", "int,cpu_reset,guest_errors", "-D", str(log)))
        print("the emulator's log of interrupts, its start and end:")
        text = log.read_text(errors="replace").splitlines()
        print("\n".join(text[:150] + ["..."] + text[-150:] if len(text) > 300 else text))
    whole_run("plain processor", "false", cpu="qemu64")
    whole_run("8 MiB of memory", "true", memory="8M")
    whole_run("4 GiB of memory", "true", memory="4G", seconds=300)
    fault = r"^kernel: a fault in the kernel itself, stopping$"
    for n, name, wanted in [
        (1, "the kernel follows an address never set", [fault, r"fault 14 error 0$", r"^0x8 is the address"]),
        (2, "the kernel writes over its own code", [fault, r"fault 14 error 3$"]),
        (3, "the kernel runs data", [fault, r"fault 14 error 17$"]),
        (4, "the kernel's stack is gone", [fault, r"fault 8 error 0$"]),
        (5, "a sum in the kernel is too big", [r"^stopped at line \d+: this whole number is too big for 64 bits$"]),
    ]:
        lines = start(test=n, seconds=30)
        expect("reported: " + name, lines, wanted)
    # page tables that are in use and lead to the kernel's own part: noticed before it is lost
    for n, name in (6, "gives a page back"), (7, "asks for one more"):
        expect("reported: a petal's page tables are damaged when it " + name, start(test=n, seconds=30),
               [r"^kernel: the memory of task 1 was damaged$"], forbidden=("BROKEN", "FAILED"))
    disk = Path(tempfile.mkdtemp()) / "disk.img"      # eight sectors, each saying which it is
    disk.write_bytes(b"".join((b"sector %d here" % i).ljust(512, b".") for i in range(8)))
    lines, screen = devices_run("devices", ("-drive", "file=%s,format=raw,if=ide,index=0,media=disk" % disk))
    shutil.rmtree(disk.parent)
    expect("disk: a petal reads its own sectors and no others", lines,
           [r"^\[1\] sector 2 here$", r"^\[1\] sector 3 here$"] + [r"^\[1\] refused %d$" % k for k in range(1, 8)]
           + [r"^kernel: stopped petal 1 - it did", r"fault 13 error"])
    expect("disk: nothing for a petal with no sectors", lines, [r"^\[2\] refused 1$"])
    expect("disk: the petals end", lines, [r"^disk: ended with -1000 and 0$", r"^kernel: done$"])
    expect("keyboard: what is typed reaches the petal that has it", lines,
           [r"^\[1\] type now$", r"^\[1\] hI 42$", r"^keyboard: ended with 0 and -1000$", r"^kernel: done$"])
    expect("keyboard: another petal gets no key", lines,
           [r"type now$", r"^\[2\] refused 1$", r"^kernel: stopped petal 2 - it did", r"fault 13 error"])
    expect("screen: its memory is closed to petals", lines,
           [r"^kernel: stopped petal 1 - it did", r"fault 14 error 7$", r"^0xb8000 is the address", r"^screen: ended with -1000$"])
    for name, good in (
            ("what the kernel says is on it", "kernel: done" in screen),
            ("what is typed and printed is on it", "[1] hI 42" in screen),
            ("a long line goes on behind a mark", any(x.startswith("> kkkkkk") for x in screen)),
            ("no line begins with a petal's words", not any(x.startswith(("kkk", "xxx")) for x in screen))):
        expect("screen: " + name, ["yes" if good else "no"] + screen, [r"^yes$"], forbidden=())
    lines, screen = devices_run("no disk")
    expect("disk: none there, and nobody waits for it", lines, [r"^\[1\] no disk$", r"^kernel: done$"])
    # a processor without 64 bits is told apart, not crashed on
    expect("a 32-bit processor", start(cpu="qemu32", seconds=5), [r"^This processor has no 64-bit mode"])
    print("kernel: %s" % ("%d FAILED" % failed if failed else "all tests passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
