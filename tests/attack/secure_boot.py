#!/usr/bin/env python3
"""Attack lab: UEFI Secure Boot of the AIOS image with the owner's own keys (decision 192),
in the emulator: QEMU with OVMF's Secure Boot build, its settings in protected flash.

    python3 tests/attack/secure_boot.py OUT KEYS [--start-only]

OUT: where `AIOS_TEST=1 sh tools/make_secure_image.sh` put aios.efi, aios-unsigned.efi and
aios-secure.img; KEYS: the folder of tools/make_secure_keys.sh it was signed with. The
emulated machine trusts only those keys. It must start the signed image and refuse: the
same image without a signature; with one bit changed in the loader, the kernel, the
initramfs or the command line; signed with someone else's key; and (when it is installed)
Ubuntu's boot loader with Microsoft's signature. A command line given from outside must
change nothing. That the refused images do start with Secure Boot off is checked too, so a
refusal is the firmware's and not a broken image's. --start-only checks just that the
signed image starts (for a second, larger image with real models in it).
Needs qemu-system-x86_64, OVMF, virt-fw-vars (python3-virt-firmware), sbsign, efitools.
"""
import os, pathlib, select, shutil, struct, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OVMF = pathlib.Path("/usr/share/OVMF")
BOOTED, READY = b"=== AIOS: booted", b"=== AIOS: ready"
REFUSED = (b"Access Denied", b"Security Violation")


def run(*cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{cmd[0]} failed:\n{r.stdout}{r.stderr}")
    return r.stdout


def boot(name, tmp, variables, *drive, seconds=600):
    """Starts the machine; its console output until it is ready, refuses, or time is up."""
    v = tmp / "vars.fd"
    shutil.copy(variables, v)
    accel = ["-accel", "kvm", "-cpu", "host"] if os.access("/dev/kvm", os.W_OK) else ["-accel", "tcg", "-cpu", "max"]
    cmd = ["qemu-system-x86_64", "-machine", "q35,smm=on", *accel, "-m", "4096", "-nographic", "-no-reboot", "-net", "none",
           "-global", "driver=cfi.pflash01,property=secure,value=on", "-global", "ICH9-LPC.disable_s3=1",
           "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={OVMF / 'OVMF_CODE_4M.secboot.fd'}",
           "-drive", f"if=pflash,format=raw,unit=1,file={v}", *map(str, drive)]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out, end = b"", time.time() + seconds
    while time.time() < end:
        if select.select([p.stdout], [], [], 1)[0]:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                break
            out += d
            if READY in out:
                break
            if any(r in out for r in (*REFUSED, b"Not Found")) and end - time.time() > 15:
                end = time.time() + 15      # refused: a while longer, in case it starts all the same
    p.kill()
    p.wait()
    pathlib.Path(f"secure-boot-{name.replace(' ', '-')}.log").write_bytes(out)
    return out


def section(efi, name):
    """(file offset, size) of a section of a PE program."""
    pe = struct.unpack_from("<I", efi, 0x3c)[0]
    count, opt = struct.unpack_from("<H", efi, pe + 6)[0], struct.unpack_from("<H", efi, pe + 20)[0]
    for i in range(count):
        at = pe + 24 + opt + 40 * i
        if efi[at:at + 8].rstrip(b"\0") == name:
            size, _, raw, start = struct.unpack_from("<IIII", efi, at + 8)
            return start, min(size, raw)
    sys.exit(f"no section {name} in the image")


def main():
    start_only = sys.argv[3:] == ["--start-only"]
    if len(sys.argv) != 3 and not start_only:
        sys.exit(__doc__)
    out, keys = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    failures = []

    def check(what, ok, log):
        print(("ok      " if ok else "FAILED  ") + what, flush=True)
        if not ok:
            failures.append(what)
            print("        the console said: ..." + repr(log[-700:]))
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        guid = (keys / "guid").read_text().strip()
        ours = tmp / "ours.fd"
        run("virt-fw-vars", "--input", OVMF / "OVMF_VARS_4M.fd", "--output", ours, "--set-pk", guid, keys / "PK.crt",
            "--add-kek", guid, keys / "KEK.crt", "--add-db", guid, keys / "db.crt", "--secure-boot")
        off = OVMF / "OVMF_VARS_4M.fd"

        def stick(efi):
            """A disk whose only program is efi."""
            d = tmp / "esp"
            shutil.rmtree(d, ignore_errors=True)
            (d / "EFI" / "BOOT").mkdir(parents=True)
            shutil.copy(efi, d / "EFI" / "BOOT" / "BOOTX64.EFI")
            return ["-drive", f"if=none,id=d,format=raw,file=fat:rw:{d}", "-device", "virtio-blk-pci,drive=d,bootindex=0"]

        img = ["-drive", f"if=none,id=stick,format=raw,readonly=on,file={out / 'aios-secure.img'}"]
        disk = ["-device", "virtio-blk-pci,drive=stick,bootindex=0"]
        usb = ["-device", "qemu-xhci", "-device", "usb-storage,drive=stick,bootindex=0"]
        signed, unsigned = out / "aios.efi", out / "aios-unsigned.efi"
        r = boot("signed large" if start_only else "signed stick", tmp, ours, *img, *disk)
        check("the signed disk image starts with Secure Boot on", READY in r and b"secure boot: on" in r, r)
        check("the kernel is locked down", b"kernel lockdown: integrity" in r, r)
        if start_only:
            print(f"{len(failures)} findings")
            sys.exit(1 if failures else 0)
        # as a USB stick: this emulated firmware finds the very same USB disk in about half
        # its starts and says "Not Found" in the others (measured in CI, 32 starts), so a
        # few tries; only a refusal, or never finding it, is reported
        for _ in range(8):
            r = boot("signed usb", tmp, ours, *img, *usb, seconds=90)
            if b"Not Found" not in r:
                break
        if b"Not Found" in r:
            print("note: the emulated firmware never found the USB disk, so starting from USB was not checked")
        else:
            check("the signed image starts from a USB stick", READY in r and b"secure boot: on" in r, r)
        r = boot("signed", tmp, ours, *stick(signed))
        check("the signed program starts from a plain disk too", READY in r and b"secure boot: on" in r, r)
        r = boot("unsigned off", tmp, off, *stick(unsigned))
        check("the unsigned image starts with Secure Boot off (so it is a whole image)", READY in r and b"secure boot: on" not in r, r)

        def refused(name, what, efi):
            r = boot(name, tmp, ours, *stick(efi))
            check(what + " is refused", BOOTED not in r and any(x in r for x in REFUSED), r)
        refused("unsigned", "the image without a signature", unsigned)
        good = signed.read_bytes()
        for name in (b".text", b".linux", b".initrd", b".cmdline"):
            at, size = section(good, name)
            bad = bytearray(good)
            bad[at + size // 2] ^= 1
            (tmp / "bad.efi").write_bytes(bad)
            refused("changed " + name.decode()[1:], f"the signed image with one bit of {name.decode()} changed", tmp / "bad.efi")
        # the command line really is what decides: the same bytes with another one, unsigned
        run("sh", ROOT / "tools" / "make_secure_keys.sh", tmp / "thief")
        run("sbsign", "--key", tmp / "thief" / "db.key", "--cert", tmp / "thief" / "db.crt", "--output", tmp / "thief.efi", unsigned)
        refused("other key", "the image signed with someone else's key", tmp / "thief.efi")
        shim = next(iter(sorted(pathlib.Path("/usr/lib/shim").glob("shimx64*.signed*"))), None)
        if shim:
            refused("microsoft", "Ubuntu's boot loader, signed by Microsoft,", shim)
        else:
            print("note: no signed shim here, so Microsoft's signature was not tried")
        r = boot("outside command line", tmp, ours, "-kernel", signed, "-append", "init=/bin/sh aios.evil")
        check("a command line from outside changes nothing", b"aios.evil" not in r.split(b"command line:")[-1][:300] and READY in r, r)
    print(f"{len(failures)} findings")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
