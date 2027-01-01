# The AIOS founder test image (USB stick, old 4 GB laptop)

This image starts AIOS on a 64-bit Intel or AMD computer from a USB stick. It never mounts,
reads or writes the computer's own disk: the image has no drivers for today's disks, tells
the kernel to give up the older kind before reading them, and mounts only its own stick,
read-only. Windows (or whatever is installed) is exactly as it was when you take the stick
out. It works with the older BIOS and the newer UEFI, with Secure Boot on or off.

What it has: a text console, Nunn (`nunnc run`), the AIOS hardware planner, the AI
service with real local models (PrismML's Ternary Bonsai 2 2B, the founder's choice, and
SmolLM2-135M-Instruct, signed with the image's own key; the service checks the signature
and picks the largest model that fits the memory: Bonsai with 2 GB or more), the Data Gate and petals (each app in its own sandbox).
It starts behind a lock screen with a PIN you choose (section 4).
There is no Wi-Fi, no desktop and no installer yet.

**Which computers.** Any with a 64-bit Intel or AMD processor (most since 2006) and 2 GB of
memory or more. The oldest processors tried, in the emulator, are Intel's Core 2 Duo (2006)
and AMD's Phenom (2007). A 32-bit processor gets a message that says so. Not tried: Macs.

Status (25 Dec 2026): GitHub builds the image and starts it on emulated computers (workflow
`laptop`): six older processors and a plain 64-bit one; 4, 3 and 2 GB; BIOS and UEFI, used
through the screen and a built-in or USB keyboard; Secure Boot; a stick that cannot
be read at first, or at all; and beside four kinds of disk, none of which AIOS read once or
changed. **No real laptop has tried it yet: you will be the first.**

## 1. Get the image

Do this on any computer with internet; it need not be the old laptop.

1. Sign in to GitHub in a browser (without signing in there is no download). Open the
   repository Dev-lalithambikai/nunn, then **Actions**, then **laptop** in the list on the
   left. In the list of runs, take the newest one that says `main` and has a **green tick**
   (a red cross or a yellow dot: take an older one).
2. At the bottom of the run's page, under **Artifacts**, click **aios-usb-image** (about
   0.8 GB). GitHub deletes it 30 days after the run. (No **aios-usb-image**
   there? Go back and take the next older green run.) Unzip it (Windows: right-click the
   file, **Extract All**). You get `aios-usb.img` and `aios-usb.img.sha256`.
3. Check the download is whole. Open `aios-usb.img.sha256` with Notepad: the long number in
   it must be the same as the one you get here (capital or small letters do not matter)
   - Windows: in the folder with `aios-usb.img`, hold Shift, right-click an empty place,
     choose **Open PowerShell window here** (or **Open in Terminal**), and type
     `Get-FileHash aios-usb.img -Algorithm SHA256`
   - Linux: `sha256sum aios-usb.img`

You can also build it yourself on **Ubuntu 24.04** (newer Ubuntus may have packages that old
processors cannot run; the tool refuses those): install `busybox-static grub-pc-bin
grub-common grub-efi-amd64-signed shim-signed systemd-boot-efi mtools fdisk kmod zstd`, put
model folders in `models/`, and run `AIOS_MODELS=models sh tools/make_usb_image.sh` (the
image is in `aios/image/usb/`).

## 2. Make the USB stick

Use a stick of 2 GB or more, USB 3 if you have one. **Everything on the stick is erased.**

### On Windows

1. Download **Rufus** (rufus.ie) and start it.
2. **Device**: choose the USB stick. Check the name and size twice: the wrong choice
   erases another disk.
3. **Boot selection**: SELECT, then `aios-usb.img`.
4. Press **START**. If Rufus asks how to write the image, choose **Write in DD Image
   mode** (not ISO mode). Wait until it says READY, then remove the stick with Windows'
   **Eject**.

(balenaEtcher works too: Flash from file, Select target, Flash.)

Windows then shows the stick as a drive called AIOS. Do not change or add files on it, and
if Windows offers to format or repair it, say no. (To use the stick for other things again
one day, format it with Rufus: Boot selection **Non bootable**.)

### On Linux

1. Plug in the stick and find its name: `lsblk -o NAME,SIZE,MODEL,TRAN` (the one with
   TRAN `usb` and the right size, for example `sdb`). Do not use a partition (`sdb1`).
2. Write it (replace `sdX`; this erases that disk):

       sudo dd if=aios-usb.img of=/dev/sdX bs=4M status=progress conv=fsync
       sync

## 3. Start the laptop from the stick

**First, in Windows:** if the laptop uses BitLocker or "device encryption", write down the
recovery key before anything else (account.microsoft.com/devices/recoverykey). Nothing here
changes Windows, but changing firmware settings can make it ask for that key.

1. Plug in the stick and the charger. In Windows hold **Shift** while you click **Restart**,
   then choose **Use a device** and the USB stick. (A plain "Shut down" in Windows 8 and
   later is only half a shutdown, and many laptops then skip the boot menu.)
   If there is no "Use a device": switch off with Shift held down, switch on, and press the
   boot-menu key at once, several times: usually **F12** (Dell, Lenovo, Acer, Toshiba),
   **F9** (HP), **Esc** (ASUS, some HP), **F11** (MSI) or **F10**.
2. If the stick is listed twice, "UEFI: ..." starts it in UEFI mode, the other in BIOS mode:
   please try both, one after the other, and tell us which worked.
3. Secure Boot can stay on: the first loaders are Ubuntu's, signed by Microsoft. If the
   laptop still refuses ("Secure Boot violation"), take a photo. Then you may turn **Secure
   Boot** off in the firmware settings (usually **F2** or **Del** at start), with the
   recovery key above at hand, and on again afterwards. If the stick is not listed at all,
   try another USB port (a USB 2 one, black inside, if there is one).
   (An image that your own key signs from end to end: [secure-boot.md](secure-boot.md).)
4. A menu appears for 5 seconds. Do nothing: the first line starts AIOS by itself. The other
   lines are for trouble. Within the 5 seconds press the **down arrow** (once for the second
   line, twice for the third, three times for the fourth), then **Enter**:
   - the screen stays black, or it stops: the second line, **showing every message**
   - "THE AIOS STICK WAS NOT FOUND": the third line, **models copied into memory first**
     (it can take 5 to 15 minutes on an old computer, and needs 3 GB of memory or more)
   - every answer takes minutes: the fourth line, **the small AI model** (SmolLM2 instead of
     Bonsai: much quicker, but it is wrong more often)

   If the screen says **AIOS could not be read from the stick**: leave the stick in and press
   **Esc**. The computer starts again and shows the menu (choose the same line again). If the
   message comes back, switch off and use another USB port; if that does not help, write the
   stick again (section 2) or use another stick.

**Leave the stick in** while AIOS runs: it reads the models from it.

## 4. What you should see

After 10 to 60 seconds (longer from a slow stick or on an old BIOS):

    === AIOS: booted (Linux ... on x86_64, N cores) ===
    the models are read from the stick (/dev/sda1, read-only): please leave it in

    === AIOS: lock screen ===
    First start: choose a PIN of at least 4 characters ...
    New PIN:

**The PIN.** Nothing goes on until you have typed it. At the stick's first start you choose
it and type it twice; there is no PIN before that, and no built-in one. Nothing shows while
you type. Digits are safest: the keyboard layout is US, and the keys of a number pad depend
on Num Lock. Every later start asks for it (`Forgot the PIN? ...`, then `PIN:`). Five wrong
PINs in a row make every try wait 30 s, doubling to an hour, also after a restart.
Checking a PIN takes some seconds on an old computer.

**If you forget the PIN, or the screen says `locked: ...`**: write the stick again
(section 2). That erases the PIN **and everything `aios-keep` kept on the stick**. There is
no other way back, and nobody can read the PIN from the stick. A new stick has no PIN, so
you cannot be locked out for good.

**What the lock does not do.** It keeps someone at the keyboard out of AIOS as started from
your stick. It does **not** encrypt: whoever takes the stick can read the kept files on
another computer, or delete `lock/pins` there and choose a new PIN. The same holds for someone who
pulls the stick out while AIOS starts and plugs it in again afterwards. Once unlocked, AIOS does
not lock again until it is switched off. There is no duress PIN in this image.

After the PIN (at the first start, once you have typed it twice) it goes on:

    === Hardware ===   (the planner's view of the laptop)
    ...
    answer 1: At 100 degrees Celsius ...   (the tiny built-in model)
    chose Ternary-Bonsai-2-2B (0.6 GB) for 2.4 GB of memory (balanced mode)
    signatures checked: the model is signed by a trusted key
    asking it: What is the capital of France?
    model answer: The capital of France is Paris.
    petal guards: seccomp 2        (the petal's seccomp filter is on; decision 140)
    === AIOS: ready ===

**The first answer takes the longest: one to two minutes on GitHub's fast machines, so expect
several minutes on an old laptop.** It has not stopped: a dot appears every ten seconds.
Meanwhile (after the PIN) **Alt+F2** opens a second screen with a prompt, and **Alt+F1** goes back (on some
laptops hold **Fn** as well). Afterwards a prompt `aios:/#` waits for you.

**Then type `aios-report`, press Enter, and photograph the whole screen.** It shows the
laptop's model, processor and its speed now, memory, BIOS or UEFI, Secure Boot, screen, keyboard, which disks
AIOS sees (only the stick), how long starting took, the model, its first answer and how long
that took, and the last errors. It leaves out serial numbers and network addresses.

## 5. Things to try

    aios-report                     all about this start on one screen, to photograph
    aios-ask 'Explain photosynthesis in one sentence'
    aios-ask 'What is 17 times 23?'
    cat /run/aios/plan.txt          the planner's view and choice
    cat /run/aios/ai.log            which model the service chose, and why
    nunnc run /usr/share/aios/examples/hello.nn
    nunnc run /usr/share/aios/examples/physics.nn
    mkdir /tmp/me; chown 2000 /tmp/me; aios-petal me 2000 /tmp/me -- /bin/sh
                                    a shell inside a sandbox (a petal): try  ls /etc  or  ls /proc,
                                    echo x > /proc/self/comm (Landlock refuses it) or
                                    grep Seccomp /proc/self/status (2: the filter is on)
    aios-record a.wav 5             record the microphone for 5 seconds (docs/sound.md) ...
    aios-play a.wav                 ... and hear it
    free -m                         memory used and free

Teaching a model something on the laptop itself (nothing leaves it; it is all lost at
power-off). The tiny built-in model, then the real model with LoRA adapters on its 8-bit
weights; each prints its loss as it goes and the seconds it took at the end:

    echo "My cat is called Tilu.|What is my cat called?|It is called Tilu." > /tmp/me.txt
    cat /usr/share/aios/ai/notes.txt >> /tmp/me.txt
    aios-train /tmp/me.txt /tmp/tiny2.safetensors --from /usr/share/aios/ai/tiny.safetensors --answers --lora 4 --steps 100 --batch 8 --rate 0.01
    aios-tune /usr/share/aios/models/SmolLM2-135M-Instruct /tmp/me.txt /tmp/tuned --answers --steps 10 --batch 1 --bits 8 --adapter-only
                                    (LoRA works with the Llama-family models such as SmolLM2;
                                    Bonsai's Qwen3.5 layers are not tuned yet)

While `aios-tune` runs, `free -m` on the second screen (Alt+F2) shows the
memory it takes. Please report both times, and whether either stopped with a message.

When you have finished, switch off, and then take the stick out. The laptop starts its own
system again the next time:

    poweroff

Writing your own Nunn program: `vi /tmp/mine.nn` (i to type, Esc then :wq to save), then
`nunnc run /tmp/mine.nn`. Everything you write is lost at power-off (it is all in memory), except what
`aios-keep` keeps (see the end of this page).

## 6. Reporting what happened

Please send:

1. A photograph of `aios-report` (section 4), and of anything that looks wrong.
2. Which way of starting you chose (BIOS or UEFI), and whether the other works too.
3. If you never reached a prompt: how far it got (the boot menu? "Starting AIOS..."? text?)
   and a photo of the last lines after starting with the menu's second line.
4. If the AI did not answer: `cat /run/aios/ai.log` and `dmesg | tail -n 20`.
5. If you tried the training lines in section 5: the seconds each printed at the end, and
   what `free -m` showed while `aios-tune` ran.

Send it as a new issue on GitHub (Issues, New issue) with the photos attached, or in
whatever way is easiest for you; the next session will pick it up.

## Known limits of this test image

- The lock screen (section 4) was tried only on emulated computers. If the stick cannot be
  written (a write lock, or it was not found), the screen says so and the PIN holds only
  until the computer is switched off.
- It needs the stick while it runs. A model that is loaded stays in memory (Bonsai about 0.6 GB).
- No Wi-Fi or desktop; the keyboard layout is US. Sound: which laptops, in [sound.md](sound.md).
- Nothing is saved, unless you ask: put files in `/root/files` and run `aios-keep`, and the
  next start from this stick finds them there. Run it again after each change; `aios-keep
  off` deletes them. They are **not encrypted**: whoever has the stick can read them (the PIN of section 4 does
  not change that). There
  is room for about 60 MB.
- In UEFI mode Ubuntu's loader (shim) may store one setting in the computer's firmware, not
  on its disk: the oldest loaders it still accepts. Windows is not affected; an old Linux on
  the same computer may need an update before it starts with Secure Boot on.
- The firmware checks the loader and the kernel under Secure Boot, but not AIOS itself (that
  needs your own key, [secure-boot.md](secure-boot.md)); the models are checked by AIOS.
- Keyboards other than PS/2 and USB ones (a few tablets and thin laptops from 2015 on have
  one on I2C or SPI) do not work: use a USB keyboard.
- Computers with 32-bit UEFI and a 64-bit processor (some cheap ones from 2013 to 2015) must
  turn Secure Boot off, and starting on them is **untested**: the emulator's own 32-bit
  firmware crashed before it read the stick.
