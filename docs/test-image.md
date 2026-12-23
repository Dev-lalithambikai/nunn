# The AIOS founder test image (USB stick, old 4 GB laptop)

This image starts AIOS on a 64-bit Intel or AMD laptop from a USB stick. It runs
entirely in the laptop's memory: it never mounts, reads or writes the laptop's own disk,
so Windows (or whatever is installed) is exactly as it was when you take the stick out.
It works with both kinds of start-up firmware: the older BIOS and the newer UEFI.

What it has: a text console, Nunn (`nunnc run`), the AIOS hardware planner, the AI
service with real local models (PrismML's Ternary Bonsai 2 2B, the founder's choice, and
SmolLM2-135M-Instruct, signed with the image's own key; the service checks the signature
and picks the largest model that fits the laptop's memory: Bonsai on a 4 GB laptop), the Data Gate and petals (each app in its own sandbox).
There is no Wi-Fi, no desktop and no installer yet.

Status (23 Dec 2026): GitHub builds the image and boots it automatically (workflow
`native`, job `usb-image`) as a USB stick in an emulated 4 GB laptop, once with a BIOS and
once with UEFI; use an image only from a run where that job is green. It is green: in the
emulated laptop the service chooses Bonsai and answers "The capital of France is Paris."
both ways. No real laptop has tried it yet: you will be the first. On the CI's machine
Bonsai wrote about 1.5 tokens (pieces of words) a second before 23 Dec; Nunn's ternary products have since
become about 2.5 times faster, so expect a few tokens a second on an old laptop (please
report what you see).

## 1. Get the image

1. On GitHub, open the repository Dev-lalithambikai/nunn, then **Actions**, the workflow
   **native**, and the newest run on `main` with a green tick on the job **usb-image**.
2. At the bottom of the run's page, under **Artifacts**, download **aios-usb-image**
   (about 1.5 GB) and unzip it. You get `aios-usb.img` and `aios-usb.img.sha256`.
3. Check the download is whole: the number in `aios-usb.img.sha256` must match
   - Windows (PowerShell): `Get-FileHash aios-usb.img -Algorithm SHA256`
   - Linux: `sha256sum aios-usb.img`

You can also build it yourself on Ubuntu: install `busybox-static grub-pc-bin
grub-efi-amd64-bin grub-common xorriso mtools`, put model folders in `models/`, and run
`AIOS_MODELS=models sh tools/make_usb_image.sh` (the image is in `aios/image/usb/`).

## 2. Make the USB stick

Use a stick of 4 GB or more. **Everything on the stick is erased.**

### On Windows

1. Download **Rufus** (rufus.ie) and start it.
2. **Device**: choose the USB stick. Check the name and size twice: the wrong choice
   erases another disk.
3. **Boot selection**: SELECT, then `aios-usb.img`.
4. Press **START**. If Rufus asks how to write the image, choose **Write in DD Image
   mode** (not ISO mode). Wait until it says READY.

(balenaEtcher works too: Flash from file, Select target, Flash.)

### On Linux

1. Plug in the stick and find its name: `lsblk -o NAME,SIZE,MODEL,TRAN` (the one with
   TRAN `usb` and the right size, for example `sdb`). Do not use a partition (`sdb1`).
2. Write it (replace `sdX`; this erases that disk):

       sudo dd if=aios-usb.img of=/dev/sdX bs=4M status=progress conv=fsync
       sync

## 3. Start the laptop from the stick

1. Switch the laptop off, plug in the stick, switch it on and press the boot-menu key
   at once, several times: usually **F12** (Dell, Lenovo, Acer, Toshiba), **F9** (HP),
   **Esc** (ASUS, some HP), **F11** (MSI) or **F10**.
2. Choose the USB stick. If it is listed twice, "UEFI: ..." starts it in UEFI mode, the
   other in BIOS mode: please try both, one after the other, and tell us which worked.
3. If the laptop refuses to start it in UEFI mode ("Secure Boot violation" or it just
   returns to the menu): open the firmware settings (usually **F2** or **Del** at start),
   turn **Secure Boot** off, save, and try again. (The test image's boot loader is not
   signed by Microsoft; you can turn Secure Boot back on afterwards.
   An image your own key signs: [secure-boot.md](secure-boot.md).)
4. A menu appears for 5 seconds. The first entry starts AIOS. If the screen stays black
   after a while, restart and choose the second entry, **safe graphics**.

## 4. What you should see

After 10 to 60 seconds (longer from a slow stick):

    === AIOS: booted (Linux ... on x86_64, N cores) ===
    === Hardware ===   (the planner's view of the laptop)
    ...
    answer 1: At 100 degrees Celsius ...   (the tiny built-in model)
    chose Ternary-Bonsai-2-2B (0.6 GB) for 2.4 GB of memory (balanced mode)
    signatures checked: the model is signed by a trusted key
    model answer: The capital of France is Paris.
    petal answer: ...
    petal guards: seccomp 2        (the petal's seccomp filter is on; decision 140)
    === AIOS: ready ===

Loading the real model can take a minute or two on an old laptop. Then a prompt `/ #`
waits for you.

## 5. Things to try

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

While `aios-tune` runs, `free -m` in a second console (Alt+F2, if there is one) shows the
memory it takes. Please report both times, and whether either stopped with a message.
    poweroff -f                     switch off; then take the stick out

Writing your own Nunn program: `vi /tmp/mine.nn` (i to type, Esc then :wq to save), then
`nunnc run /tmp/mine.nn`. Everything you write is lost at power-off (it is all in memory).

## 6. Reporting what happened

Please write down, or photograph the screen:

1. The laptop's make and model, its memory (4 GB), and whether it was BIOS or UEFI mode.
2. How far it got: the boot menu? text scrolling? `AIOS: ready`? the prompt?
3. If something went wrong: the last lines on the screen (a phone photo is perfect), and,
   if you reach the prompt, the output of

       cat /run/aios/ai.log
       dmesg | tail -n 40
       free -m

4. How long the model took to answer `aios-ask 'What is the capital of France?'`.
5. If you tried the training lines in section 5: the seconds each printed at the end, and
   what `free -m` showed while `aios-tune` ran.

Send it as a new issue on GitHub (Issues, New issue) with the photos attached, or in
whatever way is easiest for you; the next session will pick it up.

## Known limits of this test image

- The models are inside the image and so live in memory: about 1.3 GB of the 4 GB is
  taken by them before the AI service starts. A later image will read them from the
  stick instead.
- No Wi-Fi, sound or desktop; the keyboard layout is US.
- Nothing is saved: every start is fresh.
