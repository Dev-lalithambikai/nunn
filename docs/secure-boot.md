# Secure Boot with your own keys

With UEFI **Secure Boot** a computer starts only programs signed by someone it trusts.
AIOS can be built as **one signed program**: the boot loader, the kernel, AIOS itself (the
initramfs) and the kernel's command line, under a single signature by **your** key. Change
one bit of any of them, and the computer refuses to start it.

Status (24 Dec 2026): works and is tested in the **emulator** only (the workflow
`secure-boot`: the signed image starts; without a signature, with one bit changed in the
loader, kernel, initramfs or command line, or signed by another key, it is refused).
**No real laptop has tried it.** Section 3 is for the founder, at the laptop.

What it does not do: it does not encrypt anything, does not stop someone who can enter the
firmware's settings from turning Secure Boot off (set a firmware password), does not stop
an old AIOS image you once signed from starting, and does not repair holes in the
firmware itself.

## 1. Make your keys (once, on your own Linux machine)

    sudo apt install openssl efitools
    sh tools/make_secure_keys.sh /media/you/KEYS/aios-secure-boot

Use a folder on an **encrypted USB stick**, not in this repository (the tool refuses that)
and not on the laptop the keys will protect. It makes three pairs: `PK` (who owns the
machine's boot settings), `KEK` (who may change the list of trusted signers) and `db` (who
signs AIOS). The `.key` files are secret: whoever has `db.key` can make an image your
laptop will start. Keep a second copy in another place. `.cer` and `.auth` files are
public.

## 2. Build and test the signed image

    sudo apt install busybox-static systemd-ukify systemd-boot-efi sbsigntool mtools fdisk \
        qemu-system-x86 ovmf python3-virt-firmware
    AIOS_KEYS=/media/you/KEYS/aios-secure-boot sh tools/make_secure_image.sh

This gives `aios/image/out/secure/aios-secure.img` for a USB stick (written as in
[test-image.md](test-image.md), section 2). It is built from the kernel named in
`aios/image/kernel.pin`, by version and SHA-256, and from no other.

To try it in the emulator first, build with `AIOS_TEST=1` in front and run:

    python3 tests/attack/secure_boot.py aios/image/out/secure /media/you/KEYS/aios-secure-boot

It must end with `0 findings`.

## 3. On a real laptop: read this before touching anything

> **WARNING: the wrong step here can leave a laptop that does not start any more.**
>
> - **Do not delete or replace the keys that are in the firmware** (do not choose "Clear
>   Secure Boot keys", "Delete all keys", "Reset to Setup Mode", and do not install your
>   own `PK` or `KEK`). Many laptops have parts, such as a graphics chip, whose own start-up
>   program ("Option ROM") is signed by Microsoft or the maker. Without those keys the
>   firmware may refuse them: a black screen, no way into the settings, and on some
>   machines **only a repair of the board helps**. **Only ADD your `db` certificate.**
> - **If the laptop has Windows with BitLocker or "device encryption"**, changing Secure
>   Boot settings makes Windows ask for the **recovery key** at the next start. Write that
>   key down first (account.microsoft.com/devices/recoverykey). Without it, the files on
>   the laptop are lost.
> - Do not do this first on your only computer, or on one that is not yours.
> - Do not update the firmware in the same sitting, and keep the charger plugged in.

Steps, for a laptop you can afford to lose for a while:

1. Start the ordinary test image with Secure Boot off once ([test-image.md](test-image.md)),
   so you know AIOS runs on this laptop at all.
2. Save the BitLocker recovery key, if there is Windows. Photograph every page of the
   firmware's Secure Boot settings as they are now.
3. Write `aios-secure.img` to a stick. Your public certificates are on it in `keys/`.
4. Enter the firmware settings (usually **F2** or **Del** at start) and find the Secure
   Boot key pages (often "Custom", "Expert" or "Key Management"). Look for **Append**,
   **Add** or **Enroll** under **Authorized Signatures (db)** and choose `keys/db.cer` (or
   `db.auth`, if it takes only that) from the stick.
   **If the menu offers only "Replace", "Set New" or "Delete", or you are not sure: stop,
   leave without saving, and send us the photographs.** Many cheap laptops have no way to
   add a key, and then this cannot be done safely on them.
5. Leave Secure Boot **on**, save, and start from the stick. AIOS says near the top:
   `secure boot: on (the firmware checked this image's signature)`.
6. Then try the ordinary, unsigned `aios-usb.img`: it must be **refused** ("Secure Boot
   violation" or the like). If it starts, Secure Boot is not protecting you; tell us.
7. Set a firmware (administrator) password and write it down: without it on a laptop of
   some makes nobody can change the settings again, you included.

To undo it: in the same menu delete only your own entry ("AIOS owner db"), or choose
**Restore factory keys** (that puts the maker's keys back; it is not the same as "clear").

Because Microsoft's keys stay, the laptop will also start other systems that Microsoft
signed. AIOS itself still cannot be changed unnoticed, but someone with the laptop in hand
could start another system. A machine that trusts your key alone needs hardware known to
start without Microsoft's keys; the emulator is set up that way. Choose such a machine
with us before trying.

## 4. A newer kernel or a lost key

- **Newer kernel** (for security fixes, about once a month): change the line in
  `aios/image/kernel.pin`; the job `kernel-facts` of the workflow `secure-boot` prints the
  new line. Build and sign again.
- **Lost or stolen `db.key`**: delete your entry in the firmware at once, make new keys
  into a new folder, add the new `db.cer`, build and sign again.
