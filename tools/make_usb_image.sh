#!/bin/sh
# tools/make_usb_image.sh - the founder's test image: AIOS on a USB stick for a 64-bit
# x86 computer, starting with BIOS or UEFI, Secure Boot on or off (it never touches the
# computer's own disk). docs/test-image.md says how to write it to a stick.
#
#   AIOS_MODELS=models sh tools/make_usb_image.sh [kernel] [out folder]
#
# Builds the AIOS image (tools/make_image.sh), then a disk image, out/aios-usb.img, with
# one FAT32 partition (decision 211) that holds:
#   EFI/BOOT      for 64-bit UEFI: Ubuntu's own signed loaders (shim, signed by Microsoft,
#                 and GRUB, signed by Canonical like the kernel), so that a laptop with
#                 Secure Boot on starts it with no setting changed; for the few computers
#                 with 32-bit UEFI and a 64-bit processor, systemd's small loader (not
#                 signed), which reads loader/: Ubuntu's 32-bit GRUB 2.12 is reported not to
#                 start a 64-bit kernel (Launchpad bug 2043941)
#   boot          the kernel, the initramfs and GRUB's menu; for a BIOS, GRUB lies before
#                 the partition, as grub-install would put it
#   models        the models, signed with the image's own key, which /init mounts read-only
# GRUB looks only at the disk it started from: nothing here searches other disks. The
# partition's number (a FAT32 volume number, from the initramfs's SHA-256) is on the
# kernel's command line, and /init mounts only a USB disk that has it.
# Needs, besides what make_image.sh needs: GRUB's PC modules, the signed loaders, mtools
# and sfdisk (Ubuntu: grub-pc-bin grub-common grub-efi-amd64-signed shim-signed mtools
# fdisk; systemd-boot-efi for 32-bit UEFI, left out if it is not there).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
KERNEL=${1:-}          # empty: the pinned kernel (tools/get_kernel.sh)
OUT=${2:-$ROOT/aios/image/usb}
die() { echo "make_usb_image.sh: $*" >&2; exit 1; }
for tool in grub-mkimage mformat mcopy mmd sfdisk; do
    command -v $tool > /dev/null || die "needs $tool (apt install grub-pc-bin grub-common grub-efi-amd64-signed shim-signed mtools fdisk)"
done
SHIM=/usr/lib/shim/shimx64.efi.signed
[ -e "$SHIM" ] || SHIM=$SHIM.latest
GRUB=/usr/lib/grub/x86_64-efi-signed/gcdx64.efi.signed
for f in "$SHIM" "$GRUB" /usr/lib/grub/i386-pc/boot.img; do
    [ -r "$f" ] || die "needs $f (apt install grub-pc-bin grub-efi-amd64-signed shim-signed)"
done
AIOS_MODELS_ON=stick sh "$ROOT/tools/make_image.sh" "$KERNEL" "$OUT"
OUT=$(cd "$OUT" && pwd)
[ -s "$OUT/vmlinuz" ] || die "no kernel in $OUT"
STICK=$OUT/stick
ID=$(sha256sum < "$OUT/aios.cpio.gz" | cut -c1-8)
echo "$ID" > "$OUT/stick-id.txt"
rm -rf "$STICK/EFI" "$STICK/boot" "$STICK/loader"
mkdir -p "$STICK/EFI/BOOT" "$STICK/boot/grub"
cp "$OUT/vmlinuz" "$OUT/aios.cpio.gz" "$STICK/boot/"
cp -L "$SHIM" "$STICK/EFI/BOOT/BOOTX64.EFI"
cp "$GRUB" "$STICK/EFI/BOOT/grubx64.efi"
# (libata.force=disable: the kernel has a few drivers for old disks built in, and gives up
# each disk they find before reading it; the drivers for newer ones are not in the image)
COMMON="aios.stick=$ID libata.force=disable"
# GRUB can hand the models to the kernel itself, as files of the initramfs
COPIED=""
if [ -d "$STICK/models" ]; then
    COPIED=$(cd "$STICK" && find models -type f | sort | sed 's|.*| newc:usr/share/aios/&:/&|' | tr -d '\n')
fi
cat > "$STICK/boot/grub/grub.cfg" <<EOF
set timeout=5
set default=0
# nobody may edit a line or open GRUB's prompt: a changed command line would go round the
# lock screen. No user has a password; --unrestricted lets anyone start the four lines
set superusers=""
export superusers
if [ "\$grub_platform" = pc ]; then
    set gfxpayload=text
    if cpuid -l; then
        set long=yes
    else
        echo "AIOS cannot run on this computer: its processor is a 32-bit one."
        echo "AIOS needs a 64-bit Intel or AMD processor (most made since 2006)."
        echo "Nothing on this computer was changed. Switch it off and take the stick out."
        while true; do sleep 60; done
    fi
else
    insmod all_video
    set gfxpayload=keep
fi
# a read that fails must not start the kernel without the rest (GRUB alone would, and the
# kernel then stops with "Unable to mount root fs"). Only a new start helps: a BIOS that
# lost the stick does not find it again, and a second "linux" here started a kernel without
# its command line, which looked at the computer's own disk (decision 216)
function start_aios {
    if linux /boot/vmlinuz console=tty0 \$words $COMMON; then
        if initrd /boot/aios.cpio.gz \$files; then
            boot
        fi
    fi
    echo "AIOS could not be read from the stick. Nothing on this computer was changed."
    echo "Leave the stick in and press Esc: the computer starts again, with the menu."
    echo "If this comes back, switch off and put the stick in another USB port."
    sleep --interruptible 86400
    reboot
}
menuentry "AIOS (the computer's own disk is not touched)" --unrestricted {
    echo "Starting AIOS..."
    set words=quiet
    start_aios
}
menuentry "AIOS, showing every message (if it stops or the screen stays black)" --unrestricted {
    echo "Starting AIOS..."
    set words="ignore_loglevel nomodeset"
    start_aios
}
menuentry "AIOS, models copied into memory first (if it does not find its stick)" --unrestricted {
    echo "Copying the models into memory: 5 to 15 minutes on an old computer. Please wait..."
    set files="$COPIED"
    start_aios
}
menuentry "AIOS with the small AI model (quicker, less clever: for a slow computer)" --unrestricted {
    echo "Starting AIOS..."
    set words="quiet aios.small"
    start_aios
}
EOF
IA32=/usr/lib/systemd/boot/efi/systemd-bootia32.efi
if [ -r "$IA32" ]; then
    cp "$IA32" "$STICK/EFI/BOOT/BOOTIA32.EFI"
    mkdir -p "$STICK/loader/entries"
    printf 'timeout 5\neditor no\n' > "$STICK/loader/loader.conf"
    printf 'title AIOS\nlinux /boot/vmlinuz\ninitrd /boot/aios.cpio.gz\noptions console=tty0 quiet %s\n' "$COMMON" > "$STICK/loader/entries/aios.conf"
else
    echo "make_usb_image.sh: no $IA32 here: the stick will not start on 32-bit UEFI"
fi
# the disk: GRUB for a BIOS in front, 1 MiB, then the partition, a little larger than its files
IMG="$OUT/aios-usb.img"
MIB=$(( $(du -sm --apparent-size "$STICK" | cut -f1) + 64 ))
rm -f "$IMG"
truncate -s "$((MIB + 2))M" "$IMG"
printf 'label: dos\nstart=2048, size=%s, type=c, bootable\n' "$((MIB * 2048))" | sfdisk -q "$IMG"
grub-mkimage -O i386-pc -p '(,msdos1)/boot/grub' -o "$OUT/core.img" \
    biosdisk part_msdos fat normal linux echo test true cpuid sleep reboot
[ "$(stat -c %s "$OUT/core.img")" -le $((2047 * 512)) ] || die "GRUB does not fit before the partition"
dd if=/usr/lib/grub/i386-pc/boot.img of="$IMG" bs=440 count=1 conv=notrunc status=none
dd if="$OUT/core.img" of="$IMG" bs=512 seek=1 conv=notrunc status=none
# (FAT32 is told from FAT16 by having at least 65525 clusters, so small ones on a small disk)
CLUSTER=8
[ $MIB -ge 512 ] || CLUSTER=1
mformat -i "$IMG@@1M" -F -c $CLUSTER -T "$((MIB * 2048))" -h 255 -s 63 -H 2048 -N "$ID" -v AIOS ::
for f in "$STICK"/*; do mcopy -s -i "$IMG@@1M" "$f" ::/; done
sha256sum "$IMG" | sed "s|$OUT/||" > "$OUT/aios-usb.img.sha256"
echo "AIOS USB image: $IMG ($(du -m "$IMG" | cut -f1) MB; SHA-256 in aios-usb.img.sha256)"
