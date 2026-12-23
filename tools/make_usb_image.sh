#!/bin/sh
# tools/make_usb_image.sh - the founder's test image: AIOS on a USB stick for a 64-bit
# x86 laptop, booting with BIOS or UEFI, running entirely from memory (it never mounts or
# writes the laptop's own disk). docs/test-image.md says how to write it to a stick.
#
#   AIOS_MODELS=models sh tools/make_usb_image.sh [kernel] [out folder]
#
# Builds the AIOS image (tools/make_image.sh: the kernel, and an initramfs with busybox,
# the planner, the AI service, nunnc, aios-petal and, from AIOS_MODELS, real models signed
# with the image's own key), then a hybrid disk image, out/aios-usb.img, with GRUB for
# both kinds of firmware (grub-mkrescue: an El Torito image that is also a disk with an
# MBR and an EFI system partition, so it can be copied to a USB stick byte for byte).
# This image is not signed: for Secure Boot see tools/make_secure_image.sh.
# AIOS_TEST=1 boots straight into the self-test and powers off (CI does).
# Needs, besides what make_image.sh needs: grub-mkrescue with the PC and EFI modules,
# xorriso and mtools (Ubuntu: grub-pc-bin grub-efi-amd64-bin grub-common xorriso mtools).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
KERNEL=${1:-}          # empty: the pinned kernel (tools/get_kernel.sh)
OUT=${2:-$ROOT/aios/image/usb}
for tool in grub-mkrescue xorriso mformat; do
    command -v $tool > /dev/null || { echo "make_usb_image.sh: needs $tool (apt install grub-pc-bin grub-efi-amd64-bin grub-common xorriso mtools)"; exit 1; }
done
[ -d /usr/lib/grub/i386-pc ] || { echo "make_usb_image.sh: needs GRUB's PC modules (apt install grub-pc-bin)"; exit 1; }
[ -d /usr/lib/grub/x86_64-efi ] || { echo "make_usb_image.sh: needs GRUB's EFI modules (apt install grub-efi-amd64-bin)"; exit 1; }
sh "$ROOT/tools/make_image.sh" "$KERNEL" "$OUT"
OUT=$(cd "$OUT" && pwd)
[ -s "$OUT/vmlinuz" ] || { echo "make_usb_image.sh: no kernel in $OUT"; exit 1; }
ISO="$OUT/iso"
rm -rf "$ISO"
mkdir -p "$ISO/boot/grub"
cp "$OUT/vmlinuz" "$OUT/aios.cpio.gz" "$ISO/boot/"
# Kernel messages go to the serial port (emulators, CI) and the screen; the last console=
# is the one /init and the shell use: the screen, or the serial port for the self-test
CONSOLE="console=ttyS0,115200 console=tty0"
TEST=""
if [ "${AIOS_TEST:-0}" = 1 ]; then
    CONSOLE="console=tty0 console=ttyS0,115200"
    TEST=" aios.test panic=-1"
fi
cat > "$ISO/boot/grub/grub.cfg" <<EOF
serial --unit=0 --speed=115200
terminal_input console serial
terminal_output console serial
set timeout=5
set default=0
menuentry "AIOS founder test (runs from memory; the disk is not touched)" {
    linux /boot/vmlinuz $CONSOLE quiet$TEST
    initrd /boot/aios.cpio.gz
}
menuentry "AIOS founder test, safe graphics (if the screen stays black)" {
    linux /boot/vmlinuz $CONSOLE nomodeset quiet$TEST
    initrd /boot/aios.cpio.gz
}
EOF
grub-mkrescue -o "$OUT/aios-usb.img" "$ISO" -- -volid AIOS
sha256sum "$OUT/aios-usb.img" | sed "s|$OUT/||" > "$OUT/aios-usb.img.sha256"
echo "AIOS USB image: $OUT/aios-usb.img ($(du -m "$OUT/aios-usb.img" | cut -f1) MB; SHA-256 in aios-usb.img.sha256)"
