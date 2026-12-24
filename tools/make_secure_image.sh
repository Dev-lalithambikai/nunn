#!/bin/sh
# tools/make_secure_image.sh - an AIOS image that UEFI Secure Boot checks from end to end
# with the owner's own key (decision 192; docs/secure-boot.md).
#
#   AIOS_KEYS=folder [AIOS_MODELS=models] sh tools/make_secure_image.sh [kernel] [out folder]
#
# AIOS_KEYS holds db.key and db.crt from tools/make_secure_keys.sh. Builds the AIOS image
# (tools/make_image.sh, from the pinned kernel), then one signed program, out/aios.efi: a
# unified kernel image, that is systemd's small boot loader (its EFI stub) with the kernel,
# the initramfs and the kernel's command line inside. The firmware checks one signature
# over all four before any of it runs; with Secure Boot on, the loader takes no other
# command line than its own. Then out/aios-secure.img, a disk image for a USB stick (GPT,
# one EFI system partition) with the program where every firmware looks for it and the
# public halves of the keys in /keys, for the firmware's own key menu.
# AIOS_PARTS=folder signs the image make_image.sh made there earlier, or on another machine.
# AIOS_TEST=1 boots into the self-test and powers off (CI does). x86-64 with UEFI only.
# Needs, besides what make_image.sh needs: ukify with systemd's EFI stub, sbsign and
# sbverify, mtools and sfdisk (apt install systemd-ukify systemd-boot-efi sbsigntool mtools fdisk).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${2:-$ROOT/aios/image/out/secure}
die() { echo "make_secure_image.sh: $*" >&2; exit 1; }
[ "$(uname -m)" = x86_64 ] || die "x86-64 only for now"
STUB=/usr/lib/systemd/boot/efi/linuxx64.efi.stub
[ -r "$STUB" ] || die "needs $STUB (apt install systemd-boot-efi)"
for t in ukify sbsign sbverify mformat mmd mcopy sfdisk; do
    command -v $t > /dev/null || die "needs $t (apt install systemd-ukify sbsigntool mtools fdisk)"
done
KEYS=${AIOS_KEYS:?the folder made by tools/make_secure_keys.sh}
KEYS=$(cd "$KEYS" && pwd)
case "$KEYS/" in "$ROOT"/*) die "the keys must not be inside the repository" ;; esac
[ -r "$KEYS/db.key" ] && [ -r "$KEYS/db.crt" ] || die "no db.key and db.crt in $KEYS (tools/make_secure_keys.sh makes them)"
if [ -n "${AIOS_PARTS:-}" ]; then
    mkdir -p "$OUT"
    cp "$AIOS_PARTS/vmlinuz" "$AIOS_PARTS/aios.cpio.gz" "$AIOS_PARTS/kernel.txt" "$OUT/"
else
    sh "$ROOT/tools/make_image.sh" "${1:-}" "$OUT"
fi
OUT=$(cd "$OUT" && pwd)
[ -s "$OUT/vmlinuz" ] || die "no kernel in $OUT"
# (the last console= is the one /init and the shell use, as in make_usb_image.sh)
# (libata.force=disable: the computer's own disks are left alone, decision 212)
CMDLINE="console=ttyS0,115200 console=tty0 quiet lockdown=integrity libata.force=disable"
[ "${AIOS_TEST:-0}" != 1 ] || CMDLINE="console=tty0 console=ttyS0,115200 quiet lockdown=integrity libata.force=disable aios.test panic=-1"
printf 'NAME=AIOS\nID=aios\nPRETTY_NAME=AIOS\nVERSION_ID=0.1\n' > "$OUT/os-release"
rm -f "$OUT/aios-unsigned.efi" "$OUT/aios.efi"
ukify build --stub="$STUB" --linux="$OUT/vmlinuz" --initrd="$OUT/aios.cpio.gz" --cmdline="$CMDLINE" \
    --os-release="@$OUT/os-release" --uname="$(cut -d' ' -f1 "$OUT/kernel.txt" | sed 's/^vmlinuz-//')" \
    --output="$OUT/aios-unsigned.efi"
sbsign --key "$KEYS/db.key" --cert "$KEYS/db.crt" --output "$OUT/aios.efi" "$OUT/aios-unsigned.efi"
sbverify --cert "$KEYS/db.crt" "$OUT/aios.efi" || die "the signed image does not verify"
# the disk image: 1 MiB, then an EFI system partition a little larger than what it holds
IMG="$OUT/aios-secure.img"
MIB=$(( $(stat -c %s "$OUT/aios.efi") / 1048576 + 48 ))
[ $MIB -ge 64 ] || MIB=64
rm -f "$IMG"
truncate -s "$((MIB + 2))M" "$IMG"
printf 'label: gpt\nstart=2048, size=%s, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name=AIOS\n' "$((MIB * 2048))" | sfdisk -q "$IMG"
# (FAT32 is told from FAT16 by having at least 65525 clusters, so small ones on a small disk)
CLUSTER=8
[ $MIB -ge 512 ] || CLUSTER=1
mformat -i "$IMG@@1M" -F -c $CLUSTER -T "$((MIB * 2048))" -h 255 -s 63 -H 2048 -v AIOS ::
mmd -i "$IMG@@1M" ::/EFI ::/EFI/BOOT ::/keys
mcopy -i "$IMG@@1M" "$OUT/aios.efi" ::/EFI/BOOT/BOOTX64.EFI
for k in PK KEK db; do
    for e in cer auth; do
        [ ! -r "$KEYS/$k.$e" ] || mcopy -i "$IMG@@1M" "$KEYS/$k.$e" ::/keys/
    done
done
sha256sum "$IMG" | sed "s|$OUT/||" > "$IMG.sha256"
echo "signed AIOS image: $IMG ($MIB MB; SHA-256 in aios-secure.img.sha256), signed program: $OUT/aios.efi"
