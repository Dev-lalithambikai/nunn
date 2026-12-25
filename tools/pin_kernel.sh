#!/bin/sh
# tools/pin_kernel.sh - move the pins of the x86-64 kernel and its drivers
# (aios/image/kernel.pin and modules.pin; decisions 191, 211) to an Ubuntu kernel:
#
#   sh tools/pin_kernel.sh 7.0.0-42-generic 7.0.0-42.42
#
# Fetches both packages from Launchpad, which keeps every version, works out the SHA-256s
# and, where apt knows the same packages, compares them with apt's signed index. Rewrites
# the two x86_64 lines: review and commit them, and let CI start the images.
set -eu
[ $# = 2 ] || { echo "usage: sh tools/pin_kernel.sh RELEASE VERSION   (e.g. 7.0.0-42-generic 7.0.0-42.42)"; exit 1; }
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for p in image modules; do
    URL=https://launchpad.net/ubuntu/+archive/primary/+files/linux-$p-$1_$2_amd64.deb
    curl -sSfL --retry 6 --retry-delay 10 -o "$TMP/$p.deb" "$URL"
    SHA=$(sha256sum < "$TMP/$p.deb" | cut -d' ' -f1)
    APT=$(apt-cache show "linux-$p-$1=$2" 2>/dev/null | sed -n 's/^SHA256: //p' | head -n 1)
    case $APT in
        "$SHA") echo "linux-$p-$1: the same SHA-256 in apt's signed index" ;;
        '') echo "linux-$p-$1: not in this machine's apt, so its SHA-256 is Launchpad's word alone" ;;
        *) echo "linux-$p-$1: apt says $APT, Launchpad's file is $SHA: NOT pinned"; exit 1 ;;
    esac
    if [ $p = image ]; then
        dpkg-deb -x "$TMP/image.deb" "$TMP/files"
        LINE="x86_64 $1 $(sha256sum < "$TMP/files/boot/vmlinuz-$1" | cut -d' ' -f1) $SHA $URL"
        PIN=aios/image/kernel.pin
    else
        LINE="x86_64 $1 $SHA $URL"
        PIN=aios/image/modules.pin
    fi
    { grep -v '^x86_64 ' "$PIN"; echo "$LINE"; } > "$TMP/pin"
    cp "$TMP/pin" "$PIN"
    echo "$PIN: $LINE"
done
