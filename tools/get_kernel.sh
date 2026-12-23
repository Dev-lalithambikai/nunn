#!/bin/sh
# tools/get_kernel.sh - the Linux kernel AIOS images are built from: exactly the one that
# aios/image/kernel.pin names for this machine, by version and SHA-256 (decision 191).
#
#   sh tools/get_kernel.sh [folder]     (default: aios/image/out/kernel)
#
# Prints the kernel file's path. The build machine's own /boot is used when it holds that
# very file; otherwise the package is fetched once into the folder. A package or a kernel
# with another SHA-256 is refused (and deleted), and nothing is printed.
# Needs curl and dpkg-deb when the kernel must be fetched.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${1:-$ROOT/aios/image/out/kernel}
PIN=$ROOT/aios/image/kernel.pin
die() { echo "get_kernel.sh: $*" >&2; exit 1; }
is() { [ -r "$1" ] && [ "$(sha256sum < "$1" | cut -d' ' -f1)" = "$2" ]; }
MACHINE=$(uname -m)
LINE=$(grep "^$MACHINE " "$PIN") || die "$PIN names no kernel for $MACHINE"
set -- $LINE
[ $# = 5 ] || die "a broken line for $MACHINE in $PIN"
RELEASE=$2 KERNEL_SHA=$3 DEB_SHA=$4 URL=$5
for k in "$DIR/vmlinuz-$RELEASE" "/boot/vmlinuz-$RELEASE"; do
    if is "$k" "$KERNEL_SHA"; then echo "$k"; exit 0; fi
done
mkdir -p "$DIR"
TMP=$(mktemp -d "$DIR/tmp.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
curl -sSfL --retry 6 --retry-delay 10 -o "$TMP/kernel.deb" "$URL" >&2 || die "could not fetch $URL"
is "$TMP/kernel.deb" "$DEB_SHA" || die "the package from $URL is not the pinned one (its SHA-256 differs): refused"
dpkg-deb -x "$TMP/kernel.deb" "$TMP/files"
is "$TMP/files/boot/vmlinuz-$RELEASE" "$KERNEL_SHA" || die "the kernel in the package is not the pinned one (its SHA-256 differs): refused"
mv "$TMP/files/boot/vmlinuz-$RELEASE" "$DIR/vmlinuz-$RELEASE"
echo "$DIR/vmlinuz-$RELEASE"
