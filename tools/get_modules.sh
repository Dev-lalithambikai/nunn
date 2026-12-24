#!/bin/sh
# tools/get_modules.sh - the drivers (kernel modules) that belong to the pinned kernel:
# exactly the package aios/image/modules.pin names for this machine (decision 211).
#
#   sh tools/get_modules.sh [folder]     (default: aios/image/out/kernel)
#
# Fetches the package once, refuses one with another SHA-256, and prints a folder that
# holds lib/modules/RELEASE, ready for modprobe -d. Prints nothing when the pin has no
# line for this machine. Needs curl, dpkg-deb and depmod (kmod).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${1:-$ROOT/aios/image/out/kernel}
die() { echo "get_modules.sh: $*" >&2; exit 1; }
LINE=$(grep "^$(uname -m) " "$ROOT/aios/image/modules.pin") || exit 0
set -- $LINE
[ $# = 4 ] || die "a broken line in aios/image/modules.pin"
RELEASE=$2 SHA=$3 URL=$4
BASE=$DIR/modules-$SHA
if [ ! -d "$BASE" ]; then
    mkdir -p "$DIR"
    TMP=$(mktemp -d "$DIR/tmp.XXXXXX")
    trap 'rm -rf "$TMP"' EXIT
    curl -sSfL --retry 6 --retry-delay 10 -o "$TMP/modules.deb" "$URL" >&2 || die "could not fetch $URL"
    [ "$(sha256sum < "$TMP/modules.deb" | cut -d' ' -f1)" = "$SHA" ] || die "the package from $URL is not the pinned one (its SHA-256 differs): refused"
    dpkg-deb -x "$TMP/modules.deb" "$TMP/files"
    # (newer packages put them under /usr/lib/modules)
    [ -d "$TMP/files/lib/modules/$RELEASE" ] || { mkdir -p "$TMP/files/lib"; mv "$TMP/files/usr/lib/modules" "$TMP/files/lib/modules"; }
    [ -d "$TMP/files/lib/modules/$RELEASE" ] || die "the package holds no modules for $RELEASE"
    depmod -b "$TMP/files" "$RELEASE" >&2
    mv "$TMP/files" "$BASE"
fi
echo "$BASE"
