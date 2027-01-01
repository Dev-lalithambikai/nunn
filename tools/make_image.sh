#!/bin/sh
# tools/make_image.sh - build a bootable AIOS image for this machine's architecture
# (x86-64 or ARM64): a Linux kernel and an initramfs holding busybox, the AIOS programs
# written in Nunn (the planner and the AI service, built as native code by nunnc), the
# tiny language model and its notes.
#
#   sh tools/make_image.sh [kernel] [out folder]     (default kernel: the pinned one, see
#               tools/get_kernel.sh and aios/image/kernel.pin; a kernel given by hand is
#               used as it is, with a warning; out/kernel.txt says which kernel it was)
#   x86-64: qemu-system-x86_64 -kernel out/vmlinuz -initrd out/aios.cpio.gz -append console=ttyS0 -nographic -m 512
#   ARM64:  qemu-system-aarch64 -M virt -cpu max -kernel out/vmlinuz -initrd out/aios.cpio.gz \
#               -append console=ttyAMA0 -nographic -m 1024
#
# Add aios.test to -append to boot, answer the test questions and power off (CI does).
# Needs: cargo, cc, a static busybox (Ubuntu: busybox-static), util-linux, a kernel image,
# and on x86-64 kmod and zstd (the drivers, aios/image/modules).
# The image must start on any 64-bit processor (decision 210), so build it on a machine
# whose packages are Ubuntu's ordinary amd64 ones (GitHub: ubuntu-24.04, not ubuntu-latest,
# which has amd64v3 packages for processors from 2013 on; those are refused here).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
KERNEL=${1:-}
OUT=${2:-$ROOT/aios/image/out}
BUSYBOX=$(command -v busybox || true)
[ -n "$BUSYBOX" ] || { echo "make_image.sh: needs busybox (a static one: apt install busybox-static)"; exit 1; }
# the image takes busybox, util-linux and the C library from this machine, so they must be
# the ones for every processor: with amd64v3 ones an older laptop stops at once (decision 210)
if command -v dpkg > /dev/null && dpkg -s busybox-static libc6 util-linux 2>/dev/null | grep -i '^Architecture-Variant:.*v[2-9]'; then
    echo "make_image.sh: this machine's packages are for newer processors only (see above): the image would not start on older ones. Build on Ubuntu 24.04, or without amd64v3 packages."
    exit 1
fi
PINNED=""
[ -n "$KERNEL" ] || PINNED=yes
if [ -z "$KERNEL" ]; then
    KERNEL=$(sh "$ROOT/tools/get_kernel.sh") || exit 1
else
    echo "make_image.sh: WARNING: $KERNEL is not checked against aios/image/kernel.pin"
fi
(cd "$ROOT/compiler" && cargo build --release -q)
NUNNC="$ROOT/compiler/target/release/nunnc"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
FS="$OUT/fs"
rm -rf "$FS"
mkdir -p "$FS/bin" "$FS/usr/local/bin" "$FS/usr/share/aios/ai" "$FS/etc"
cp "$BUSYBOX" "$FS/bin/busybox"
# /init starts with #!/bin/sh, and the kernel needs that shell before /init can create
# the applet links itself: so the image has /bin/sh from the start (shortcut: one link)
ln -s busybox "$FS/bin/sh"
"$NUNNC" build "$ROOT/aios/aios.nn" -o "$FS/usr/local/bin/aios-plan"
"$NUNNC" build "$ROOT/aios/ai/aios-ai.nn" -o "$FS/usr/local/bin/aios-ai"
"$NUNNC" build "$ROOT/aios/ai/aios-ask.nn" -o "$FS/usr/local/bin/aios-ask"
"$NUNNC" build "$ROOT/aios/lotus/aios-pin.nn" -o "$FS/usr/local/bin/aios-pin"
"$NUNNC" build "$ROOT/aios/ai/aios-key.nn" -o "$FS/usr/local/bin/aios-key"
# privileged actions behind the five Owner Gates (decision 152)
"$NUNNC" build "$ROOT/aios/lotus/aios-owner.nn" -o "$FS/usr/local/bin/aios-owner"
# training on the device (decisions 121-129): the tiny model, and LoRA for real models
"$NUNNC" build "$ROOT/aios/ai/aios-train.nn" -o "$FS/usr/local/bin/aios-train"
"$NUNNC" build "$ROOT/aios/ai/aios-tune.nn" -o "$FS/usr/local/bin/aios-tune"
cp "$ROOT/aios/lotus/aios-lock" "$FS/usr/local/bin/aios-lock"
cp "$ROOT/aios/lotus/aios-gates" "$FS/usr/local/bin/aios-gates"
cp "$ROOT/aios/ai/tiny.safetensors" "$ROOT/aios/ai/notes.txt" "$FS/usr/share/aios/ai/"
cp "$ROOT/aios/lotus/aios-petal" "$FS/usr/local/bin/aios-petal"
# app petals (decision 109) need util-linux's unshare, setpriv and prlimit (busybox's
# setpriv cannot change the uid)
mkdir -p "$FS/usr/lib/aios"
for t in unshare setpriv prlimit; do
    p=$(command -v "$t") || { echo "make_image.sh: needs $t (util-linux)"; exit 1; }
    cp -L "$p" "$FS/usr/lib/aios/$t"
done
# (one try at a time in aios-gates and aios-sound-on: this busybox has no flock)
cp -L "$(command -v flock)" "$FS/usr/local/bin/flock" || { echo "make_image.sh: needs flock (util-linux)"; exit 1; }
# the petal's own guards (Landlock and seccomp, decision 140), built with nunnc
cp "$ROOT/compiler/target/release/aios-confine" "$FS/usr/lib/aios/aios-confine"
# sound (decisions 330 to 332): the program that talks to the card, and the microphone's guard
cp "$ROOT/compiler/target/release/aios-sound" "$FS/usr/lib/aios/aios-sound"
cp "$ROOT/aios/lotus/aios-mic.nn" "$FS/usr/share/aios/"
cp "$ROOT/aios/image/init" "$FS/init"
cp "$ROOT/aios/image/aios-report" "$ROOT/aios/image/aios-keep" "$ROOT/aios/image/aios-sound-on" "$ROOT/aios/image/aios-play" "$ROOT/aios/image/aios-mic" "$ROOT/aios/image/aios-boot-lock" "$FS/usr/local/bin/"
(cd "$FS/usr/local/bin" && chmod 755 aios-boot-lock aios-report aios-keep aios-sound-on aios-play aios-mic && ln -s aios-play aios-record)
# drivers (decision 211): those aios/image/modules names and what they need, in the order
# to load them, unpacked (busybox's insmod reads plain files; the kernel's makers signed them)
if [ -n "$PINNED" ]; then
    BASE=$(sh "$ROOT/tools/get_modules.sh")
    if [ -n "$BASE" ]; then
        REL=$(ls "$BASE/lib/modules")
        [ "$(basename "$KERNEL")" = "vmlinuz-$REL" ] || { echo "make_image.sh: kernel.pin and modules.pin name different kernels"; exit 1; }
        mkdir -p "$FS/lib/aios-modules"
        # (sound's are apart: only a computer with a sound device loads them, decision 330)
        for LIST in modules:order sound-modules:sound; do
            ORDER="$FS/lib/aios-modules/${LIST#*:}"
            : > "$ORDER"
            for m in $(grep -v '^#' "$ROOT/aios/image/${LIST%:*}"); do
                WHERE=$(modprobe -C /dev/null -d "$BASE" -S "$REL" --show-depends "$m") || { echo "make_image.sh: the kernel has no driver $m"; exit 1; }
                for ko in $(echo "$WHERE" | sed -n 's/^insmod \([^ ]*\).*/\1/p'); do
                    n=$(basename "$ko" | sed 's/\.ko.*//')
                    [ ! -e "$FS/lib/aios-modules/$n.ko" ] || continue
                    case $ko in *.zst) zstd -dqc "$ko" > "$FS/lib/aios-modules/$n.ko" ;; *) cp "$ko" "$FS/lib/aios-modules/$n.ko" ;; esac
                    echo "$n" >> "$ORDER"
                done
            done
            echo "drivers in the image (${LIST%:*}): $(tr '\n' ' ' < "$ORDER")(the others in aios/image/${LIST%:*} are part of the kernel)"
        done
    fi
fi
chmod 755 "$FS/usr/local/bin/aios-petal"
# Nunn itself on the console: the compiler (nunnc run program.nn; building native programs
# needs a C linker, which the image does not have) and the examples
cp "$NUNNC" "$FS/usr/local/bin/nunnc"
mkdir -p "$FS/usr/share/aios/examples"
cp "$ROOT"/examples/*.nn "$FS/usr/share/aios/examples/"
# Real models (AIOS_MODELS=a folder of model folders, as aios-ai takes them): copied in and
# signed with this image's own key (made once in $OUT/keys; the secret half never goes into
# the image), whose public half goes into /etc/aios/keys, so the AI service checks every
# model it loads. The service chooses the largest that fits the machine (models.nn). With
# keys installed the tiny model is signed too.
# With AIOS_MODELS_ON=stick they go to $OUT/stick/models instead, for a stick's own file
# system (tools/make_usb_image.sh), and the image holds only the key.
if [ -n "${AIOS_MODELS:-}" ]; then
    MODELS="$FS/usr/share/aios/models"
    [ "${AIOS_MODELS_ON:-}" != stick ] || MODELS="$OUT/stick/models"
    rm -rf "$MODELS"
    "$NUNNC" build "$ROOT/aios/lotus/aios-sign.nn" -o "$OUT/aios-sign"
    mkdir -p "$OUT/keys" "$FS/etc/aios/keys" "$MODELS"
    # (a whole path: aios-sign takes a relative one from its source folder)
    [ -e "$OUT/keys/image.key" ] || "$OUT/aios-sign" keygen "$OUT/keys/image"
    cp -r "$AIOS_MODELS/." "$MODELS/"
    for m in "$MODELS"/*/; do
        "$OUT/aios-sign" model "${m%/}" "$OUT/keys/image.key"
    done
    "$OUT/aios-sign" model "$FS/usr/share/aios/ai/tiny.safetensors" "$OUT/keys/image.key"
    cp "$OUT/keys/image.pub" "$FS/etc/aios/keys/"
fi
chmod 755 "$FS/init"
# the shared libraries the Nunn programs need (the C library, libm, the loader)
for prog in "$FS/usr/local/bin/"* "$FS/usr/lib/aios/"*; do
    [ "$(head -c 2 "$prog")" = "#!" ] && continue
    ldd "$prog" | grep -o '/[^ ]*' | while read -r lib; do
        mkdir -p "$FS$(dirname "$lib")"
        cp -L "$lib" "$FS$lib"
    done
done
echo "aios" > "$FS/etc/hostname"
# every shell on the console reads this: there is no init to ask for a clean switch-off
mkdir -p "$FS/etc/aios"
printf "alias poweroff='poweroff -f'\nalias reboot='reboot -f'\nPS1='aios:\\w# '\n" > "$FS/etc/aios/shell"
python3 "$ROOT/tools/mkinitramfs.py" "$FS" "$OUT/aios.cpio.gz"
if [ -r "$KERNEL" ] && [ "$(uname -m)" = aarch64 ]; then
    python3 "$ROOT/tools/unpack_kernel.py" "$KERNEL" "$OUT/vmlinuz"   # qemu boots a plain Image
elif [ -r "$KERNEL" ]; then
    cp "$KERNEL" "$OUT/vmlinuz"
else
    echo "make_image.sh: cannot read the kernel $KERNEL (try sudo, or give a kernel path); the initramfs is ready"
fi
if [ -r "$KERNEL" ]; then
    echo "$(basename "$KERNEL") sha256 $(sha256sum < "$KERNEL" | cut -d' ' -f1)" > "$OUT/kernel.txt"
    echo "kernel: $(cat "$OUT/kernel.txt")"
fi
echo "AIOS image in $OUT: vmlinuz and aios.cpio.gz"
