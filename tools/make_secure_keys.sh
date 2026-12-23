#!/bin/sh
# tools/make_secure_keys.sh - the owner's own Secure Boot keys (decision 192), made on the
# owner's machine and kept there.
#
#   sh tools/make_secure_keys.sh FOLDER        (e.g. a folder on an encrypted USB stick)
#
# Makes in FOLDER, readable by the owner alone:
#   PK, KEK, db   .key (secret!), .crt (PEM) and .cer (DER) for each: the platform key (who
#                 owns the machine's boot settings), the key exchange key (who may change
#                 the list of trusted signers) and the signing key (who signs AIOS images)
#   *.auth        the public halves, signed, as the firmware's own key menu takes them
#   guid          the owner's identifier, in every one of them
# RSA-2048 with SHA-256, which every UEFI firmware checks. It never writes over keys that
# are there, and refuses a folder inside a git repository: a secret key that is pushed once
# is public for ever. Who holds db.key can sign an image your machine will start: keep the
# folder off the machine it protects, with a copy somewhere safe.
# Needs openssl and efitools (apt install efitools).
set -eu
die() { echo "make_secure_keys.sh: $*" >&2; exit 1; }
[ $# = 1 ] || die "give the folder for the keys"
for t in openssl cert-to-efi-sig-list sign-efi-sig-list; do
    command -v $t > /dev/null || die "needs $t (apt install openssl efitools)"
done
umask 077
mkdir -p "$1"
DIR=$(cd "$1" && pwd)
D=$DIR
while :; do
    [ ! -e "$D/.git" ] || die "$DIR is inside the git repository $D: secret keys must never be there"
    [ "$D" != / ] || break
    D=$(dirname "$D")
done
for k in PK KEK db; do
    [ ! -e "$DIR/$k.key" ] || die "$DIR/$k.key is there already: not touched"
done
cat /proc/sys/kernel/random/uuid > "$DIR/guid"
GUID=$(cat "$DIR/guid")
for k in PK KEK db; do
    openssl req -new -x509 -newkey rsa:2048 -sha256 -nodes -days 3650 -subj "/CN=AIOS owner $k/" \
        -keyout "$DIR/$k.key" -out "$DIR/$k.crt" 2> /dev/null
    openssl x509 -in "$DIR/$k.crt" -outform DER -out "$DIR/$k.cer"
    cert-to-efi-sig-list -g "$GUID" "$DIR/$k.crt" "$DIR/$k.esl"
done
sign-efi-sig-list -g "$GUID" -k "$DIR/PK.key" -c "$DIR/PK.crt" PK "$DIR/PK.esl" "$DIR/PK.auth" > /dev/null
sign-efi-sig-list -g "$GUID" -k "$DIR/PK.key" -c "$DIR/PK.crt" KEK "$DIR/KEK.esl" "$DIR/KEK.auth" > /dev/null
sign-efi-sig-list -g "$GUID" -k "$DIR/KEK.key" -c "$DIR/KEK.crt" db "$DIR/db.esl" "$DIR/db.auth" > /dev/null
echo "Secure Boot keys in $DIR. The .key files are secret: back them up, and never copy them into the repository or onto the machine they protect."
