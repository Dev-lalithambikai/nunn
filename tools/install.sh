#!/bin/sh
# tools/install.sh - installs Nunn for you alone, without root, on Linux and macOS
# (docs/install.md). One line:
#
#   curl -fsSL https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/install.sh | sh
#
# It downloads the package for this machine, checks its SHA-256, puts it in
# ~/.local/share/nunn, and makes the commands nunn and nunnc in ~/.local/bin. Also:
#
#   sh install.sh --from nunn-linux-x86-64.tar.gz   from a file (SHA256SUMS or its .sha256
#                                                   file must be next to it)
#   sh install.sh                                   from an unpacked package, inside it
#   sh ~/.local/share/nunn/install.sh --remove      removes all of it
#
# $NUNN_URL: another place to download from.
set -eu

DIR="$HOME/.local/share/nunn"
BIN="$HOME/.local/bin"
MARK="# added by Nunn's installer"
die() { echo "install.sh: $*" >&2; exit 1; }

# the file the user's shell reads when it starts
rc_file() {
    case "${SHELL:-}" in
        */zsh) echo "$HOME/.zshrc" ;;
        */bash) if [ "$(uname -s)" = Darwin ]; then echo "$HOME/.bash_profile"; else echo "$HOME/.bashrc"; fi ;;
        *) echo "$HOME/.profile" ;;
    esac
}

remove() {
    for c in nunn nunnc; do
        # only our own links
        case "$(readlink "$BIN/$c" 2> /dev/null || true)" in "$DIR/"*) rm -f "$BIN/$c" ;; esac
    done
    for rc in "$HOME/.zshrc" "$HOME/.bashrc" "$HOME/.bash_profile" "$HOME/.profile"; do
        if [ -f "$rc" ] && grep -qF "$MARK" "$rc"; then
            # written back into the same file: its permissions, or a link to it, stay
            kept=$(grep -vF "$MARK" "$rc" || true)
            printf '%s\n' "$kept" > "$rc"
        fi
    done
    [ ! -f "$DIR/nunnc" ] || rm -rf "$DIR"
}

package_name() {
    case "$(uname -s)" in
        Linux) os=linux ;;
        Darwin) os=macos ;;
        *) die "there is no package for $(uname -s); on Windows use tools/install.ps1 (docs/install.md)" ;;
    esac
    case "$(uname -m)" in
        x86_64 | amd64) cpu=x86-64 ;;
        aarch64 | arm64) cpu=arm64 ;;
        *) die "there is no package for $(uname -m) yet; build it from the source (README.md)" ;;
    esac
    [ "$(uname -o 2> /dev/null || true)" != Android ] || die "on Android use tools/termux-install.sh (docs/phone-test.md)"
    [ "$os-$cpu" != macos-x86-64 ] || die "there is no package for Macs with Intel processors yet; build it from the source (README.md)"
    echo "nunn-$os-$cpu.tar.gz"
}

# download URL FILE
download() {
    if command -v curl > /dev/null; then curl -fsSL -o "$2" "$1"
    elif command -v wget > /dev/null; then wget -q -O "$2" "$1"
    else die "this needs curl or wget"; fi
}

sha256() {
    if command -v sha256sum > /dev/null; then sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum > /dev/null; then shasum -a 256 "$1" | cut -d' ' -f1
    else die "this needs sha256sum or shasum to check the package"; fi
}

# check FILE SUMS: the SHA-256 of FILE is the one SUMS gives for its name
check() {
    want=$(awk -v f="$(basename "$1")" '$2 == f || $2 == "*" f {print $1; exit}' "$2")
    [ -n "$want" ] || die "$(basename "$2") has no SHA-256 for $(basename "$1")"
    [ "$(sha256 "$1")" = "$want" ] || die "$(basename "$1") is damaged or was changed: its SHA-256 is not the one published. Nothing was installed."
}

main() {
    from=
    case "${1:-}" in
        --remove) remove; echo "Nunn was removed."; exit 0 ;;
        --from) from=${2:-}; [ -f "$from" ] || die "no such file: $from" ;;
        "") ;;
        *) die "usage: install.sh [--from PACKAGE.tar.gz | --remove]" ;;
    esac
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    here=$(dirname "$0")
    untar() { command -v tar > /dev/null || die "this needs tar to unpack the package"; tar -xzf "$1" -C "$tmp"; }
    if [ -n "$from" ]; then
        sums="$(dirname "$from")/SHA256SUMS"
        [ -f "$sums" ] || sums="${from%.tar.gz}.sha256"
        [ -f "$sums" ] || die "SHA256SUMS must be next to $from, so it can be checked"
        check "$from" "$sums"
        untar "$from"
    elif [ "$(basename "$0")" = install.sh ] && [ -f "$here/nunnc" ]; then
        [ "$(cd "$here" && pwd -P)" != "$(cd "$DIR" 2> /dev/null && pwd -P)" ] || die "Nunn is installed already (--remove removes it)"
        mkdir "$tmp/nunn"
        cp -RP "$here/." "$tmp/nunn/"
    else
        pack=$(package_name)
        url=${NUNN_URL:-https://github.com/Dev-lalithambikai/nunn/releases/latest/download}
        echo "Downloading $pack"
        download "$url/$pack" "$tmp/$pack" && download "$url/SHA256SUMS" "$tmp/SHA256SUMS" ||
            die "could not download $url/$pack (is there a network, and a published release?)"
        check "$tmp/$pack" "$tmp/SHA256SUMS"
        untar "$tmp/$pack"
    fi
    # it must run here before anything installed is replaced
    version=$("$tmp/nunn/nunnc" --version) ||
        die "this package does not run on this system (on Linux it needs glibc 2.17 or later, so not Alpine). Nothing was installed."
    [ ! -e "$DIR" ] || [ -f "$DIR/nunnc" ] || die "$DIR is there and is not Nunn's; move it away first"
    mkdir -p "$BIN" "$(dirname "$DIR")"
    for c in nunn nunnc; do
        if [ -e "$BIN/$c" ] || [ -L "$BIN/$c" ]; then
            case "$(readlink "$BIN/$c" || true)" in "$DIR/"*) ;; *) die "$BIN/$c is there and is not Nunn's; move it away first" ;; esac
        fi
    done
    remove
    mv "$tmp/nunn" "$DIR"
    ln -s "$DIR/nunn" "$BIN/nunn"
    ln -s "$DIR/nunnc" "$BIN/nunnc"
    echo "$version is installed in $DIR"
    case ":$PATH:" in
        *":$BIN:"*) echo "Try it:   nunn \"$DIR/examples/hello.nn\"" ;;
        *)
            rc=$(rc_file)
            # (on a line of its own, also when the file does not end with one)
            [ ! -s "$rc" ] || [ -z "$(tail -c 1 "$rc")" ] || echo >> "$rc"
            printf 'export PATH="$HOME/.local/bin:$PATH"  %s\n' "$MARK" >> "$rc"
            echo "Open a new terminal (so it finds the new command), then try it:"
            echo "   nunn \"$DIR/examples/hello.nn\""
            ;;
    esac
}

# the last line, so a download cut short runs nothing
main "$@"
