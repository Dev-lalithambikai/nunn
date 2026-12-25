#!/bin/sh
# tools/termux-install.sh - Nunn and the AIOS AI service on an Android phone, in Termux
# (ARM64, no root). docs/phone-test.md says how to use it. One line in Termux:
#
#   curl -sSfL https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/termux-install.sh | sh
#
# It installs Termux's packages for building (git, rust, clang), fetches Nunn into
# ~/nunn (or uses $NUNN_SRC), builds nunnc and, with it, the AIOS programs as native ARM64
# code (falling back to running them with `nunnc run` if native linking fails), downloads
# small models sized for the phone's memory (the planner's rule picks among them when the
# service starts), signs them with a key made on the phone, and installs four commands:
#
#   nunn program.nn        run a Nunn program
#   aios-plan              what the planner sees and would choose
#   aios-ai-start          start the AI service in the background (aios-ai-stop stops it)
#   aios-ask 'question'    ask it
#
# $NUNN_MODELS (space-separated Hugging Face names) overrides the model choice.
set -eu
PREFIX=${PREFIX:-/data/data/com.termux/files/usr}
HOME_AIOS="$HOME/.aios"
say() { printf '\n== %s\n' "$*"; }

# (NUNN_TEST_HOST=1: a check of this script on another Linux machine, without pkg)
if [ "$(uname -m)" != aarch64 ] && [ -z "${NUNN_TEST_HOST:-}" ]; then
    echo "termux-install.sh: this phone is $(uname -m); Nunn's phone build needs ARM64 (aarch64)"
    exit 1
fi
say "Termux packages (git, rust, clang, curl)"
[ -n "${NUNN_TEST_HOST:-}" ] || pkg install -y git rust clang curl > /dev/null

SRC=${NUNN_SRC:-$HOME/nunn}
if [ -z "${NUNN_SRC:-}" ]; then
    if [ -d "$SRC/.git" ]; then
        say "Updating Nunn in $SRC"
        git -C "$SRC" pull --ff-only -q
    else
        say "Fetching Nunn into $SRC"
        git clone -q --depth 1 https://github.com/Dev-lalithambikai/nunn "$SRC"
    fi
fi

say "Building nunnc (the first time takes several minutes)"
(cd "$SRC/compiler" && cargo build --release -q)
NUNNC="$SRC/compiler/target/release/nunnc"
mkdir -p "$HOME_AIOS/bin" "$HOME_AIOS/run" "$HOME_AIOS/models" "$HOME_AIOS/keys" "$HOME_AIOS/memory"

say "Building the AIOS programs as ARM64 code"
NATIVE=1
for p in aios/aios.nn:aios-plan aios/ai/aios-ai.nn:aios-ai aios/ai/aios-ask.nn:aios-ask aios/lotus/aios-sign.nn:aios-sign \
         aios/ai/aios-train.nn:aios-train aios/ai/aios-tune.nn:aios-tune; do
    src=${p%%:*}
    name=${p##*:}
    if ! "$NUNNC" build "$SRC/$src" -o "$HOME_AIOS/bin/$name" 2> "$HOME_AIOS/build-$name.log"; then
        NATIVE=0
        # shortcut: run it on nunnc's IR machine instead (slower, same answers)
        printf '#!%s/bin/sh\nexec "%s" run "%s" "$@"\n' "$PREFIX" "$NUNNC" "$SRC/$src" > "$HOME_AIOS/bin/$name"
        chmod 755 "$HOME_AIOS/bin/$name"
        echo "   $name: native build failed (see $HOME_AIOS/build-$name.log); it runs with nunnc run"
    fi
done

say "Choosing models for this phone's memory"
TOTAL_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
TOTAL_GB=$((TOTAL_KB / 1048576))
# what to download: the service later picks the largest that fits what is free
# (and from 3.5 GB, PrismML's Ternary Bonsai 2 2B, the founder's choice: a GGUF model,
# 0.43 GB in its PTQ1_0 packing, about 1.2 GB in use; decision 145)
BONSAI=""
if [ -n "${NUNN_MODELS:-}" ]; then
    MODELS=$NUNN_MODELS
elif [ "$TOTAL_KB" -lt 3145728 ]; then
    MODELS="HuggingFaceTB/SmolLM2-135M-Instruct"
else
    MODELS="HuggingFaceTB/SmolLM2-135M-Instruct Qwen/Qwen2.5-0.5B-Instruct"
    [ "$TOTAL_KB" -lt 3670016 ] || BONSAI=Ternary-Bonsai-2-2B
fi
echo "   memory: about $TOTAL_GB GB; models: $MODELS $BONSAI"
[ "$MODELS" = none ] && MODELS=""
for m in $MODELS; do
    d="$HOME_AIOS/models/$(basename "$m")"
    mkdir -p "$d"
    for f in config.json tokenizer.json model.safetensors; do
        [ -s "$d/$f" ] || curl -sSfL --retry 6 --retry-delay 10 -o "$d/$f" "https://huggingface.co/$m/resolve/main/$f"
    done
done

if [ -n "$BONSAI" ]; then
    d="$HOME_AIOS/models/$BONSAI"
    mkdir -p "$d"
    [ -s "$d/model.gguf" ] || curl -sSfL --retry 6 --retry-delay 10 -o "$d/model.gguf" \
        "https://huggingface.co/prism-ml/$BONSAI-gguf/resolve/main/$BONSAI-PTQ1_0.gguf"
    # its size for the planner, read from the file's header (tools/gguf_size.py: Python)
    command -v python3 > /dev/null || [ -n "${NUNN_TEST_HOST:-}" ] || pkg install -y python > /dev/null
    python3 "$SRC/tools/gguf_size.py" "$d/model.gguf" > /dev/null
fi

say "Signing the models with this phone's own key"
if [ ! -e "$HOME_AIOS/keys/phone.key" ]; then
    # (a relative path would be taken from the program's own folder: give it whole)
    "$HOME_AIOS/bin/aios-sign" keygen "$HOME_AIOS/keys/phone" > /dev/null
fi
mkdir -p "$HOME_AIOS/trusted"
cp "$HOME_AIOS/keys/phone.pub" "$HOME_AIOS/trusted/"
chmod 700 "$HOME_AIOS/keys"
for d in "$HOME_AIOS/models"/*/; do
    [ -d "$d" ] || continue
    "$HOME_AIOS/bin/aios-sign" model "${d%/}" "$HOME_AIOS/keys/phone.key" > /dev/null
done

say "Installing the commands"
cat > "$PREFIX/bin/nunn" <<EOF
#!$PREFIX/bin/sh
exec "$NUNNC" run "\$@"
EOF
cat > "$PREFIX/bin/aios-plan" <<EOF
#!$PREFIX/bin/sh
exec "$HOME_AIOS/bin/aios-plan" "\$@"
EOF
cat > "$PREFIX/bin/aios-ai-start" <<EOF
#!$PREFIX/bin/sh
# the AI service in the background; its log is $HOME_AIOS/ai.log
if [ -e "$HOME_AIOS/ai.pid" ] && kill -0 "\$(cat "$HOME_AIOS/ai.pid")" 2> /dev/null; then
    echo "the AI service is already running"; exit 0
fi
# (ask and answers: folders of questions that versions before decision 220 left there)
rm -rf "$HOME_AIOS/run/socket" "$HOME_AIOS/run/ask" "$HOME_AIOS/run/answers"
umask 077
nohup "$HOME_AIOS/bin/aios-ai" "$HOME_AIOS/run" "$HOME_AIOS/models" "$SRC/aios/ai/notes.txt" \\
    --keys "$HOME_AIOS/trusted" --memory "$HOME_AIOS/memory" --kv-pages "$HOME_AIOS/run" \\
    > "$HOME_AIOS/ai.log" 2>&1 &
echo \$! > "$HOME_AIOS/ai.pid"
i=0
while [ ! -S "$HOME_AIOS/run/socket" ] && [ \$i -lt 1200 ]; do sleep 0.5; i=\$((i+1)); done
grep -E "^(chose|no installed model|signatures|refused)" "$HOME_AIOS/ai.log" || true
if [ -S "$HOME_AIOS/run/socket" ]; then echo "the AI service is ready: aios-ask 'a question'"; else echo "the AI service did not start; see $HOME_AIOS/ai.log"; exit 1; fi
EOF
cat > "$PREFIX/bin/aios-ai-stop" <<EOF
#!$PREFIX/bin/sh
[ -e "$HOME_AIOS/ai.pid" ] && kill "\$(cat "$HOME_AIOS/ai.pid")" 2> /dev/null; rm -f "$HOME_AIOS/ai.pid" "$HOME_AIOS/run/socket"; echo stopped
EOF
cat > "$PREFIX/bin/aios-ask" <<EOF
#!$PREFIX/bin/sh
exec "$HOME_AIOS/bin/aios-ask" "$HOME_AIOS/run" "\$@"
EOF
# training on the phone (decisions 121-129)
for t in aios-train aios-tune; do
    printf '#!%s/bin/sh\nexec "%s/bin/%s" "$@"\n' "$PREFIX" "$HOME_AIOS" "$t" > "$PREFIX/bin/$t"
done
chmod 755 "$PREFIX/bin/nunn" "$PREFIX/bin/aios-plan" "$PREFIX/bin/aios-ai-start" "$PREFIX/bin/aios-ai-stop" "$PREFIX/bin/aios-ask" \
    "$PREFIX/bin/aios-train" "$PREFIX/bin/aios-tune"

say "Done"
if [ $NATIVE = 1 ]; then echo "   the AIOS programs run as native ARM64 code"; else echo "   some AIOS programs run with nunnc run (native linking failed)"; fi
echo "   try:  nunn $SRC/examples/hello.nn"
echo "         aios-plan"
echo "         aios-ai-start   then   aios-ask 'What is the capital of France?'"
