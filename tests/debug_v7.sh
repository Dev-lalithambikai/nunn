CC=arm-linux-gnueabihf-gcc
for mb in 1 14 15 16 17 20; do
cat > /tmp/c.c <<C
#include <stdio.h>
__asm__(".text\n.space $mb*1024*1024\n");
int main(void){ puts("hello"); return 0; }
C
$CC -static -O1 /tmp/c.c -o /tmp/c$mb; echo "plain C, $mb MB: $(qemu-arm /tmp/c$mb 2>&1)"
if ! qemu-arm /tmp/c$mb >/dev/null 2>&1 && [ -z "$seen" ]; then seen=1
 qemu-arm -one-insn-per-tb -d in_asm,exec,cpu,nochain -D /tmp/log /tmp/c$mb; tail -60 /tmp/log
 arm-linux-gnueabihf-objdump -d /tmp/c$mb --disassemble=memchr_ifunc | tail -20
 arm-linux-gnueabihf-readelf -lr /tmp/c$mb
fi
done
