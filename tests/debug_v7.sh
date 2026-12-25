cat > /tmp/gen.py <<'P'
import sys; sys.argv=["x"]; sys.path.insert(0,"tests")
import check_numbers as c
for m in (c.whole_numbers,c.mixed,c.rounding,c.decimals,c.printing,c.functions,c.sums): m()
t,ch,b=c.SECTIONS[-1]
v=[l for l,w in ch if not isinstance(w,c.Told)]
for n in (1,5,20,60,120,180,240,300,372):
    open(f"/tmp/s{n}.nn","w").write(c.HELPERS+c.LAST+b+"\n".join(f"print({l})" for l in v[:n])+"\n")
P
python3 /tmp/gen.py
qemu-arm --version | head -1; arm-linux-gnueabihf-ld --version | head -1
for n in 1 5 20 60 120 180 240 300 372; do
  compiler/target/release/nunnc build /tmp/s$n.nn --target armv7 -o /tmp/s$n
  arm-linux-gnueabihf-size /tmp/s$n | tail -1
  qemu-arm /tmp/s$n > /tmp/out$n 2>/tmp/err$n; echo "n=$n rc=$? lines=$(wc -l < /tmp/out$n) $(head -c 300 /tmp/err$n)"
  if [ -s /tmp/err$n ] && [ -z "$seen" ]; then seen=1
    qemu-arm -d in_asm -D /tmp/log /tmp/s$n >/dev/null 2>&1; tail -70 /tmp/log
    arm-linux-gnueabihf-nm -n /tmp/s$n | grep -v ' [abd] ' | awk 'NR%1==0' > /tmp/nm
    pc=$(grep -o '^0x[0-9a-f]*' /tmp/log | tail -1); echo "last pc $pc"
    python3 - "$pc" <<'P'
import sys
pc=int(sys.argv[1],16); prev=None
for l in open("/tmp/nm"):
    p=l.split()
    if len(p)<3: continue
    if int(p[0],16)>pc: print("in",prev,"before",p); break
    prev=p
P
    ulimit -s; ulimit -s unlimited; qemu-arm -s 200000000 /tmp/s$n 2>&1 | tail -2 | cut -c1-200
  fi
done
