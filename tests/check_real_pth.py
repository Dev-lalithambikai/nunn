#!/usr/bin/env python3
"""A real PyTorch checkpoint read by read("x.pth") (decision 133): MiniMind's published
.pth weights (CI's real-model job downloads one). Nunn must read it without refusing
anything, give tensors of the shapes a MiniMind model has, all finite, the same in the
interpreter and `nunnc run`.

    python3 tests/check_real_pth.py path/to/full_sft_512.pth
"""
import pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"


def main():
    path = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        prog = pathlib.Path(tmp) / "pth.nn"
        prog.write_text(f'let m = read("{path}")\nvar n = 0\nvar weights = 0\nvar finite = true\n'
                        'for k in keys(m) {\n    if type(m[k]) == "tensor" {\n        n = n + 1\n'
                        '        var c = 1\n        for d in m[k].shape { c = c * d }\n        weights = weights + c\n'
                        '        let s = sum(abs(m[k]) * 0.0)\n        if s != 0.0 { finite = false }\n    }\n}\n'
                        'print(n, "tensors,", weights, "weights, all finite:", finite)\n'
                        'for k in keys(m) {\n    if find(k, "layers.0.") >= 0 or find(k, "embed") >= 0 { print(k, m[k].shape, m[k].dtype) }\n}\n',
                        encoding="utf-8")
        outs = [subprocess.run(c + [str(prog)], capture_output=True, text=True, timeout=3600)
                for c in ([str(NUNNC), "run"], [sys.executable, str(ROOT / "interpreter" / "nunn.py")])]
    print(outs[0].stdout + outs[0].stderr)
    ok = outs[0].returncode == 0 and "all finite: true" in outs[0].stdout and outs[0].stdout == outs[1].stdout
    print("ok   the real checkpoint reads the same both ways" if ok else
          f"FAIL\n  interpreter: {(outs[1].stdout + outs[1].stderr)[-1500:]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
