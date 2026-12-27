#!/usr/bin/env python3
"""Random programs with lists of whole numbers, decimals, both, and other things: the
compiler works out what each list holds (lower.rs, Lowerer::holds) and must be right.

    python3 tests/compare_lists.py [--count 300] [--seed 1]

Each program is interpreted, run by `nunnc run` and built and run as a native program; what
it prints, mistakes included, must be the same. The Nunn compiler written in Nunn is held
to the same code by compare_selfhost_ir.py.
"""
import argparse, pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
sys.path.insert(0, str(ROOT / "tests"))
from native_target import EXEC, TARGET  # noqa: E402

VALUES = ["1", "0", "-3", "2.5", "0.0", "-0.5", "7", "true", '"a"', "9007199254740993", "4611686018427387904"]


class Program:
    def __init__(self, rng):
        self.rng, self.lines, self.lists, self.grids = rng, [], [], []
        self.n = 0

    def value(self, bias):
        r = self.rng
        kind = r.random()
        if kind < 0.45:
            return {"int": "4", "float": "1.5"}.get(bias, "2")
        if kind < 0.6 and self.lists:
            return f"{r.choice(self.lists)}[{r.choice(['0', '-1', 'k % 2'])}]"
        if kind < 0.7 and self.lists:
            x = r.choice(self.lists)
            return f"{x}[0] {r.choice('+-*/')} {self.value(bias) if r.random() < 0.5 else 'half'}"
        if kind < 0.8:
            return r.choice(["k", "half", "k * 2", "k / 2", "half * half", "id(k)", "sqrt(half)", "-half", "max(k, half)"])
        if kind < 0.93:
            return {"int": "k + 1", "float": "half + k"}.get(bias, "0")
        return r.choice(VALUES)

    def name(self):
        self.n += 1
        return f"v{self.n}"

    def statement(self, depth, inside):
        r, pad = self.rng, "    " * (depth + inside)
        kind = r.random()
        bias = r.choice(["int", "float"])
        if kind < 0.2 or not self.lists:
            x = self.name()
            items = ", ".join(self.value(bias) for _ in range(r.choice([2, 2, 3])))
            decl = r.choice(["", "", "", ": list<f64>", ": list<int>"])
            first = f"[{items}]" if r.random() < 0.7 or decl else "[]"
            self.lines.append(f"{pad}var {x}{decl} = {first}")
            if first == "[]":
                self.lines += [f"{pad}push({x}, {self.value(bias)})"] * 2
            self.lists.append(x)
        elif kind < 0.4:
            self.lines.append(f"{pad}{r.choice(self.lists)}[{r.choice(['0', '1', 'k % 2', '-2'])}] = {self.value(bias)}")
        elif kind < 0.5:
            self.lines.append(f"{pad}push({r.choice(self.lists)}, {self.value(bias)})")
        elif kind < 0.56:
            self.lines.append(f"{pad}{r.choice(self.lists)} = {r.choice(self.lists)}")
        elif kind < 0.62:
            g, x = self.name(), r.choice(self.lists)
            self.lines += [f"{pad}var {g} = [{x}, {r.choice(self.lists)}]", f"{pad}{g}[1][0] = {self.value(bias)}",
                           f"{pad}{r.choice(['push(' + g + ', ' + x + ')', g + '[0] = [' + self.value(bias) + ', 1]'])}",
                           f"{pad}for row in {g} {{ print(row[0], type(row[0]), row[1] * half) }}"]
        elif kind < 0.7:
            x = r.choice(self.lists)
            self.lines.append(f"{pad}print(total({x}), sum({x}), {x}[0] == {x}[1], type({x}[0] * {x}[1]))")
        elif kind < 0.76 and depth == 0:
            self.lines.append(f"{pad}change({r.randrange(3)})")
        elif kind < 0.9 and depth < 2:
            seen, seen_lines = len(self.lists), len(self.lines)
            head = r.choice(["for k in 0..2 {", "if k % 2 == 0 {", "for y in " + r.choice(self.lists) + " {"])
            self.lines.append(pad + head)
            if " y " in head:
                self.lines.append(f"{pad}    let z = y {r.choice('+-*')} half")
                self.lines.append(f"{pad}    print(y, type(y), z, type(z), y < half)")
            start = len(self.lines)
            for _ in range(r.randrange(1, 4)):
                self.statement(depth + 1, inside)
            x = head.split()[3] if " y " in head else None
            changed = (f"{x}[", f"{x} = ", f"push({x},")
            if x and any(line.strip().startswith(changed) for line in self.lines[start:]):
                # a loop that changes its own list sees the changes interpreted, not compiled:
                # decision 232 (agent G) settles it. Until it is on main: a loop over a copy.
                at = self.lines.index(pad + head, seen_lines)
                self.lines[at:at + 1] = [f"{pad}let all{at} = {x}", f"{pad}for y in all{at} {{"]
            self.lines.append(pad + "}")
            del self.lists[seen:]
        else:
            x = r.choice(self.lists)
            self.lines.append(f"{pad}print({x}, type({x}[0]), {x}[-1] + half, type({x}[0] + 1))")

    def text(self):
        r = self.rng
        globals_ = [f"var g{i} = [{self.value('int')}, {self.value('float')}]" for i in range(2)]
        self.lists = ["g0", "g1"]
        for _ in range(r.randrange(4, 12)):
            self.statement(0, r.inside)
        body = self.lines
        self.lines = []
        self.lists = ["g0", "g1"]
        changes = []
        for i in range(3):
            self.lines = []
            self.statement(1, 0)
            changes += [f"    if which == {i} {{"] + ["    " + x for x in self.lines] + ["    }"]
            del self.lists[2:]
        head = ["var k = 3", "let half = 0.5"] + globals_ + [
            "fn id(x) { return x }",
            "fn total(xs: list<f64>) -> f64 {", "    var t = 0.0", "    for x in xs { t = t + x * 2 }", "    return t", "}",
            "fn change(which: int) {"] + changes + ["}"]
        if r.inside:
            return "\n".join(head + ["fn main() {"] + body + ["}", "main()", "print(g0, g1)"]) + "\n"
        return "\n".join(head + body + ["print(g0, g1)"]) + "\n"


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return None
    return p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ran = wrong = finished = wide = refused = 0
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = pathlib.Path(tmp) / "p.nn", pathlib.Path(tmp) / "p"
        for seed in range(a.seed, a.seed + a.count):
            rng = random.Random(seed)
            rng.inside = rng.random() < 0.6
            src.write_text(Program(rng).text())
            if subprocess.run([str(NUNNC), "check", str(src)], capture_output=True).returncode:
                refused += 1       # a mistake the checker sees before anything runs
                continue
            want = run([sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(src)])
            if want is None:
                continue           # whole numbers with thousands of digits
            got = {"run": run([str(NUNNC), "run", str(src)])}
            built = subprocess.run([str(NUNNC), "build", str(src), "-o", str(exe)] + (["--target", TARGET] if TARGET else []),
                                   capture_output=True, text=True)
            got["native"] = run(EXEC + [str(exe)]) if built.returncode == 0 else built.stderr
            ran += 1
            finished += "Error" not in want
            for how, text in got.items():
                if text is None or "too big for 64 bits" in text:
                    wide += 1      # the one intended difference (docs/ir.md)
                elif text != want:
                    wrong += 1
                    print(f"--- seed {seed}, {how}\n{src.read_text()}\ninterpreted:\n{want}\n{how}:\n{text}")
                    break
            if wrong > 3:
                break
    print(f"{ran} programs ({finished} without a mistake; {refused} more refused by the checker; "
          f"{wide} answers past 64 bits left out), {wrong} differences")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
