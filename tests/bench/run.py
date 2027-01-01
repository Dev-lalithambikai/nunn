#!/usr/bin/env python3
"""Nunn, Rust and Python on the same machine with the same inputs (docs/benchmarks.md).

    python3 tests/bench/run.py [--model FOLDER] [--rounds 5] [--out results.json] [--only WORD]

Needs nunnc built (cargo build --release in compiler/), rustc, and numpy. Builds the
programs, makes the inputs (inputs.py), checks that all sides give the same answers, and
only then times them: every program alone, one round of all of them after another, so a
slow spell of the machine falls on all. Prints the machine and Markdown tables (median,
smallest and largest). --model: a folder of the real SmolLM2-135M-Instruct
(config.json, model.safetensors, tokenizer.json); without it a random model of the same
shape stands in (inputs.py). --only: just the tests whose name has WORD in it.

The programs start with a clean environment, so settings such as OPENBLAS_NUM_THREADS do
not hold numpy (or anyone) back unseen. No numpy in this file: a child's peak memory
counts from the size of the process that starts it.
"""
import ast
import json
import os
import pathlib
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PY = sys.executable
NEW = 64                    # tokens each language model answers
PROGRAMS = ("hello", "nbody", "scalar", "words", "matmul", "lm", "ideas")
BODY_STEPS, SCALAR_STEPS, HELLO_RUNS = 200000, 20000000, 20
CLEAN = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ} | {"LANG": "C.UTF-8"}


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def run(cmd, env):
    """(output, seconds from start to end, peak memory in MB) of one program."""
    t0 = time.perf_counter()
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, env=CLEAN | env)
    out = p.stdout.read().decode()
    _, status, use = os.wait4(p.pid, 0)
    took = time.perf_counter() - t0
    p.returncode = os.waitstatus_to_exitcode(status)
    if p.returncode:
        sys.exit(f"{cmd} failed ({p.returncode}): {out[-500:]}")
    return out, took, use.ru_maxrss / 1024


def build(tmp):
    for f in PROGRAMS:
        for kind, flags in (("base", []), ("native", ["-C", "target-cpu=native"])):
            subprocess.run(["rustc", "--edition", "2021", "-C", "opt-level=3", *flags, "-o", tmp / f"{f}-{kind}", HERE / f"{f}.rs"],
                           check=True)
        shutil.copy(HERE / f"{f}.nn", tmp)
    for f in ("llama.nn", "checked.nn"):
        shutil.copy(ROOT / "aios" / "ai" / f, tmp)
    for f in PROGRAMS:
        subprocess.run([NUNNC, "build", tmp / f"{f}.nn", "-o", tmp / f"{f}-nn"], check=True, stdout=subprocess.DEVNULL)


def numbers(text):
    return [float(x) for x in text.split()]


def close(a, b, tol):
    a, b = numbers(a), numbers(b)
    return len(a) == len(b) and all(abs(x - y) <= tol * max(abs(x), abs(y), 1) for x, y in zip(a, b))


def fields(out):
    return {l.split(" ", 1)[0]: ast.literal_eval(l.split(" ", 1)[1]) for l in out.splitlines()}


def tests(tmp, model):
    """name -> [(what it is, command, environment)], the first the one others are checked against."""
    nn = lambda f, *a: [tmp / f"{f}-nn", *a]
    rs = lambda f, *a: [tmp / f"{f}-base", *a]
    rn = lambda f, *a: [tmp / f"{f}-native", *a]
    py = lambda f, *a: [PY, HERE / f"{f}.py", *a]
    one = {"NUNN_THREADS": "1", "BENCH_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    cores = len(os.sched_getaffinity(0))
    many = {"BENCH_THREADS": str(cores)}     # Nunn and numpy use every core when not told
    ids, text = tmp / "ids.txt", tmp / "words.txt"
    t = {"hello": [("Python", py("hello"), {}), ("Rust", rs("hello"), {}), ("Nunn", nn("hello"), {})]}
    for f, a in (("nbody", BODY_STEPS), ("scalar", SCALAR_STEPS), ("words", text)):
        t[f] = [("Python", py(f, a), {}), ("Rust", rs(f, a), {}), ("Rust, target-cpu=native", rn(f, a), {}),
                ("Nunn", nn(f, a), {})]
    t["words"].insert(1, ("Python, collections.Counter", py("words", text, "--counter"), {}))
    t |= {"matmul1024": [], "matmul1000": [], "lm": []}
    for n, env in ((1, one), (cores, many)):
        w = f", {n} thread{'s' * (n > 1)}"
        for size in ("1024", "1000"):
            mat = tmp / f"mat{size}.safetensors"
            t["matmul" + size] += [("numpy" + w, py("matmul", mat), env), ("Rust" + w, rs("matmul", mat), env),
                                   ("Rust, target-cpu=native" + w, rn("matmul", mat), env), ("Nunn" + w, nn("matmul", mat), env)]
        t["lm"] += [("numpy with a KV cache" + w, py("lm", model, ids, NEW, 0), env),
                    ("Rust" + w, rs("lm", model, ids, NEW), env),
                    ("Rust, target-cpu=native" + w, rn("lm", model, ids, NEW), env),
                    ("Nunn, f32" + w, nn("lm", model, ids, NEW, 0), env),
                    ("Nunn, 8-bit weights (not the same arithmetic)" + w, nn("lm", model, ids, NEW, 8), env)]
    t["ideas"] = [("what the packed layouts of ideas.rs would give, 1 thread", [tmp / "ideas-base"], {}),
                  ("the same, target-cpu=native", [tmp / "ideas-native"], {}), ("Nunn today, 1 thread", nn("ideas"), one)]
    t["lm"].append((f"the project's numpy model, {cores} threads", py("lm", model, ids, NEW, 0, "--project"), many))
    return t


def check(name, runs, tmp, model):
    """Stops unless every program gives the first one's answer."""
    if name.startswith("matmul"):
        for who, cmd, env in runs:
            run([*cmd, tmp / "c.safetensors"], env)
            out = run([PY, HERE / "check_product.py", cmd[-1], tmp / "c.safetensors"], {})[0]
            print(f"check {name}: {who}: {out.strip()}", flush=True)
        return
    if name == "lm":
        eight = fields(run([PY, HERE / "lm.py", model, tmp / "ids.txt", NEW, 8], {})[0])["ids"]
    outs = [(who, run(cmd, env)[0]) for who, cmd, env in runs]
    first = outs[0][1]
    for who, out in outs:
        note = "the same"
        if name == "lm":
            got, f32 = fields(out)["ids"], fields(first)["ids"]
            ok = got == (eight if "8-bit" in who else f32) and len(got) == NEW
            if "8-bit" in who:
                same = next((i for i, (a, b) in enumerate(zip(got, f32)) if a != b), NEW)
                note = f"numpy's with the same 8-bit weights; the f32 model's for the first {same} of {NEW}"
            else:
                note = f"{len(set(got))} different tokens of {len(got)}, the same as numpy's"
        elif name in ("nbody", "scalar"):
            ok, note = close(out, first, 1e-9), "within 1e-9"
        else:
            ok = out == first
        if not ok:
            sys.exit(f"{name}: {who} answers differently:\n{out[:800]}\nthan {runs[0][0]}:\n{first[:800]}")
        print(f"check {name}: {who}: {note}", flush=True)


def machine():
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
    mem = int(open("/proc/meminfo").readline().split()[1]) / 1024 ** 2
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=ROOT, env=CLEAN).stdout.strip()
    blas = "import numpy as n, sys; sys.path.insert(0, ''); " \
           "c = n.show_config('dicts')['Build Dependencies']['blas']; print('numpy', n.__version__, c['name'], c['version'], end=' ')\n" \
           "try:\n import threadpoolctl as t; n.ones((9, 9)) @ n.ones((9, 9)); print([(i.get('architecture'), i['num_threads']) for i in t.threadpool_info()])\n" \
           "except ImportError: print()"
    return {"date": time.strftime("%Y-%m-%d %H:%M %Z"),
            "commit": sh("git", "rev-parse", "--short", "HEAD") + (" (changed files)" if sh("git", "status", "--porcelain", "compiler", "aios") else ""),
            "processor": f"{cpu[0] if cpu else platform.machine()}, {os.cpu_count()} cores seen", "memory": f"{mem:.1f} GB",
            "system": platform.platform(), "python": f"{platform.python_version()} ({platform.python_compiler()}{', optimised build' if '--enable-optimizations' in (sysconfig.get_config_var('CONFIG_ARGS') or '') else ''})", "numpy": sh(PY, "-c", blas),
            "rust": sh("rustc", "--version"), "load before": os.getloadavg()[0]}


def memory(rs):
    """Median peak memory, in MB. A program smaller than this one shows as this one's size."""
    mb, floor = statistics.median(r["mb"] for r in rs), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return f"under {floor + 1:.0f}" if mb < floor + 1 else f"{mb:.0f}"


def show(name, rows):
    mid = statistics.median
    span = lambda xs, k=1, d=3: f"{mid(xs) * k:.{d}f} ({min(xs) * k:.{d}f}-{max(xs) * k:.{d}f})"
    out = [f"\n### {name}\n"]
    if name == "lm":
        out += ["| Program | Reading, tokens/s | Answering, tokens/s | First token, s | Start-up, s | Peak memory, MB |", "| --- | " + "--- | " * 5]
        for who, rs in rows.items():
            f = [r["fields"] for r in rs]
            n = len(open(TMP / "ids.txt").read().split())
            out.append(f"| {who} | {span([n / x['first'] for x in f], 1, 1)} | {span([(NEW - 1) / (x['all'] - x['first']) for x in f], 1, 2)} | "
                       f"{span([x['first'] for x in f])} | {span([r['wall'] - x['first'] - x['all'] for r, x in zip(rs, f)])} | {memory(rs)} |")
    elif name.startswith("matmul"):
        out += ["| Program | Seconds | GFLOP/s |", "| --- | --- | --- |"]
        for who, rs in rows.items():
            xs = [r["fields"]["seconds"] for r in rs]
            out.append(f"| {who} | {span(xs, 1, 4)} | {2 * int(name[6:]) ** 3 / mid(xs) / 1e9:.1f} |")
    else:
        ms = name == "hello"
        out += [f"| Program | {'Milliseconds' if ms else 'Seconds'} | Peak memory, MB |", "| --- | --- | --- |"]
        for who, rs in rows.items():
            out.append(f"| {who} | {span([r['wall'] for r in rs], 1000 if ms else 1, 2 if ms else 3)} | {memory(rs)} |")
    print("\n".join(out), flush=True)


def main():
    global TMP
    rounds, only = int(opt("--rounds", 5)), opt("--only", "")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = TMP = pathlib.Path(tmp)
        real = opt("--model", None)
        info = machine() | {"model": f"real: {pathlib.Path(real).name}" if real else "random weights in SmolLM2-135M-Instruct's shape"}
        for k, v in info.items():
            print(f"{k}: {v}")
        build(tmp)
        subprocess.run([PY, HERE / "inputs.py", tmp, *([pathlib.Path(real).resolve()] if real else [])], check=True, env=CLEAN)
        model = pathlib.Path(real).resolve() if real else tmp / "model"
        todo = {k: v for k, v in tests(tmp, model).items() if only in k}
        for name, runs in todo.items():
            if name != "ideas":      # (ideas.rs checks itself)
                check(name, runs, tmp, model)
        for who, cmd, env in todo.pop("ideas", []):
            print(f"\n{who}:\n{run(cmd, env)[0].strip()}", flush=True)
        results = {}
        for name, runs in todo.items():
            rows = results[name] = {who: [] for who, _, _ in runs}
            for _ in range(max(rounds, HELLO_RUNS) if name == "hello" else rounds):
                for who, cmd, env in runs:
                    out, wall, mb = run(cmd, env)
                    got = fields(out) if name == "lm" or name.startswith("matmul") else {}
                    got.pop("ids", None)
                    rows[who].append({"wall": wall, "mb": mb, "fields": got})
            show(name, rows)
        if opt("--out", None):
            pathlib.Path(opt("--out", None)).write_text(json.dumps({"machine": info, "results": results}, indent=1))


if __name__ == "__main__":
    main()
