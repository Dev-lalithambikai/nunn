#!/usr/bin/env python3
"""Attack lab: tool calls from the model (aios/ai/agent.nn, decision 119) are untrusted
text, and from_json() stops the program on text that is not JSON, so agent.json_ok()
must accept only what from_json() reads: otherwise a model (or a prompt injection that
steers it) could stop the AI service with one malformed <tool_call>.

Random tool calls are mutated (characters dropped, doubled, swapped, replaced by JSON's
special characters, escapes, control characters, surrogates, deep nesting, numbers
outside JSON's grammar) and each goes through agent.json_ok() and, where it says yes,
agent.call_line() (which calls from_json). Checked:
  - the program never stops, in the interpreter and in nunnc run, which agree;
  - json_ok() never says yes to text Python's json module refuses (it may refuse more:
    surrogate escapes, nesting past 16).

    python3 tests/attack/fuzz_toolcall.py [--cases N]
"""
import json, pathlib, random, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"


def base(rng):
    name = rng.choice(["read", "list", "write", "send", "recall", "note", "answer", "format_disk", "READ"])
    args = rng.choice([{"path": "d/docs/a.txt"}, {"path": "d/work/x.txt", "text": "héllo \"quoted\" \\ end"},
                       {"request": "to example.com: 3 lines"}, {"kind": "fact", "subject": "s", "what": "w"},
                       {"question": "when?", "n": [1, 2.5, -3e-2, True, None]}, {}])
    return json.dumps({"name": name, "arguments": args}, ensure_ascii=rng.random() < 0.5)


def mutate(rng, t):
    for _ in range(rng.randint(0, 4)):
        if not t:
            break
        i = rng.randrange(len(t))
        k = rng.random()
        if k < 0.2:
            t = t[:i] + t[i + 1:]
        elif k < 0.35:
            t = t[:i] + t[i] + t[i:]
        elif k < 0.6:
            t = t[:i] + rng.choice('{}[]",:\\ 0-.eE+tfn') + t[i:]
        elif k < 0.7:
            t = t[:i] + rng.choice(["\\u", "\\ud800", "\\udc00", "\\ud83d\\ude00", "\\x", "\\u00e9", "\\q"]) + t[i:]
        elif k < 0.8:
            t = t[:i] + rng.choice(["\t", "\n", "\x00", "\x1f", "\x7f", "é", "😀"]) + t[i:]
        elif k < 0.9:
            t = t[:i] + rng.choice(["01", "1.", ".5", "-", "1e", "1e+", "NaN", "Infinity", "1e999", "-0.0e-0"]) + t[i:]
        else:
            d = rng.randint(14, 20)
            t = t[:i] + "[" * d + "1" + "]" * d + t[i:]
    return t


def python_reads(t):
    try:
        v = json.loads(t)
    except ValueError:
        return False
    def ok(x):   # the interpreter's from_json refuses lone surrogates as well
        if isinstance(x, str):
            return not any(0xD800 <= ord(c) <= 0xDFFF for c in x)
        if isinstance(x, list):
            return all(ok(y) for y in x)
        if isinstance(x, dict):
            return all(ok(k) and ok(y) for k, y in x.items())
        return True
    return ok(v)


def main():
    n = int(sys.argv[sys.argv.index("--cases") + 1]) if "--cases" in sys.argv else 400
    rng = random.Random(118)
    cases = [mutate(rng, base(rng)) for _ in range(n)] + ["", "{", "[" * 40 + "]" * 40, '"\\ud800"', "1e999", "{\"a\":1}x"]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "cases.txt").write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
        prog = tmp / "fuzz_toolcall.nn"
        prog.write_text("import agent\n"
                        f'for l in lines(read("{tmp / "cases.txt"}")) {{\n'
                        "    let t = from_json(l)\n"
                        "    let ok = agent.json_ok(t)\n"
                        '    var line = "-"\n'
                        '    if ok { line = agent.call_line("<tool_call>" + t + "</tool_call>") }\n'
                        "    print(ok, line)\n"
                        "}\n", encoding="utf-8")
        for f in ("agent.nn", "memory.nn", "savers.nn", "bert.nn", "bert_unicode.nn", "checked.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "lotus").mkdir()
        for f in (ROOT / "aios" / "lotus").glob("*.nn"):
            (tmp / "lotus" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        outs = {}
        for k, cmd in {"interpreter": [sys.executable, str(ROOT / "interpreter" / "nunn.py"), str(prog)],
                       "nunnc run": [str(NUNNC), "run", str(prog)]}.items():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                print(f"FOUND: {k} stopped:\n{r.stderr[-1500:]}")
                sys.exit(1)
            outs[k] = r.stdout
        if outs["nunnc run"] != outs["interpreter"]:
            print("FOUND: nunnc run and the interpreter disagree")
            bad += 1
        got = outs["interpreter"].splitlines()
        yes = 0
        for c, g in zip(cases, got):
            ok = g.startswith("true")
            yes += ok
            if ok and not python_reads(c):
                bad += 1
                print(f"FOUND: json_ok() accepts {c!r}, which is not JSON")
        if len(got) != len(cases):
            print("FOUND: the program printed", len(got), "lines for", len(cases), "cases")
            bad += 1
    print(f"tool calls: {len(cases)} mutated cases ({yes} JSON), 2 ways of running Nunn: {bad} findings")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
