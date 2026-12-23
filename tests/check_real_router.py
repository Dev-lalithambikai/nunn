#!/usr/bin/env python3
"""The model router's bar on a real model pair (router.nn, decision 104; tracker row 47).
CI: SmolLM2-135M-Instruct (small) and SmolLM2-360M-Instruct (large).

Each question with a known answer is asked of both models in their chat form (a native
Nunn program, greedy, as the service asks): their answers, whether each holds the
expected word, the small model's sureness (llama.CONF, the mean probability of the
tokens it chose) and router.difficulty(). Then, for a range of bars, what the router
would give: how many questions the small model keeps (sure enough) and how many answers
come out right, beside always-small and always-large. Prints the bar that keeps the most
right answers while asking the large model least; informative, no pass or fail beyond
the program running.

    python3 tests/check_real_router.py SMALL-FOLDER LARGE-FOLDER
"""
import json, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
QUESTIONS = [
    ("What is the capital of France?", "paris"), ("What is the capital of Japan?", "tokyo"),
    ("What is the capital of Italy?", "rome"), ("What is the capital of Germany?", "berlin"),
    ("What is the capital of Australia?", "canberra"), ("What is the capital of Canada?", "ottawa"),
    ("At what temperature in Celsius does water boil at sea level?", "100"),
    ("At what temperature in Celsius does water freeze?", "0"),
    ("How many days are in a week?", "seven|7"), ("How many legs does a spider have?", "eight|8"),
    ("What is 7 times 8?", "56"), ("What is 12 plus 30?", "42"), ("What is 9 times 9?", "81"),
    ("What is 144 divided by 12?", "12"), ("Which planet is closest to the Sun?", "mercury"),
    ("Which planet is known as the Red Planet?", "mars"), ("What gas do plants take in from the air?", "carbon dioxide|co2"),
    ("Who wrote Romeo and Juliet?", "shakespeare"), ("What is the largest ocean on Earth?", "pacific"),
    ("What is the chemical symbol for gold?", "au"), ("How many continents are there?", "seven|7"),
    ("What is the square root of 64?", "eight|8"), ("What language is spoken in Brazil?", "portuguese"),
    ("Who painted the Mona Lisa?", "vinci"),
]
N = 24


def main():
    small, large = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("llama.nn", "checked.nn", "router.nn"):
            (tmp / f).write_text((ROOT / "aios" / "ai" / f).read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "lotus").mkdir()
        for f in (ROOT / "aios" / "lotus").glob("*.nn"):
            (tmp / "lotus" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        qs = "[" + ", ".join(json.dumps(q) for q, _ in QUESTIONS) + "]"
        (tmp / "route.nn").write_text(f"""import llama
import router
let qs = {qs}
for folder in ["{small}", "{large}"] {{
    llama.use(folder)
    for q in qs {{
        let a = llama.complete_turn(llama.chat_prompt("", q), {N})
        print(replace(replace(a, "\\n", " "), "\\t", " ") + "\\t" + text(llama.CONF[0]) + "\\t" + text(router.difficulty(q)))
    }}
}}
""", encoding="utf-8")
        subprocess.run([str(NUNNC), "build", str(tmp / "route.nn"), "-o", str(tmp / "route")], check=True)
        r = subprocess.run([str(tmp / "route")], capture_output=True, text=True, timeout=3600)
        if r.returncode:
            print(f"the Nunn program failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            sys.exit(1)
        rows = [(p[0], float(p[1]), int(p[2])) for p in (l.split("\t") for l in r.stdout.split("\n") if l)]
        n = len(QUESTIONS)
        right = lambda ans, want: any(w in ans.lower() for w in want.split("|"))
        s_ok = [right(rows[i][0], QUESTIONS[i][1]) for i in range(n)]
        l_ok = [right(rows[n + i][0], QUESTIONS[i][1]) for i in range(n)]
        for i, (q, _) in enumerate(QUESTIONS):
            print(f"     {q[:44]:44} small {'right' if s_ok[i] else 'wrong'} (sure {rows[i][1]:.2f}), "
                  f"large {'right' if l_ok[i] else 'wrong'}; difficulty {rows[i][2]}")
        print(f"info always the small model: {sum(s_ok)} of {n} right; always the large: {sum(l_ok)} of {n} right")
        best = None
        for bar in [x / 20 for x in range(0, 21)]:
            keep = [rows[i][1] >= bar for i in range(n)]
            ok = sum(s_ok[i] if keep[i] else l_ok[i] for i in range(n))
            asked = n - sum(keep)
            print(f"info bar {bar:.2f}: the large model asked {asked} of {n} times, {ok} of {n} right")
            if best is None or ok > best[1] or (ok == best[1] and asked < best[2]):
                best = (bar, ok, asked)
        print(f"info the best bar here: {best[0]:.2f} ({best[1]} of {n} right, the large model asked {best[2]} times); "
              "router.nn's default is 0.50")


if __name__ == "__main__":
    main()
