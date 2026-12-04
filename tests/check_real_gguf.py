#!/usr/bin/env python3
"""aios/ai/llama.nn on a real published GGUF file (llama.cpp's format, K-quants and all),
against the same model's Hugging Face folder.

    python3 tests/check_real_gguf.py <model.gguf> <model folder>

A Nunn program built natively loads both (llama.load_gguf and llama.load) and, for each
prompt, prints the token ids and the best next token of each. The token ids must be
equal (the tokenizer comes from the GGUF metadata), and the best next token must agree
on most prompts (a quantized model may differ where two tokens are close). CI downloads
SmolLM2-135M-Instruct in Q4_K_M and runs this (.github/workflows/native.yml); the
sandbox the project is developed in cannot download models.
"""
import json, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUNNC = ROOT / "compiler" / "target" / "release" / "nunnc"
PROMPTS = ["The capital of France is", "Water boils at", "def fibonacci(n):",
           "Once upon a time, there was a little", "The largest planet in the solar system is",
           "1, 2, 3, 4,"]


def main():
    gguf, folder = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "llama.nn").write_text((ROOT / "aios" / "ai" / "llama.nn").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "checked.nn").write_text((ROOT / "aios" / "ai" / "checked.nn").read_text(encoding="utf-8"), encoding="utf-8")
        lines = ["import llama",
                 f"let g = llama.load_gguf({json.dumps(str(pathlib.Path(gguf).resolve()))}, 0)",
                 f"let m = llama.load({json.dumps(str(pathlib.Path(folder).resolve()))})",
                 f"let t = llama.tokenizer({json.dumps(str(pathlib.Path(folder).resolve()))})"]
        for p in PROMPTS:
            lit = json.dumps(p)
            lines += [f"print(llama.encode(g[1], {lit}) == llama.encode(t, {lit}))",
                      f"print(argmax(llama.next_scores(g[0], llama.encode(g[1], {lit}))), "
                      f"argmax(llama.next_scores(m, llama.encode(t, {lit}))))"]
        lines.append('llama.use_bits(' + json.dumps(str(pathlib.Path(gguf).resolve())) + ', 0)')
        lines.append('print(llama.complete_turn(llama.chatml("You are a helpful assistant.", "What is the capital of France?"), 20))')
        prog = tmp / "check.nn"
        prog.write_text("\n".join(lines) + "\n", encoding="utf-8")
        exe = tmp / "check"
        subprocess.run([str(NUNNC), "build", str(prog), "-o", str(exe)], check=True)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=3000)
    out = (r.stdout + r.stderr).splitlines()
    print("\n".join(out))
    if len(out) < 2 * len(PROMPTS):
        sys.exit("the Nunn program failed")
    same_ids = all(out[2 * i] == "true" for i in range(len(PROMPTS)))
    agree = sum(len(set(out[2 * i + 1].split())) == 1 for i in range(len(PROMPTS)))
    print(f"token ids the same: {same_ids}; best next token agrees on {agree} of {len(PROMPTS)} prompts")
    sys.exit(0 if same_ids and agree >= len(PROMPTS) - 2 else 1)


if __name__ == "__main__":
    main()
