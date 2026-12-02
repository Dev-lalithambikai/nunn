#!/usr/bin/env python3
"""Writes aios/ai/bert_unicode.nn: the Unicode facts the BERT tokenizer (aios/ai/bert.nn)
needs and Nunn's built-ins do not give, from Python's unicodedata (the same tables the
reference tokenizer in tests/compare_bert.py uses):

  - punctuation: non-ASCII characters of category P* (BERT splits words at them)
  - control: categories Cc and Cf (BERT removes them), except tab, newline, return
  - space: category Zs, plus tab, newline and return; also Zl and Zp, at which words
    are split too
  - mn: category Mn (non-spacing marks, removed when accents are stripped)
  - nfd: for characters below U+2000 whose canonical decomposition (NFD) without its
    Mn marks differs from the character, what remains ("é" -> "e"). Hangul syllables and
    characters from U+2000 on are not decomposed (a documented limit).

    python3 tools/gen_bert_unicode.py
"""
import pathlib, sys, unicodedata as ud

ROOT = pathlib.Path(__file__).resolve().parent.parent


def ranges(pred):
    out, start = [], None
    for c in range(sys.maxunicode + 2):
        p = c <= sys.maxunicode and pred(c)
        if p and start is None:
            start = c
        if not p and start is not None:
            out.append(f"{start:x}" if start == c - 1 else f"{start:x}-{c - 1:x}")
            start = None
    return out


def cat(c):
    return ud.category(chr(c))


def nfd_pairs():
    out = []
    for c in range(0x2000):
        ch = chr(c)
        d = "".join(x for x in ud.normalize("NFD", ch) if ud.category(x) != "Mn")
        if d != ch:
            out.append(f"{c:x}:" + ".".join(f"{ord(x):x}" for x in d))
    return out


def lines(name, items, per=12):
    rows = [" ".join(items[i:i + per]) for i in range(0, len(items), per)]
    body = ",\n".join(f'        "{r}"' for r in rows)
    return f"fn {name}() -> text {{\n    return join([\n{body}\n    ], \" \")\n}}\n"


def main():
    tables = {
        "punctuation": ranges(lambda c: c > 127 and cat(c).startswith("P")),
        "control": ranges(lambda c: cat(c) in ("Cc", "Cf") and chr(c) not in "\t\n\r"),
        "space": ranges(lambda c: cat(c) in ("Zs", "Zl", "Zp") or chr(c) in "\t\n\r"),
        "mn": ranges(lambda c: cat(c) == "Mn"),
        "nfd": nfd_pairs(),
    }
    out = ["// aios/ai/bert_unicode.nn - written by tools/gen_bert_unicode.py from Python's",
           f"// unicodedata (Unicode {ud.unidata_version}); do not edit by hand.",
           "// Ranges of character codes in hex (\"a1-a7 ab ...\"); nfd() maps a code to the",
           "// codes left after decomposing it and dropping its Mn marks (\"e9:65\").", ""]
    for name, items in tables.items():
        out.append(lines(name, items))
    path = ROOT / "aios" / "ai" / "bert_unicode.nn"
    path.write_text("\n".join(out), encoding="utf-8")
    print(path, {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
