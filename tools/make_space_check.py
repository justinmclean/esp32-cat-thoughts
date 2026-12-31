#!/usr/bin/env python3
"""Make the data tools/space_check.js compares the browser code (space/cat.js) with.

    $ESP32AI/.venv/bin/python tools/make_space_check.py
    node tools/space_check.js

tools/space_test/encode.txt: text and the token ids the tokenizers library gives it (every line in
tools/lines.txt, 2,000 lines from the training data and some awkward strings, each also in the
prompt layout). space/check.txt (which the page's ?check also reads): seed, line, kind of cat, and
the reply's token ids from tools/space_check (the board's code), for the first 40 lines of
tools/lines.txt, taking the five cats in turn. Builds tools/space_check first.
"""
import json
import random
import re
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "tools/space_test"
HERE.mkdir(exist_ok=True)
tok = Tokenizer.from_file(str(ROOT / "space/tokenizer.json"))
CATS = ["superior", "kitten", "anxious", "drama", "old"]
AVOID = [" page", " Page", " pages"]                   # as tools/make_prompts.py
STOP = set("""i im i'm a an the to my me you your is it its it's and or of in on at for with
this that be am are was just can can't cant do don't why what how again please help
won't wont will so like""".split())
MAX_BOOST = 16
lines = [l.rstrip("\n") for l in open(ROOT / "tools/lines.txt") if l.strip()]
train = [l[len("Plain: "):].rstrip("\n") for l in open(ROOT / "training/out/train.txt") if l.startswith("Plain: ")]
random.Random(0).shuffle(train)
odd = ["", " ", "  two  spaces ", "tabs\tand\nnewlines\n", "it's I'll we've they're I'd you'm",
       "naïve café – “quotes” — and ‘more’", "emoji 🎉🐍 and 中文", "123 4567 3.14 1,000,000",
       "ALL CAPS!!! ???", "x" * 300, "don't  stop", "Hello,world.How are you?"]
with open(HERE / "encode.txt", "w") as f:
    for i, t in enumerate(lines + train[:2000] + odd):
        f.write(json.dumps([t, tok.encode(t).ids]) + "\n")
        p = f"Plain: {t}\nCat ({CATS[i % len(CATS)]}):"
        f.write(json.dumps([p, tok.encode(p).ids]) + "\n")

subprocess.run(["cc", "-O2", "-ffp-contract=off", "-include", str(ROOT / "tools/space_check_math.h"),
                f"-I{ROOT / 'firmware/src'}", "-o", str(ROOT / "tools/space_check"),
                str(ROOT / "tools/space_check.c"), "-lm"], check=True)


def seqs(line):
    """What the page sends for a line: the phrases to avoid, then '+' and each own word's first token."""
    low = line.lower()
    out = [" ".join(map(str, tok.encode(w).ids)) for w in AVOID if w.strip().lower() not in low]
    own = sorted({w for w in re.findall(r"[a-z]+", low) if w not in STOP and len(w) > 2})
    boost = [tok.encode(v).ids[0] for w in own for v in (" " + w, " " + w.capitalize())][:MAX_BOOST]
    return out + [f"+{b}" for b in boost]


check = [(l, CATS[i % len(CATS)]) for i, l in enumerate(lines[:40])]
inp = ""
for i, (l, cat) in enumerate(check):
    p = " ".join(map(str, tok.encode(f"Plain: {l}\nCat ({cat}):").ids))
    inp += f"{i + 1} {p}|" + ";".join(seqs(l)) + "\n"
out = subprocess.run([str(ROOT / "tools/space_check"), str(ROOT / "firmware/model/model.bin")],
                     input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
with open(ROOT / "space/check.txt", "w") as f:
    for i, ((l, cat), o) in enumerate(zip(check, out)):
        f.write(json.dumps([i + 1, l, cat, [int(x) for x in o.split()]]) + "\n")
print(f"{len(lines) + 2000 + len(odd)} texts, {len(check)} replies")
