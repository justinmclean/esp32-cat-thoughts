#!/usr/bin/env python3
"""Ask the exported 4-bit model (model/model.bin) for replies through host/jargon, the
device's inference code. Encodes each line with model/tokenizer.json.

    $ESP32AI/.venv/bin/python chat_c.py ["a line" ...]  [-t 0.4] [-s 1] [-n 1] [-m model] [-c kitten]
        [-rp 1.5] [-wp 20] [-op 2] [-v]

-n N writes N replies per line and keeps the best by score() (1: no picking);
-v prints all N with their scores. -rp takes this much off the logit of a token that would
repeat a two-token run; -wp off the words in AVOID, unless the line itself uses them; -op off the previous reply's
first token, as this reply's first token.
"""
import re
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).parent
NEW = [   # lines that are not in the training data
    "I'm leaving at five today.",
    "I spilled coffee on my keyboard.",
    "I fell asleep in the meeting.",
    "My cat sat on my laptop.",
    "I ate the last biscuit.",
    "I parked badly.",
    "I bought a plant.",
    "The printer jammed again.",
]
STOP = set("""i im i'm a an the to my me you your is it its it's and or of in on at for with
this that be am are was just can can't cant do don't why what how again please help
won't wont will so like""".split())
CRUTCHES = []                                          # the model's fallbacks, if it has any
AVOID = [" page", " Page", " pages"]                   # as tools/make_prompts.py


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def stem(w):
    return w[:5]


def score(line, reply):
    """Higher is better: reuses the line's words, avoids fallbacks the line didn't ask
    for, doesn't repeat itself, and ends cleanly."""
    lw = {stem(w) for w in words(line) if w not in STOP and len(w) > 2}
    rw = words(reply)
    s = 2.0 * len(lw & {stem(w) for w in rw})
    low = reply.lower()
    s -= sum(2.0 for c in CRUTCHES if c in low and c not in line.lower())
    tri = [tuple(rw[i:i + 3]) for i in range(len(rw) - 2)]
    s -= 1.5 * (len(tri) - len(set(tri)))                  # repeated phrases
    big = [w for w in rw if len(w) > 3]
    s -= 0.5 * (len(big) - len(set(big)))                  # repeated words
    if not reply.rstrip().endswith((".", "!", "?")):
        s -= 1.0                                           # cut off or trailing
    return s


args = sys.argv[1:]
opt = {"-t": "0.4", "-s": "1", "-n": "1", "-m": "../firmware/model", "-rp": "1.5", "-wp": "20", "-op": "2", "-b": "0", "-c": ""}
for k in opt:
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
verbose = "-v" in args
if verbose:
    args.remove("-v")
n = int(opt["-n"])
lines = args or NEW
LABEL = f"Cat ({opt['-c']})" if opt["-c"] else "Cat"     # -c kitten: a model with personality tags
tok = Tokenizer.from_file(str(HERE / opt["-m"] / "tokenizer.json"))


def prompt(l):
    p = " ".join(map(str, tok.encode(f"Plain: {l}\n{LABEL}:").ids))
    seqs = [" ".join(map(str, tok.encode(w).ids)) for w in AVOID]
    own = {w for w in re.findall(r"[a-z]+", l.lower()) if w not in STOP and len(w) > 2}
    seqs += ["+" + str(tok.encode(v).ids[0]) for w in sorted(own) for v in (" " + w, " " + w.capitalize())]
    if seqs:
        p += "|" + ";".join(seqs)
    return p + "\n"


ids = "".join(prompt(l) * n for l in lines)
out = subprocess.run([str(HERE / "host" / "cat"), str(HERE / opt["-m"] / "model.bin"), opt["-t"], opt["-s"],
                      opt["-rp"], opt["-wp"], opt["-op"], opt["-b"]],
                     input=ids, capture_output=True, text=True, check=True).stdout.splitlines()
for k, l in enumerate(lines):
    cands = sorted(((score(l, r), r.strip()) for r in out[k * n:(k + 1) * n]), key=lambda x: -x[0])
    print(f"Plain: {l}\n{LABEL}: {cands[0][1]}")
    if verbose:
        for sc, r in cands:
            print(f"   {sc:+.1f}  {r}")
    print()
