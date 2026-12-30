#!/usr/bin/env python3
"""Generate cat thoughts training pairs with Claude, TinyStories style.

Each request asks for a set of pairs on one topic from a cat's life: a plain sentence a
cat owner says, and what the cat secretly thinks about it. Topic and seed vary per request
so the set doesn't repeat itself.

Through the Claude Code CLI and your Claude plan, no API key (J requests at once):

    python3 gen.py cli 2 [J]                       # requests 0-1, saved to out/cli.jsonl
    python3 gen.py cli 400 4 --start 2             # the next 400, four at a time
    python3 gen.py text                            # out/*.jsonl -> out/train.txt

Another personality: PERSONA=kitten python3 gen.py cli 100 4, saved to out/kitten.jsonl.
The default, the superior cat, goes to out/cli.jsonl.

Or through the API: uv run --with anthropic gen.py test|batch|fetch, as in esp32-clippy.

Pairs go to out/<run>.jsonl, one {"user", "reply", "topic"} per line.
"""
import json
import re
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "claude-opus-5-6"
NAME = "Cat"          # the speaker label in the training text
PER_REQUEST = 50
OUT = Path(__file__).parent / "out"

TOPICS = [
    "feeding the cat",
    "being late with breakfast",
    "the empty food bowl",
    "a new brand of cat food",
    "cleaning the litter tray",
    "a trip to the vet",
    "the cat carrier",
    "giving a tablet",
    "cutting claws",
    "a bath",
    "brushing the cat",
    "a flea treatment",
    "a new cat bed",
    "a cardboard box",
    "a new toy",
    "a laser pointer",
    "a feather wand",
    "catnip",
    "a scratching post",
    "the sofa",
    "closing a door",
    "opening a door",
    "the bedroom at night",
    "waking up early",
    "a lie-in",
    "working from home",
    "a video call",
    "the laptop keyboard",
    "going on holiday",
    "a cat sitter",
    "coming home late",
    "a new baby",
    "visitors",
    "a new dog",
    "another cat",
    "a bird outside the window",
    "a spider",
    "a fly",
    "rain",
    "a thunderstorm",
    "a sunny windowsill",
    "a cold morning",
    "a heater",
    "the vacuum cleaner",
    "moving furniture",
    "moving house",
    "a Christmas tree",
    "a birthday party",
    "a delivery driver",
    "the washing machine",
    "a pile of laundry",
    "a glass of water on the table",
    "knocking things off the table",
    "dinner on the plate",
    "a tin of tuna",
    "a cucumber",
    "the fridge door",
    "a running tap",
    "a bath full of water",
    "a mirror",
    "a cat flap",
    "being picked up",
    "a belly rub",
    "a collar with a bell",
    "a harness and lead",
    "a photo",
    "a cat video",
    "singing to the cat",
    "talking to the cat",
    "ignoring the cat",
    "a new haircut",
    "new shoes",
    "a suitcase",
    "houseplants",
    "the garden",
    "a neighbour's cat",
    "the car",
    "the doorbell",
    "a game on the phone",
    "reading a book",
    "knitting",
    "a puzzle",
    "the stairs",
    "the top of the wardrobe",
    "a sunny patch on the floor",
    "a nap",
    "midnight zoomies",
    "a hairball",
    "a gift of a dead mouse",
    "the morning alarm",
    "a diet for the cat",
    "weighing the cat",
    "a new sofa",
    "a cushion",
    "a paper bag",
    "a printer",
    "a fish tank",
    "a hamster",
    "the kitchen bench",
    "a shopping bag",
]

# Other personalities: what replaces the superior cat's description in SYSTEM. Food was
# tried and dropped: a small model learns a voice that is a style, not one that has to
# connect every event to something (food); its pairs stay in out/food.jsonl, unused.
PERSONAS = {
    "kitten": "a young kitten. Everything is new, thrilling and worth pouncing on. Short excited "
              "bursts, sudden changes of mind, boundless energy, easily distracted, amazed by "
              "ordinary things, adores the human it calls its big friend. It does not keep "
              "grievances or call anyone the servant.",
    "anxious": "a nervous, anxious cat. Everything is a possible threat, every change is the end "
               "of the world, and hiding is always the plan: under the bed, behind the sofa, "
               "inside a box. It overthinks, expects the worst, is relieved when it is fine, and "
               "leans on the human for safety. It does not call anyone the servant.",
    "drama": "a drama queen. Every small thing is a tragedy worthy of the stage: betrayal, "
             "heartbreak, farewells, dying declarations, swooning onto the floor, demanding the "
             "world be told. Theatrical and over the top, but it recovers instantly once it gets "
             "attention. It has catchphrases it comes back to often, in about half the thoughts: "
             "\"Tell the world...\", \"I shall perish.\", \"Farewell, cruel world.\", and "
             "swooning onto the floor. It does not call anyone the servant.",
    "old": "an old cat, many years past its prime. Slow, sleepy, achy joints, a bit deaf, "
           "remembers the old days and everything that was better then. Nothing surprises it any "
           "more, it has seen it all before, and any event is a reason for a nap. It has "
           "catchphrases it comes back to, in about one thought in five: \"In my day...\", "
           "\"Back when I was a kitten...\", \"My knees.\", \"Wake me when it is over.\". "
           "It does not call anyone the servant.",
}

SYSTEM = """You write training data for a tiny language model that says what a pet \
cat is secretly thinking. The plain sentence is something short and ordinary its owner \
says or does. The cat's thought is about the same event, from the cat's point of view: \
aloof, dramatic, entitled, plotting, judging the human it calls the servant or the staff, \
easily offended, secretly fond but never admitting it, keeping a record of grievances. \
Vary the style: complaints, schemes, royal decrees, reviews of the service, sudden \
naps, deep suspicion. It must stay recognisably the same event, so the joke lands. \
Funny but harmless: no swearing, cruelty, real people, brands or famous cats. Plain ASCII."""

PERSONA = __import__("os").environ.get("PERSONA", "")
if PERSONA:
    SYSTEM = SYSTEM.split(" from the cat's point of view: ")[0] + (
        f" from the cat's point of view. This cat is {PERSONAS[PERSONA]} Vary the style and the "
        "joke from pair to pair. It must stay recognisably the same event, so the joke lands. "
        "Funny but harmless: no swearing, cruelty, real people, brands or famous cats. Plain ASCII.")

PROMPT = """Write {n} different pairs about {topic}.

Each pair is one short plain sentence a cat owner might say (at most 12 words, varied: \
what they did, what they are about to do, what they say to the cat), then the cat's \
thought. Thoughts are one or two sentences, at most 35 words. Make each pair different \
from the others in situation, opener and joke. Variation seed: {seed}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "exchanges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"user": {"type": "string"}, "reply": {"type": "string"}},
                "required": ["user", "reply"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["exchanges"],
    "additionalProperties": False,
}


def params(i):
    rng = random.Random(f"{PERSONA}{i}" if PERSONA else i)
    topic = rng.choice(TOPICS)
    p = dict(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(
            n=PER_REQUEST, topic=topic, name=NAME, seed=rng.randrange(10**6))}],
    )
    return topic, p


def exchanges(msg, topic):
    if msg.stop_reason != "end_turn":
        print(f"skipped ({msg.stop_reason})", file=sys.stderr)
        return []
    text = next(b.text for b in reversed(msg.content) if b.type == "text")
    return [dict(e, topic=topic) for e in json.loads(text)["exchanges"]]


def save(rows, name):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def usage_line(u_in, u_out):
    return f"{u_in:,} input and {u_out:,} output tokens"


def cli_one(i):
    topic, p = params(i)
    cmd = ["claude", "-p", p["messages"][0]["content"],
           "--system-prompt", SYSTEM,
           "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA),
           "--tools", "",
           "--effort", "low",
           "--no-session-persistence"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        out = json.loads(r.stdout)
        data = out.get("structured_output")
        if data is None:
            data = json.loads(out["result"])
        return topic, [dict(e, topic=topic) for e in data["exchanges"]], out.get("total_cost_usd")
    except Exception as e:  # one bad reply shouldn't stop the run
        print(f"request {i} ({topic}) failed: {e!r}", file=sys.stderr)
        return topic, [], None


def cli(n, jobs=1, start=0):
    rows = 0
    spent = 0.0
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        for k, (topic, got, cost) in enumerate(ex.map(cli_one, range(start, start + n)), 1):
            save(got, PERSONA or "cli")
            rows += len(got)
            spent += cost or 0
            if n <= 4:
                for e in got:
                    print(f"Plain: {e['user']}\n{NAME}: {e['reply']}\n")
            print(f"[{k}/{n}] {topic}: {len(got)} exchanges, "
                  f"{time.time() - t0:.0f} s so far, {rows} in all, ${spent:.2f} API-equivalent", flush=True)


def test(n):
    import anthropic
    client = anthropic.Anthropic()
    u_in = u_out = 0
    rows = []
    for i in range(n):
        topic, p = params(i)
        msg = client.messages.create(**p)
        u_in += msg.usage.input_tokens
        u_out += msg.usage.output_tokens
        got = exchanges(msg, topic)
        rows += got
        print(f"--- {topic}: {len(got)}")
        for e in got:
            print(f"Plain: {e['user']}\n{NAME}: {e['reply']}\n")
    save(rows, "test")
    print(f"{len(rows)} exchanges from {n} requests, {usage_line(u_in, u_out)}")


def batch(n, start=1000):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    reqs = []
    for i in range(start, start + n):
        topic, p = params(i)
        reqs.append(Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**p)))
    b = client.messages.batches.create(requests=reqs)
    print(f"batch {b.id}: {n} requests, {b.processing_status}")


def fetch(batch_id):
    import anthropic
    client = anthropic.Anthropic()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        print(f"{b.processing_status}, {b.request_counts.processing} still processing")
        time.sleep(60)
    u_in = u_out = 0
    rows = []
    for r in client.messages.batches.results(batch_id):
        if r.result.type != "succeeded":
            print(f"{r.custom_id}: {r.result.type}", file=sys.stderr)
            continue
        msg = r.result.message
        u_in += msg.usage.input_tokens
        u_out += msg.usage.output_tokens
        topic, _ = params(int(r.custom_id[1:]))
        rows += exchanges(msg, topic)
    save(rows, batch_id)
    print(f"{len(rows)} exchanges, {usage_line(u_in, u_out)}")


# Names Claude sometimes uses anyway. A pair that mentions one is left out.
BRANDS = re.compile(r"\b(youtube|linkedin|facebook|instagram|tiktok|twitter|google|iphone|microsoft|"
                    r"amazon|netflix|spotify|uber|zoom|excel|powerpoint|gmail|ikea|tesla|"
                    r"starbucks|mcdonald|duolingo|etsy|ebay|airbnb|peloton|fitbit|chatgpt|openai|whatsapp)s?\b",
                    re.IGNORECASE)


def text():
    seen = set()
    out = []
    dropped = 0
    tagged = any((OUT / f"{p}.jsonl").exists() for p in PERSONAS)
    for f in sorted(OUT.glob("*.jsonl")):
        if f.stem not in ("cli", *PERSONAS):
            continue
        # With other personalities, each line names its own: Cat (kitten), Cat (superior).
        label = f"{NAME} ({'superior' if f.stem == 'cli' else f.stem})" if tagged else NAME
        for line in open(f):
            e = json.loads(line)
            key = e["reply"].strip().lower()
            if key in seen:
                continue
            if BRANDS.search(e["user"] + " " + e["reply"]):
                dropped += 1
                continue
            seen.add(key)
            out.append(f"Plain: {e['user'].strip()}\n{label}: {e['reply'].strip()}\n<|endoftext|>\n")
    (OUT / "train.txt").write_text("".join(out))
    print(f"{len(out)} unique pairs in {OUT / 'train.txt'}, {dropped} left out for naming a brand")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "test":
        test(int(arg or 2))
    elif cmd == "batch":
        batch(int(arg))
    elif cmd == "fetch":
        fetch(arg)
    elif cmd == "cli":
        start = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 0
        jobs = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "--start" else 1
        cli(int(arg), jobs, start)
    elif cmd == "text":
        text()
    else:
        sys.exit(__doc__)
