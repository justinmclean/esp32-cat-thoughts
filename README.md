# ESP32 Cat Thoughts

What your cat is really thinking, on the M5Stack CoreS3. Pick something you're doing, or press **Random**, and a small model on the chip writes what the cat thinks of it, word by word, with nothing off the chip. The button in the top bar picks the kind of cat: superior, kitten, anxious, drama queen or old.

![The list](docs/list.png) ![A reply](docs/reply.png)

[Try it in your browser](https://huggingface.co/spaces/jmclean/esp32-cat-thoughts-demo): the same model file and arithmetic, all five cats, and you can type your own line.

| You | Cat |
|---|---|
| I made a cup of tea. | **Superior:** Crude, servant. I will drink it slowly and pretend I was not sure it was a gift. |
| There's a mouse in the kitchen. | **Kitten:** A mouse! A tiny mouse! I will catch it! I will chase it. I am very fast. Mostly. |
| There's a mouse in the kitchen. | **Anxious:** A mouse. A tiny mouse with a tiny door. I am not scared. I will be very brave from under the bed until it is safe. |
| I'm going on holiday. | **Drama:** A holiday? Hm. I shall lie across the floor like a tragic heroine in a warm spot. Farewell, cruel world. |
| I bought a new couch. | **Old:** A new couch. I will sit in it and pretend I was never going to sleep on it. |

## The model

`firmware/model/model.bin` (3.2 MB, 4-bit weights) and its tokeniser `firmware/model/tokenizer.json`. The same files with a model card are on Hugging Face: [jmclean/esp32-cat-thoughts](https://huggingface.co/jmclean/esp32-cat-thoughts).

- 6 transformer layers, width 128, in the per-layer embedding layout from [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai): 6.2 million parameters, 2.5 million of them in the core.
- First trained on TinyStories for English (the same base as [esp32-clippy](https://github.com/justinmclean/esp32-clippy)), then fine-tuned on about 48,000 pairs written by Claude: a line a cat owner says, and what the cat thinks. About 25,000 are the superior cat, 8,500 the drama queen, and 5,000 each the kitten, the anxious cat and the old cat.
- One model does all five. Each pair is labelled with its kind of cat (`Cat (kitten):`), and the button changes that label in the prompt, so the five cost no more memory or time than one. Training them together also helps: the kitten wrote better replies trained with the others than in a model of its own, as what an event means is shared between them.
- A food-obsessed cat was tried and dropped: the model learns a voice that is a style, but not one that has to bring every event back to food.
- Replies are sampled at temperature 0.4. The sampler discourages repeats, nudges the reply towards the line's own words, and bans "page", a joke the model half learnt.
- On the CoreS3 it writes about 14 tokens a second: just over a second to read the line, then about 2 seconds a reply.

The inference code in `firmware/src` (`llm.h`, `llm_s3.h`, `llm_s3_dot.S`) is from [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit `074f6bd`.

## Run it

Needs [PlatformIO](https://platformio.org) and an M5Stack CoreS3 or CoreS3 SE. From `firmware/`:

```
pio run -t upload_model
```

```
pio run -t upload
```

Or put the model on the SD card as `/models/cat/model.bin`. With no model in flash or on the card, the app waits for one over USB and saves it to the card:

```
python tools/run_timing.py /dev/cu.usbmodem101 firmware/model/model.bin --load
```

Tap a line to get a reply, **Again** for another, **Back** for the list. The button between them, and the one next to **Random** in the list, moves to the next kind of cat; in a reply it answers the same line again as that cat. The choice is kept across restarts. Over serial at 115200: a number picks that line, `random` a random one, `list` goes back, `cat` the next kind of cat, `time` answers the first 14 lines and prints the speed, and `shot` sends the screen to `tools/screenshot.py`.

The 60 lines are `tools/lines.txt`. After changing them, or the model, run `tools/make_prompts.py` and upload the app again: it encodes each line for all five cats, and the app refuses a model whose first 64 KB don't match the checksum it records, so Clippy's model, which has the same shape, isn't used by mistake.

## In the browser

`space/` is the Hugging Face Space: `cat.js` runs `model.bin` with the board's arithmetic and sampler in JavaScript. To check it against the board's C code, token for token:

```
$ESP32AI/.venv/bin/python tools/make_space_check.py
```

```
node tools/space_check.js
```

## Train it

The scripts are in `training/`:

- `gen.py` writes the pairs with Claude (through the Claude Code command line, or the API). `PERSONA=kitten python3 gen.py cli 100 4` writes kitten pairs, and so on for `anxious`, `drama` and `old`; with no `PERSONA` it writes the superior cat. `gen.py text` gathers them all into `out/train.txt`, each labelled with its kind.
- `prepare.py` turns the pairs into token files for esp32-ai's trainer, with TinyStories' tokeniser.
- `train.sh` fine-tunes Clippy's TinyStories base on the pairs and exports into `firmware/model`.
- `chat_c.py` writes replies with the device's C code (`host/cat.c`, built with `cc -O2 -I../firmware/src -I$ESP32AI/runtime -o host/cat host/cat.c -lm` from `training/`). `-c old` picks the kind of cat.

## Licence

MIT (`LICENSE`). The inference code is from slvDev/esp32-ai, MIT (`LICENSE-esp32-ai`).
