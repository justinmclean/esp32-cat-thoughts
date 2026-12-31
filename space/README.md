---
title: ESP32 Cat Thoughts
emoji: 🐱
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
license: mit
models:
- jmclean/esp32-cat-thoughts
short_description: What your cat is really thinking, from an ESP32 model
---

Try [ESP32 Cat Thoughts](https://huggingface.co/jmclean/esp32-cat-thoughts) in your browser: pick the kind of cat, then a line, type your own, or press Random. The page runs the board's own `model.bin` with the board's 4-bit arithmetic and sampler, in JavaScript (`cat.js`). Tick "At the board's speed" to see it at an M5Stack CoreS3's pace.

The code for the board is at [justinmclean/esp32-cat-thoughts](https://github.com/justinmclean/esp32-cat-thoughts). Add `?check` to the page's address to compare 40 replies with the C code's, token for token.
