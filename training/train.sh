#!/bin/sh
# Train ESP32 Cat Thoughts with esp32-ai's trainer (https://github.com/justinmclean/esp32-ai),
# on esp32-clippy's TinyStories base, then export it into firmware/model. Needs $ESP32AI (an
# esp32-ai checkout with its .venv), Clippy's base in $ESP32AI/runs/ple-clippy-base25-s0.pt, and
# the pairs prepared by prepare.py in $ESP32AI/data/cat-ts/vocab-4096 with TinyStories' tokeniser:
#
#   python3 training/gen.py text
#   $ESP32AI/.venv/bin/python training/prepare.py training/out/train.txt $ESP32AI/data/cat-ts \
#       --tokenizer $ESP32AI/data/tinystories/vocab-4096/tokenizer.json
#   training/train.sh
set -e
: "${ESP32AI:?set ESP32AI to an esp32-ai checkout}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY="$ESP32AI/.venv/bin/python"
cd "$ESP32AI"
COMMON="--arm ple --vocab 4096 --d-model 128 --n-layers 6 --n-heads 4 --ple-dim 128 \
    --target-core 2500000 --seq-len 256"

# The cat: the pairs for all five kinds, 3,000 steps on Clippy's English base, the last 300
# quantisation-aware (about 9 minutes on an M3 MacBook)
ESP32AI_DATA=data/cat-ts ESP32AI_ALIGN_EOT=0 ESP32AI_QAT_STEPS=300 \
ESP32AI_INIT=runs/ple-clippy-base25-s0.pt PYTHONPATH=src $PY research/tinystories/train.py $COMMON \
    --batch-size 16 --steps 3000 --lr 3e-4 --warmup 100 --eval-every 250 --tag cat-ft25

# Export to the device format. export.py writes artifacts/tinystories, so keep a copy of
# whatever is there and put it back afterwards.
[ -d artifacts/tinystories ] && mv artifacts/tinystories artifacts/tinystories.keep
PYTHONPATH=src $PY -m research.tinystories.export ple-cat-ft25-s0 \
    --tokenizer data/cat-ts/vocab-4096/tokenizer.json
cp artifacts/tinystories/model.bin artifacts/tinystories/tokenizer.json "$HERE/firmware/model/"
rm -rf artifacts/tinystories
[ -d artifacts/tinystories.keep ] && mv artifacts/tinystories.keep artifacts/tinystories
echo "firmware/model/model.bin updated"
