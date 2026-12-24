#!/usr/bin/env bash
# One-command full SD-LoRA paper reproduction suite for Colab / 16GB-24GB Linux GPUs.
# Usage:
#   DATA_ROOT=~/datasets bash scripts/run_full_repro.sh
# Optional env overrides:
#   BATCH_SIZE=64 USE_TENSORCORE=1

set -euo pipefail

BATCH_SIZE="${BATCH_SIZE:-64}"
EXTRA_ARGS="--use-tensorcore --resume"
DATA_ROOT="${DATA_ROOT:-$HOME/datasets}"

echo "[1/5] Split CIFAR-100 T=10 (20 epochs/task)"
python -u train.py \
  --config configs/sdlora_c100.json \
  --data-root "$DATA_ROOT" \
  --batch-size "$BATCH_SIZE" \
  $EXTRA_ARGS \
  --output-dir outputs/sdlora_c100_t10_full

python scripts/plot_results.py \
  --results outputs/sdlora_c100_t10_full/results.json \
  --out-dir assets

for cfg in sdlora_inr_t5 sdlora_inr_t10 sdlora_inr_t20; do
  if [ -d "$DATA_ROOT/imagenet-r/train" ]; then
    echo "[RUN] $cfg (20 epochs/task)"
    python -u train.py \
      --config "configs/${cfg}.json" \
      --data-root "$DATA_ROOT" \
      --batch-size "$BATCH_SIZE" \
      $EXTRA_ARGS \
      --output-dir "outputs/${cfg}_full"
    python scripts/plot_results.py \
      --results "outputs/${cfg}_full/results.json" \
      --out-dir assets
  else
    echo "[SKIP] $cfg: $DATA_ROOT/imagenet-r/train not found"
  fi
done

if [ -d "$DATA_ROOT/imagenet-a/train" ]; then
  echo "[RUN] sdlora_ina (20 epochs/task)"
  python -u train.py \
    --config configs/sdlora_ina.json \
    --data-root "$DATA_ROOT" \
    --batch-size "$BATCH_SIZE" \
    $EXTRA_ARGS \
    --output-dir outputs/sdlora_ina_t10_full
  python scripts/plot_results.py \
    --results outputs/sdlora_ina_t10_full/results.json \
    --out-dir assets
else
  echo "[SKIP] sdlora_ina: $DATA_ROOT/imagenet-a/train not found"
fi

echo "[DONE] Full reproduction suite finished."
