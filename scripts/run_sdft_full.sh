#!/usr/bin/env bash
# SDFT without PEFT (full fine-tuning): flask stage 1 → feedback-bench stage 2.
#   S1-full: SDFT full ft on 20% flask from base
#   S2-full: continued SDFT full ft from S1-full on feedback-bench
#
# Usage:
#   bash scripts/run_sdft_full.sh [--wandb_mode online|offline|disabled]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

WANDB_MODE="${1:-online}"

echo "================================================================"
echo "[SDFT Full] Stage 1: SDFT on 20% flask (no PEFT)"
echo "================================================================"
STAGE1_OUT=$(python3 -m src.sdft.run_sdft \
    --dataset flask \
    --run_name sdft_full_s1 \
    --config configs/sdft_full.yaml \
    --wandb_mode "$WANDB_MODE" \
    | grep "^Run dir:" | awk '{print $3}')

echo "Stage 1 run dir: $STAGE1_OUT"
STAGE1_CKPT=$(cat "${STAGE1_OUT}/checkpoint_path.txt")
echo "Stage 1 checkpoint: $STAGE1_CKPT"

echo "================================================================"
echo "[SDFT Full] Stage 2: continued SDFT on feedback-bench"
echo "================================================================"
python3 -m src.sdft.run_sdft \
    --dataset feedback_bench \
    --run_name sdft_full_s2 \
    --config configs/sdft_full.yaml \
    --resume_from "$STAGE1_CKPT" \
    --wandb_mode "$WANDB_MODE"

echo "================================================================"
echo "[SDFT Full] Done. Check runs/ for individual run directories."
echo "================================================================"
