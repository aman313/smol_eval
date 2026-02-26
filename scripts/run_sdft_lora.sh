#!/usr/bin/env bash
# SDFT with LoRA (PEFT): flask stage 1 → feedback-bench stage 2.
#   S1-lora: SDFT + LoRA on 20% flask from base
#   S2-lora: continued SDFT + LoRA from S1-lora on feedback-bench
#
# Usage:
#   bash scripts/run_sdft_lora.sh [--wandb_mode online|offline|disabled]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

WANDB_MODE="${1:-online}"

echo "================================================================"
echo "[SDFT LoRA] Stage 1: SDFT + LoRA on 20% flask"
echo "================================================================"
STAGE1_OUT=$(python3 -m src.sdft.run_sdft \
    --dataset flask \
    --run_name sdft_lora_s1 \
    --config configs/sdft_lora.yaml \
    --wandb_mode "$WANDB_MODE" \
    | grep "^Run dir:" | awk '{print $3}')

echo "Stage 1 run dir: $STAGE1_OUT"
STAGE1_CKPT=$(cat "${STAGE1_OUT}/checkpoint_path.txt")
echo "Stage 1 checkpoint: $STAGE1_CKPT"

echo "================================================================"
echo "[SDFT LoRA] Stage 2: continued SDFT + LoRA on feedback-bench"
echo "================================================================"
python3 -m src.sdft.run_sdft \
    --dataset feedback_bench \
    --run_name sdft_lora_s2 \
    --config configs/sdft_lora.yaml \
    --resume_from "$STAGE1_CKPT" \
    --wandb_mode "$WANDB_MODE"

echo "================================================================"
echo "[SDFT LoRA] Done. Check runs/ for individual run directories."
echo "================================================================"
