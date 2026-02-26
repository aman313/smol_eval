#!/usr/bin/env bash
# SFT Option B – continued LoRA: flask first, then feedback-bench from checkpoint.
#   Stage 1 (Ckpt-F):  LoRA on 20% flask from base
#   Stage 2 (Ckpt-FB): continue from Ckpt-F on feedback-bench
#
# Stage 2 automatically picks up the checkpoint from stage 1's run directory.
#
# Usage:
#   bash scripts/run_sft_continued.sh [--wandb_mode online|offline|disabled]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

WANDB_MODE="${1:-online}"

echo "================================================================"
echo "[SFT Continued] Stage 1: training on 20% flask from base"
echo "================================================================"
STAGE1_OUT=$(python3 -m src.training.sft \
    --dataset flask \
    --run_name sft_cont_f \
    --config configs/base.yaml \
    --wandb_mode "$WANDB_MODE" \
    | grep "^Run dir:" | awk '{print $3}')

echo "Stage 1 run dir: $STAGE1_OUT"
STAGE1_CKPT=$(cat "${STAGE1_OUT}/checkpoint_path.txt")
echo "Stage 1 checkpoint: $STAGE1_CKPT"

echo "================================================================"
echo "[SFT Continued] Stage 2: continuing from Ckpt-F on feedback-bench"
echo "================================================================"
python3 -m src.training.sft \
    --dataset feedback_bench \
    --run_name sft_cont_fb \
    --config configs/base.yaml \
    --resume_from "$STAGE1_CKPT" \
    --wandb_mode "$WANDB_MODE"

echo "================================================================"
echo "[SFT Continued] Done. Check runs/ for individual run directories."
echo "================================================================"
