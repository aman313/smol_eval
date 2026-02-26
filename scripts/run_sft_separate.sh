#!/usr/bin/env bash
# SFT Option A – separate LoRAs: one LoRA per dataset, both from base.
#   LoRA-F: 20% flask only
#   LoRA-B: feedback-bench only
#
# Each run gets its own isolated directory: runs/<name>_<timestamp>/
#
# Usage:
#   bash scripts/run_sft_separate.sh [--wandb_mode online|offline|disabled]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

WANDB_MODE="${1:-online}"

echo "================================================================"
echo "[SFT Separate] LoRA-F: training on 20% flask from base"
echo "================================================================"
python3 -m src.training.sft \
    --dataset flask \
    --run_name sft_sep_flask \
    --config configs/base.yaml \
    --wandb_mode "$WANDB_MODE"

echo "================================================================"
echo "[SFT Separate] LoRA-B: training on feedback-bench from base"
echo "================================================================"
python3 -m src.training.sft \
    --dataset feedback_bench \
    --run_name sft_sep_fb \
    --config configs/base.yaml \
    --wandb_mode "$WANDB_MODE"

echo "================================================================"
echo "[SFT Separate] Done. Check runs/ for individual run directories."
echo "================================================================"
