#!/usr/bin/env bash
# ============================================================================
# run_experiment.sh — Full SFT vs SDFT judge experiment in one directory.
#
# Creates a single timestamped experiment directory and runs all 4 training
# methods + eval inside it, then writes a comparison table.
#
# Directory layout after completion:
#   experiments/exp_<timestamp>/
#     experiment_config.json      ← resolved config + CLI args used
#     sft_sep_flask_<ts>/         ← SFT separate LoRA-F
#     sft_sep_fb_<ts>/            ← SFT separate LoRA-B
#     sft_cont_f_<ts>/            ← SFT continued stage 1
#     sft_cont_fb_<ts>/           ← SFT continued stage 2
#     sdft_full_s1_<ts>/          ← SDFT full stage 1
#     sdft_full_s2_<ts>/          ← SDFT full stage 2
#     sdft_lora_s1_<ts>/          ← SDFT LoRA stage 1
#     sdft_lora_s2_<ts>/          ← SDFT LoRA stage 2
#     eval_base_<ts>/             ← base model evaluation
#     eval_sft_sep_flask_<ts>/    ← ... (one eval dir per checkpoint)
#     ...
#     comparison_table.txt        ← final results table
#     comparison_table.json
#
# Usage:
#   bash scripts/run_experiment.sh [options]
#
# Options:
#   --wandb_mode  online|offline|disabled   W&B logging mode (default: online)
#   --sample                                Quick smoke test: use 4 training
#                                           examples and cap steps (no GPU needed)
#   --exp_dir     /path/to/dir              Use an existing experiment dir
#                                           (skip creation, continue from there)
#   --config      path/to/config.yaml       Config file (default: configs/base.yaml)
#
# Examples:
#   # Full experiment with W&B:
#   bash scripts/run_experiment.sh
#
#   # Quick pipeline smoke test (no GPU, no W&B):
#   bash scripts/run_experiment.sh --sample --wandb_mode disabled
#
#   # Offline W&B (sync later with: wandb sync <exp_dir>/wandb/):
#   bash scripts/run_experiment.sh --wandb_mode offline
# ============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ── Parse arguments ──────────────────────────────────────────────────────────
WANDB_MODE="online"
SAMPLE_FLAGS_SFT=""
SAMPLE_FLAGS_SDFT=""
EXP_DIR=""
CONFIG="configs/base.yaml"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --wandb_mode)  WANDB_MODE="$2";  shift 2 ;;
        --sample)      SAMPLE_FLAGS_SFT="--overfit_subset --max_steps 5"
                       SAMPLE_FLAGS_SDFT="--overfit_subset --max_steps 2"
                       shift ;;
        --exp_dir)     EXP_DIR="$2";    shift 2 ;;
        --config)      CONFIG="$2";     shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Create experiment directory ───────────────────────────────────────────────
if [ -z "$EXP_DIR" ]; then
    TS=$(date +%Y%m%d_%H%M%S)
    EXP_DIR="experiments/exp_${TS}"
    mkdir -p "$EXP_DIR"
    echo "Experiment directory: $EXP_DIR"
else
    echo "Resuming into existing experiment directory: $EXP_DIR"
fi

# Save experiment metadata (config + invocation args) for reproducibility
python3 - <<PYEOF
import json, sys, yaml
from pathlib import Path

config_path = "$CONFIG"
exp_dir     = "$EXP_DIR"
with open(config_path) as f:
    cfg = yaml.safe_load(f)

meta = {
    "config_file":  config_path,
    "wandb_mode":   "$WANDB_MODE",
    "sample":       bool("$SAMPLE_FLAGS_SFT"),
    "config":       cfg,
}
out = Path(exp_dir) / "experiment_config.json"
with open(out, "w") as f:
    json.dump(meta, f, indent=2, default=str)
print(f"Experiment config saved to {out}")
PYEOF

# Helper: read the checkpoint path written by a training run
ckpt_of() { cat "${1}/checkpoint_path.txt"; }

# ============================================================================
# 1. SFT — separate LoRAs (both from base, independent)
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[1/4] SFT Separate — LoRA-F (flask only)"
echo "════════════════════════════════════════════════════════════════"
SFT_SEP_F_DIR=$(python3 -m src.training.sft \
    --dataset flask \
    --run_name sft_sep_flask \
    --config "$CONFIG" \
    --runs_base "$EXP_DIR" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SFT_SEP_F_DIR"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[1/4] SFT Separate — LoRA-B (feedback-bench only)"
echo "════════════════════════════════════════════════════════════════"
SFT_SEP_B_DIR=$(python3 -m src.training.sft \
    --dataset feedback_bench \
    --run_name sft_sep_fb \
    --config "$CONFIG" \
    --runs_base "$EXP_DIR" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SFT_SEP_B_DIR"

# ============================================================================
# 2. SFT — continued LoRA (flask → feedback-bench)
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[2/4] SFT Continued — Stage 1 (flask)"
echo "════════════════════════════════════════════════════════════════"
SFT_CONT_F_DIR=$(python3 -m src.training.sft \
    --dataset flask \
    --run_name sft_cont_f \
    --config "$CONFIG" \
    --runs_base "$EXP_DIR" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SFT_CONT_F_DIR"
SFT_CONT_F_CKPT=$(ckpt_of "$SFT_CONT_F_DIR")

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[2/4] SFT Continued — Stage 2 (feedback-bench, resumed from stage 1)"
echo "════════════════════════════════════════════════════════════════"
SFT_CONT_FB_DIR=$(python3 -m src.training.sft \
    --dataset feedback_bench \
    --run_name sft_cont_fb \
    --config "$CONFIG" \
    --runs_base "$EXP_DIR" \
    --resume_from "$SFT_CONT_F_CKPT" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SFT_CONT_FB_DIR"

# ============================================================================
# 3. SDFT — full fine-tuning (flask → feedback-bench)
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[3/4] SDFT Full — Stage 1 (flask)"
echo "════════════════════════════════════════════════════════════════"
SDFT_FULL_S1_DIR=$(python3 -m src.sdft.run_sdft \
    --dataset flask \
    --run_name sdft_full_s1 \
    --config configs/sdft_full.yaml \
    --runs_base "$EXP_DIR" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SDFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SDFT_FULL_S1_DIR"
SDFT_FULL_S1_CKPT=$(ckpt_of "$SDFT_FULL_S1_DIR")

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[3/4] SDFT Full — Stage 2 (feedback-bench, resumed from stage 1)"
echo "════════════════════════════════════════════════════════════════"
SDFT_FULL_S2_DIR=$(python3 -m src.sdft.run_sdft \
    --dataset feedback_bench \
    --run_name sdft_full_s2 \
    --config configs/sdft_full.yaml \
    --runs_base "$EXP_DIR" \
    --resume_from "$SDFT_FULL_S1_CKPT" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SDFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SDFT_FULL_S2_DIR"

# ============================================================================
# 4. SDFT — with LoRA (flask → feedback-bench)
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[4/4] SDFT LoRA — Stage 1 (flask)"
echo "════════════════════════════════════════════════════════════════"
SDFT_LORA_S1_DIR=$(python3 -m src.sdft.run_sdft \
    --dataset flask \
    --run_name sdft_lora_s1 \
    --config configs/sdft_lora.yaml \
    --runs_base "$EXP_DIR" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SDFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SDFT_LORA_S1_DIR"
SDFT_LORA_S1_CKPT=$(ckpt_of "$SDFT_LORA_S1_DIR")

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[4/4] SDFT LoRA — Stage 2 (feedback-bench, resumed from stage 1)"
echo "════════════════════════════════════════════════════════════════"
SDFT_LORA_S2_DIR=$(python3 -m src.sdft.run_sdft \
    --dataset feedback_bench \
    --run_name sdft_lora_s2 \
    --config configs/sdft_lora.yaml \
    --runs_base "$EXP_DIR" \
    --resume_from "$SDFT_LORA_S1_CKPT" \
    --wandb_mode "$WANDB_MODE" \
    $SAMPLE_FLAGS_SDFT \
    | grep "^Run dir:" | awk '{print $3}')
echo "  → $SDFT_LORA_S2_DIR"

# ============================================================================
# Evaluate all checkpoints + build comparison table
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[Eval] Evaluating all checkpoints ..."
echo "════════════════════════════════════════════════════════════════"
bash scripts/run_eval_all.sh "$WANDB_MODE" "$EXP_DIR"

# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "Experiment complete."
echo "Directory : $EXP_DIR"
echo "Table     : ${EXP_DIR}/comparison_table.txt"
echo "════════════════════════════════════════════════════════════════"
