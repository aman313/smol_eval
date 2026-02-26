#!/usr/bin/env bash
# Evaluate all completed training runs and build the comparison table.
#
# Scans RUNS_BASE/ for directories containing checkpoint_path.txt and evaluates each.
# Also evaluates the base model directly.
# Each eval gets its own isolated run directory under RUNS_BASE/.
#
# Usage:
#   bash scripts/run_eval_all.sh [wandb_mode] [runs_base]
#
#   wandb_mode : online | offline | disabled  (default: online)
#   runs_base  : directory to scan for training runs (default: runs)
#                Pass the experiment dir when called from run_experiment.sh.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

WANDB_MODE="${1:-online}"
RUNS_BASE="${2:-runs}"
BASE_MODEL="HuggingFaceTB/SmolLM3-3B"

# ── Evaluate base model ───────────────────────────────────────────────────
echo "================================================================"
echo "[Eval] Base model"
echo "================================================================"
python3 -m src.eval.evaluate \
    --checkpoint "$BASE_MODEL" \
    --run_name eval_base \
    --runs_base "$RUNS_BASE" \
    --config configs/base.yaml \
    --datasets flask feedback_bench \
    --checkpoint_label base \
    --wandb_mode "$WANDB_MODE"

# ── Evaluate every training run that has a checkpoint_path.txt ───────────
for run_dir in "${RUNS_BASE}"/*/; do
    ckpt_file="${run_dir}checkpoint_path.txt"
    if [ ! -f "$ckpt_file" ]; then
        continue
    fi
    CKPT=$(cat "$ckpt_file")
    RUN_NAME=$(basename "$run_dir")
    # Strip timestamp suffix (YYYYMMDD_HHMMSS_mmm) for the label
    LABEL=$(echo "$RUN_NAME" | sed 's/_[0-9]\{8\}_[0-9]\{6\}_[0-9]\{3\}$//' | sed 's/_[0-9]\{8\}_[0-9]\{6\}$//')

    echo "================================================================"
    echo "[Eval] $LABEL  (checkpoint: $CKPT)"
    echo "================================================================"
    python3 -m src.eval.evaluate \
        --checkpoint "$CKPT" \
        --run_name "eval_${LABEL}" \
        --runs_base "$RUNS_BASE" \
        --config configs/base.yaml \
        --datasets flask feedback_bench \
        --checkpoint_label "$LABEL" \
        --wandb_mode "$WANDB_MODE"
done

# ── Build comparison table from all eval runs ─────────────────────────────
echo "================================================================"
echo "[Table] Building comparison table ..."
echo "================================================================"
python3 scripts/build_comparison_table.py \
    --runs_base "$RUNS_BASE" \
    --output_dir "$RUNS_BASE"
echo "Comparison table: ${RUNS_BASE}/comparison_table.txt"
