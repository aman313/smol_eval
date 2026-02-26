"""
Build comparison table from all eval runs in runs/.

Scans runs/eval_*/ for metrics.json files, groups by checkpoint_label,
picks the most recent run per label, and writes:
  results/comparison_table.json
  results/comparison_table.txt

Also computes flask_retention (stage2 - stage1 flask exact_match) for
continued-training pairs.

Can also be pointed at a specific eval runs base: python scripts/build_comparison_table.py --runs_base runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RETENTION_PAIRS = [
    # (stage2_label, stage1_label)
    ("sft_cont_fb",  "sft_cont_f"),
    ("sdft_full_s2", "sdft_full_s1"),
    ("sdft_lora_s2", "sdft_lora_s1"),
]

# Display order for the table
LABEL_ORDER = [
    "base",
    "sft_sep_flask",
    "sft_sep_fb",
    "sft_cont_f",
    "sft_cont_fb",
    "sdft_full_s1",
    "sdft_full_s2",
    "sdft_lora_s1",
    "sdft_lora_s2",
]

LABEL_DISPLAY = {
    "base":          "Base (SmolLM3-3B)",
    "sft_sep_flask": "SFT-Sep LoRA-F",
    "sft_sep_fb":    "SFT-Sep LoRA-B",
    "sft_cont_f":    "SFT-Cont Ckpt-F",
    "sft_cont_fb":   "SFT-Cont Ckpt-FB",
    "sdft_full_s1":  "SDFT-Full S1",
    "sdft_full_s2":  "SDFT-Full S2",
    "sdft_lora_s1":  "SDFT-LoRA S1",
    "sdft_lora_s2":  "SDFT-LoRA S2",
}


def load_latest_eval_metrics(runs_base: Path) -> dict[str, dict]:
    """
    Scan runs/eval_*/ directories; for each checkpoint_label keep only
    the most recent run's metrics.json.
    Returns {label: metrics_dict}.
    """
    by_label: dict[str, tuple[str, dict]] = {}  # label -> (run_name, metrics)

    for run_dir in sorted(runs_base.glob("eval_*/")):
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists():
            continue
        with open(metrics_file) as f:
            m = json.load(f)
        label = m.get("checkpoint_label") or run_dir.name
        # Keep latest (sorted dirs give us chronological order via timestamp suffix)
        by_label[label] = (run_dir.name, m)

    return {label: m for label, (_, m) in by_label.items()}


def main(runs_base: str = "runs", output_dir: str = "results"):
    runs_path   = Path(runs_base)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metrics_by_label = load_latest_eval_metrics(runs_path)
    if not metrics_by_label:
        print(f"No eval metrics found in {runs_path}. Run scripts/run_eval_all.sh first.")
        return

    # Build retention lookup
    flask_exact_by_label: dict[str, Optional[float]] = {
        label: m.get("flask", {}).get("exact_match")
        for label, m in metrics_by_label.items()
    }

    rows = []
    for label in LABEL_ORDER:
        m = metrics_by_label.get(label)
        if m is None:
            continue
        flask_m = m.get("flask", {})
        fb_m    = m.get("feedback_bench", {})

        flask_exact = flask_m.get("exact_match")
        fb_exact    = fb_m.get("exact_match")
        flask_w1    = flask_m.get("within_one")
        fb_w1       = fb_m.get("within_one")
        flask_mae   = flask_m.get("mean_abs_error")
        fb_mae      = fb_m.get("mean_abs_error")

        flask_retention = None
        for s2_lbl, s1_lbl in RETENTION_PAIRS:
            if label == s2_lbl:
                prev = flask_exact_by_label.get(s1_lbl)
                if prev is not None and flask_exact is not None:
                    flask_retention = round(flask_exact - prev, 4)
                break

        rows.append({
            "label":           label,
            "method":          LABEL_DISPLAY.get(label, label),
            "flask_exact":     flask_exact,
            "flask_within1":   flask_w1,
            "flask_mae":       flask_mae,
            "fb_exact":        fb_exact,
            "fb_within1":      fb_w1,
            "fb_mae":          fb_mae,
            "flask_retention": flask_retention,
        })

    # Also include any labels not in LABEL_ORDER (future datasets etc.)
    seen = {r["label"] for r in rows}
    for label, m in sorted(metrics_by_label.items()):
        if label in seen:
            continue
        flask_m = m.get("flask", {})
        fb_m    = m.get("feedback_bench", {})
        rows.append({
            "label":           label,
            "method":          label,
            "flask_exact":     flask_m.get("exact_match"),
            "flask_within1":   flask_m.get("within_one"),
            "flask_mae":       flask_m.get("mean_abs_error"),
            "fb_exact":        fb_m.get("exact_match"),
            "fb_within1":      fb_m.get("within_one"),
            "fb_mae":          fb_m.get("mean_abs_error"),
            "flask_retention": None,
        })

    # Save JSON
    (output_path / "comparison_table.json").write_text(json.dumps({"rows": rows}, indent=2))

    # ASCII table
    def fmt(v):
        return f"{v:.3f}" if v is not None else "  n/a "

    header = (
        f"{'Method':<24} {'Flask ExM':>10} {'Flask W1':>9} {'Flask MAE':>10} "
        f"{'FB ExM':>8} {'FB W1':>7} {'FB MAE':>8} {'Retention':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r['method']:<24} {fmt(r['flask_exact']):>10} {fmt(r['flask_within1']):>9} "
            f"{fmt(r['flask_mae']):>10} {fmt(r['fb_exact']):>8} {fmt(r['fb_within1']):>7} "
            f"{fmt(r['fb_mae']):>8} {fmt(r['flask_retention']):>10}"
        )
    text = "\n".join(lines)
    (output_path / "comparison_table.txt").write_text(text)
    print("\n" + text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs_base", default="runs")
    p.add_argument("--output_dir", default="results")
    args = p.parse_args()
    main(runs_base=args.runs_base, output_dir=args.output_dir)


# Needed for the Optional annotation
from typing import Optional
