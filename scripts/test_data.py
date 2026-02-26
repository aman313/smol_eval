"""
Phase 1 test: load datasets, verify splits, print examples, save 4-example subset.
Run from project root: python scripts/test_data.py
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, get_logger
from src.data.loader import load_all_splits
from src.data.converters import (
    apply_sft_format,
    apply_sdft_format,
    make_overfit_subset,
    to_sft_format,
    to_sdft_format,
)

logger = get_logger("test_data")


def main():
    cfg = load_config("configs/base.yaml")
    data_cfg = cfg["data"]

    splits = load_all_splits(
        flask_train_ratio=data_cfg["flask_train_ratio"],
        feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
        seed=data_cfg["seed"],
    )

    # --- Size assertions ---
    flask_train = splits["flask"]["train"]
    flask_test  = splits["flask"]["test"]
    fb_train    = splits["feedback_bench"]["train"]
    fb_test     = splits["feedback_bench"]["test"]

    logger.info(f"Flask  train={len(flask_train):4d}  test={len(flask_test):4d}")
    logger.info(f"FB     train={len(fb_train):4d}  test={len(fb_test):4d}")

    # Flask: 20% of ~2001
    assert 300 < len(flask_train) < 600, f"Unexpected flask train size: {len(flask_train)}"
    # Feedback-bench: 80% of ~1000
    assert 600 < len(fb_train) < 900, f"Unexpected feedback-bench train size: {len(fb_train)}"

    # --- Column checks ---
    for name, ds in [("flask_train", flask_train), ("flask_test", flask_test),
                     ("fb_train", fb_train), ("fb_test", fb_test)]:
        for col in ["prompt", "score"]:
            assert col in ds.column_names, f"'{col}' missing from {name}"
    logger.info("Column checks passed.")

    # --- SFT format spot-check ---
    logger.info("\n=== SFT format example (flask) ===")
    row = flask_train[0]
    sft_ex = to_sft_format(row)
    logger.info(f"  Score:   {sft_ex['score']!r}")
    logger.info(f"  System:  {sft_ex['messages'][0]['content'][:80]}...")
    logger.info(f"  User:    {sft_ex['messages'][1]['content'][:200]}...")

    # --- SDFT format spot-check ---
    logger.info("\n=== SDFT format example (flask) ===")
    sdft_ex = to_sdft_format(row)
    logger.info(f"  Score:          {sdft_ex['score']!r}")
    logger.info(f"  prompt[:200]:   {sdft_ex['prompt'][0]['content'][:200]}...")
    logger.info(f"  teacher[:300]:  {sdft_ex['teacher_prompt'][0]['content'][:300]}...")

    # --- Save 4-example subset to disk ---
    Path("data").mkdir(exist_ok=True)

    subset = make_overfit_subset(flask_train, n=4, seed=42)
    sft_subset  = apply_sft_format(subset)
    sdft_subset = apply_sdft_format(subset)

    sft_path  = Path("data/overfit_sft_flask.json")
    sdft_path = Path("data/overfit_sdft_flask.json")

    with open(sft_path, "w") as f:
        json.dump(sft_subset.to_list(), f, indent=2, default=str)
    with open(sdft_path, "w") as f:
        json.dump(sdft_subset.to_list(), f, indent=2, default=str)

    logger.info(f"\nSaved 4-example SFT subset  → {sft_path}")
    logger.info(f"Saved 4-example SDFT subset → {sdft_path}")
    logger.info("Phase 1 test PASSED.")


if __name__ == "__main__":
    main()
