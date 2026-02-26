"""
Dataset loading and splitting for the SFT vs SDFT judge experiment.

Datasets:
  - PatronusAI/glider-flask-eval-suite      (train split, ~2001 rows)
  - PatronusAI/glider-feedback-bench-suite  (single split, ~1000 rows)

Columns shared by both: prompt, score, pass_criteria, rubric
  - `prompt` already contains the full judge instruction text.
  - `score`  is the ground-truth label (categorical 1-5 Likert string or int).

Splits:
  - flask:          20% train  / 80% test  (from the HF train split)
  - feedback-bench: 80% train  / 20% test  (from whatever split exists)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from src.utils import get_logger

logger = get_logger(__name__)

FLASK_HF_NAME = "PatronusAI/glider-flask-eval-suite"
FEEDBACK_HF_NAME = "PatronusAI/glider-feedback-bench-suite"

REQUIRED_COLUMNS = ["prompt", "score"]


def _check_columns(ds: Dataset, name: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in ds.column_names]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}. Available: {ds.column_names}")


def load_flask(
    train_ratio: float = 0.20,
    seed: int = 42,
) -> DatasetDict:
    """
    Load glider-flask-eval-suite and split into train / test.

    Returns DatasetDict with keys 'train' and 'test'.
    """
    logger.info(f"Loading {FLASK_HF_NAME} ...")
    raw = load_dataset(FLASK_HF_NAME)

    # Use the available 'train' split (may also have 'test'; prefer splitting train)
    if "train" in raw:
        source = raw["train"]
    elif "default" in raw:
        source = raw["default"]
    else:
        # Fall back to the first available split
        first_key = list(raw.keys())[0]
        logger.warning(f"No 'train' split found in flask dataset; using '{first_key}'")
        source = raw[first_key]

    _check_columns(source, FLASK_HF_NAME)
    logger.info(f"Flask source split has {len(source)} rows, columns: {source.column_names}")

    split = source.train_test_split(train_size=train_ratio, seed=seed)
    logger.info(f"Flask: train={len(split['train'])} ({train_ratio*100:.0f}%), test={len(split['test'])} ({(1-train_ratio)*100:.0f}%)")
    return split  # DatasetDict with 'train' and 'test'


def load_feedback_bench(
    train_ratio: float = 0.80,
    seed: int = 42,
) -> DatasetDict:
    """
    Load glider-feedback-bench-suite and split into train / test.

    Returns DatasetDict with keys 'train' and 'test'.
    """
    logger.info(f"Loading {FEEDBACK_HF_NAME} ...")
    raw = load_dataset(FEEDBACK_HF_NAME)

    if "train" in raw:
        source = raw["train"]
    elif "test" in raw:
        # Dataset may only have a 'test' split; we still split it
        logger.info("feedback-bench has only a 'test' split on HF; will split it into train/test locally.")
        source = raw["test"]
    else:
        first_key = list(raw.keys())[0]
        logger.warning(f"No standard split found in feedback-bench dataset; using '{first_key}'")
        source = raw[first_key]

    _check_columns(source, FEEDBACK_HF_NAME)
    logger.info(f"Feedback-bench source split has {len(source)} rows, columns: {source.column_names}")

    split = source.train_test_split(train_size=train_ratio, seed=seed)
    logger.info(f"Feedback-bench: train={len(split['train'])} ({train_ratio*100:.0f}%), test={len(split['test'])} ({(1-train_ratio)*100:.0f}%)")
    return split


def load_all_splits(
    flask_train_ratio: float = 0.20,
    feedback_bench_train_ratio: float = 0.80,
    seed: int = 42,
) -> Dict[str, DatasetDict]:
    """
    Load and split both datasets.

    Returns:
        {
          'flask':          DatasetDict(train, test),
          'feedback_bench': DatasetDict(train, test),
        }
    """
    flask = load_flask(train_ratio=flask_train_ratio, seed=seed)
    fb = load_feedback_bench(train_ratio=feedback_bench_train_ratio, seed=seed)
    return {"flask": flask, "feedback_bench": fb}
