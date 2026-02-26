"""
Format converters for the judge datasets.

Two output formats:

1. SFT format  — (messages, score_str) for TRL SFTTrainer
   messages = [
       {"role": "system", "content": SYSTEM_PROMPT},
       {"role": "user",   "content": <judge instruction>},
   ]
   The completion (assistant turn) is the ground-truth score string.

2. idanshen/Self-Distillation format — (prompt, teacher_prompt)
   prompt         = [{"role":"user","content": <judge instruction>}]
   teacher_prompt = [{"role":"user","content": <judge instruction + in-context example>}]

   The in-context example appended to teacher_prompt shows the model a worked
   example (the same instruction + golden score) so that the model-as-teacher
   can generate an on-policy response conditioned on that demonstration.

Both converters accept a single HuggingFace dataset row (dict) and return the
formatted dict to be used as a training example.
"""

from __future__ import annotations

import random
from string import Template
from typing import Dict, List

from datasets import Dataset

SYSTEM_PROMPT = (
    "You are an expert LLM judge. Given an evaluation prompt with a rubric and "
    "pass criteria, output the correct score from the provided scale. "
    "Respond with only the score value and a brief justification."
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_judge_instruction(row: dict) -> str:
    """
    Construct the judge instruction string from a dataset row.

    The `prompt` column already contains the full evaluation prompt
    (model input + model output to be judged) formatted by Patronus AI.
    We optionally append rubric and pass_criteria if present.
    """
    parts = [row["prompt"].strip()]
    if row.get("rubric"):
        parts.append(f"\n\n### Rubric\n{row['rubric'].strip()}")
    if row.get("pass_criteria"):
        parts.append(f"\n\n### Pass Criteria\n{row['pass_criteria'].strip()}")
    return "\n".join(parts)


def _score_to_str(score) -> str:
    """Normalise score to a plain string (handles int, float, str)."""
    return str(score).strip()


# ---------------------------------------------------------------------------
# SFT format
# ---------------------------------------------------------------------------

def to_sft_format(row: dict) -> dict:
    """
    Convert one glider row to SFT training format.

    Returns:
        {
          "messages": [system, user],           # input conversation
          "score":    str,                       # target completion
          "dataset":  str (if present),
        }
    """
    instruction = _build_judge_instruction(row)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": instruction},
    ]
    return {
        "messages": messages,
        "score": _score_to_str(row["score"]),
    }


def apply_sft_format(dataset: Dataset) -> Dataset:
    """Map to_sft_format over an entire dataset split."""
    return dataset.map(
        to_sft_format,
        remove_columns=[c for c in dataset.column_names if c not in ["messages", "score"]],
        desc="Converting to SFT format",
    )


# ---------------------------------------------------------------------------
# idanshen/Self-Distillation format
# ---------------------------------------------------------------------------

TEACHER_TEMPLATE = Template(
    "$orig_instruction\n\n"
    "### Example Response\n"
    "Score: $golden_score\n\n"
    "Now provide your own score and brief justification for the above evaluation."
)


def to_sdft_format(row: dict) -> dict:
    """
    Convert one glider row to the idanshen/Self-Distillation format.

    prompt         — plain judge instruction (user message list)
    teacher_prompt — judge instruction + in-context golden example (user message list)

    Returns:
        {
          "prompt":         [{"role": "user", "content": ...}],
          "teacher_prompt": [{"role": "user", "content": ...}],
          "score":          str,   # kept for correctness check during SDFT
        }
    """
    instruction = _build_judge_instruction(row)
    golden_score = _score_to_str(row["score"])

    teacher_content = TEACHER_TEMPLATE.substitute(
        orig_instruction=instruction,
        golden_score=golden_score,
    )

    return {
        "prompt":         [{"role": "user", "content": instruction}],
        "teacher_prompt": [{"role": "user", "content": teacher_content}],
        "score":          golden_score,
    }


def apply_sdft_format(dataset: Dataset) -> Dataset:
    """Map to_sdft_format over an entire dataset split."""
    keep = {"prompt", "teacher_prompt", "score"}
    return dataset.map(
        to_sdft_format,
        remove_columns=[c for c in dataset.column_names if c not in keep],
        desc="Converting to SDFT format",
    )


# ---------------------------------------------------------------------------
# Overfit-test subset
# ---------------------------------------------------------------------------

def make_overfit_subset(dataset: Dataset, n: int = 4, seed: int = 42) -> Dataset:
    """Return a tiny fixed subset for overfitting/smoke tests."""
    dataset = dataset.shuffle(seed=seed)
    return dataset.select(range(min(n, len(dataset))))
