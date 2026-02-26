"""
Evaluation script for LLM-as-a-judge checkpoints.

Creates an isolated run directory: runs/<run_name>_<timestamp>/
and logs all metrics to W&B.

Metrics:
  - exact_match:     fraction where predicted score == gold score
  - within_one:      fraction where |predicted - gold| <= 1
  - mean_abs_error:  mean |predicted - gold|
  - coverage:        fraction of examples where a score was parseable

Usage:
  python -m src.eval.evaluate \\
      --checkpoint HuggingFaceTB/SmolLM3-3B \\
      --run_name eval_base \\
      --datasets flask feedback_bench
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.converters import SYSTEM_PROMPT, _build_judge_instruction
from src.data.loader import load_all_splits
from src.tracking import finish_run, init_run, log_eval_metrics, make_run_dir
from src.utils import get_logger, load_config

logger = get_logger(__name__)

VALID_SCORES = {1, 2, 3, 4, 5}


# ---------------------------------------------------------------------------
# Score parsing
# ---------------------------------------------------------------------------

def parse_score(text: str) -> Optional[int]:
    """
    Extract judge score from model output (strategies in priority order):
      1. 'Score: N' or 'score=N'
      2. Standalone digit 1-5 on its own line
      3. First digit 1-5 anywhere in text
    """
    m = re.search(r"[Ss]core\s*[:=]\s*([1-5])", text)
    if m:
        return int(m.group(1))

    for line in text.strip().splitlines():
        if line.strip() in {"1", "2", "3", "4", "5"}:
            return int(line.strip())

    m = re.search(r"\b([1-5])\b", text)
    if m:
        return int(m.group(1))

    return None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(checkpoint: str, base_model_name: str, dtype=torch.float32):
    """
    Load model + tokenizer. Detects PEFT adapter vs full model automatically.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    adapter_config = Path(checkpoint) / "adapter_config.json"
    if adapter_config.exists():
        logger.info(f"Loading PEFT adapter from {checkpoint}")
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=dtype)
        model = PeftModel.from_pretrained(base, checkpoint)
        model = model.merge_and_unload()
    else:
        logger.info(f"Loading full model from {checkpoint}")
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model = model.to(device)
    model.eval()
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference_batch(
    model,
    tokenizer,
    device: str,
    prompts: List[str],
    max_new_tokens: int = 64,
    max_prompt_length: int = 2048,
) -> List[str]:
    outputs = []
    for prompt in prompts:
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_length
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return outputs


# ---------------------------------------------------------------------------
# Evaluation on one dataset split
# ---------------------------------------------------------------------------

def evaluate_split(
    model,
    tokenizer,
    device: str,
    dataset: Dataset,
    max_new_tokens: int = 64,
    max_examples: Optional[int] = None,
    max_prompt_length: int = 2048,
) -> Dict:
    if max_examples is not None:
        dataset = dataset.select(range(min(max_examples, len(dataset))))

    n = len(dataset)
    logger.info(f"Evaluating {n} examples ...")

    gold_scores: List[Optional[int]] = []
    predicted_scores: List[Optional[int]] = []
    raw_outputs: List[str] = []

    for row in tqdm(dataset, desc="Evaluating"):
        instruction = _build_judge_instruction(row)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": instruction},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        raw = run_inference_batch(
            model, tokenizer, device, [prompt_text], max_new_tokens, max_prompt_length
        )[0]
        pred = parse_score(raw)

        try:
            gold = int(str(row["score"]).strip())
        except (ValueError, TypeError):
            gold = None

        gold_scores.append(gold)
        predicted_scores.append(pred)
        raw_outputs.append(raw)

    valid_pairs = [
        (g, p)
        for g, p in zip(gold_scores, predicted_scores)
        if g is not None and g in VALID_SCORES and p is not None
    ]
    n_parsed   = len(valid_pairs)
    coverage   = n_parsed / n if n > 0 else 0.0
    exact      = sum(g == p for g, p in valid_pairs) / n_parsed if valid_pairs else 0.0
    within_one = sum(abs(g - p) <= 1 for g, p in valid_pairs) / n_parsed if valid_pairs else 0.0
    mae        = sum(abs(g - p) for g, p in valid_pairs) / n_parsed if valid_pairs else 0.0

    return {
        "exact_match":     round(exact, 4),
        "within_one":      round(within_one, 4),
        "mean_abs_error":  round(mae, 4),
        "coverage":        round(coverage, 4),
        "n_examples":      n,
        "n_parsed":        n_parsed,
        "results": [
            {"gold": g, "predicted": p, "raw_output": r}
            for g, p, r in zip(gold_scores, predicted_scores, raw_outputs)
        ],
    }


# ---------------------------------------------------------------------------
# Main eval function
# ---------------------------------------------------------------------------

def run_eval(
    checkpoint: str,
    config_path: str,
    run_name: str,
    datasets_to_eval: List[str],
    runs_base: str = "runs",
    max_examples: Optional[int] = None,
    max_new_tokens: int = 64,
    wandb_mode: str = "online",
    checkpoint_label: Optional[str] = None,
) -> Dict:
    cfg = load_config(config_path)
    data_cfg  = cfg["data"]
    model_cfg = cfg["model"]

    # ── Isolated run directory ────────────────────────────────────────────
    run_dir = make_run_dir(base=runs_base, run_name=run_name)

    cfg["_run"] = {
        "run_name": run_name,
        "checkpoint": checkpoint,
        "checkpoint_label": checkpoint_label or run_name,
        "method": "eval",
        "run_dir": str(run_dir),
    }

    init_run(
        run_dir=run_dir,
        run_name=run_name,
        cfg=cfg,
        tags=["eval", checkpoint_label or run_name],
        wandb_mode=wandb_mode,
    )

    try:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model, tokenizer, device = load_model_and_tokenizer(
            checkpoint, model_cfg["name"], dtype=dtype
        )
        logger.info(f"Model loaded on device={device}, run_dir={run_dir}")

        splits = load_all_splits(
            flask_train_ratio=data_cfg["flask_train_ratio"],
            feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
            seed=data_cfg["seed"],
        )

        all_metrics = {"checkpoint": checkpoint, "checkpoint_label": checkpoint_label or run_name}
        for ds_name in datasets_to_eval:
            test_ds = splits[ds_name]["test"]
            logger.info(f"Evaluating on {ds_name} test set ({len(test_ds)} examples) ...")
            metrics = evaluate_split(
                model, tokenizer, device, test_ds,
                max_new_tokens=max_new_tokens,
                max_examples=max_examples,
            )
            all_metrics[ds_name] = {k: v for k, v in metrics.items() if k != "results"}
            logger.info(
                f"  {ds_name}: exact={metrics['exact_match']:.3f}  "
                f"within1={metrics['within_one']:.3f}  "
                f"mae={metrics['mean_abs_error']:.3f}  "
                f"coverage={metrics['coverage']:.3f}"
            )
            # Save detailed per-example results
            detail_path = run_dir / f"{ds_name}_results.json"
            with open(detail_path, "w") as f:
                json.dump(metrics, f, indent=2, default=str)

        # Save summary + log to W&B
        summary_path = run_dir / "metrics.json"
        with open(summary_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        logger.info(f"Metrics saved to {summary_path}")

        log_eval_metrics(all_metrics)

    finally:
        finish_run()

    return all_metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a judge checkpoint")
    p.add_argument("--checkpoint", required=True,
                   help="HF model ID or local checkpoint path.")
    p.add_argument("--run_name", required=True,
                   help="Short name for this eval run (timestamp is appended).")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--runs_base", default="runs")
    p.add_argument("--datasets", nargs="+", default=["flask", "feedback_bench"],
                   choices=["flask", "feedback_bench"])
    p.add_argument("--max_examples", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--wandb_mode", default="online",
                   choices=["online", "offline", "disabled"])
    p.add_argument("--checkpoint_label", default=None,
                   help="Human-readable label for this checkpoint (for W&B tags).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eval(
        checkpoint=args.checkpoint,
        config_path=args.config,
        run_name=args.run_name,
        datasets_to_eval=args.datasets,
        runs_base=args.runs_base,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens,
        wandb_mode=args.wandb_mode,
        checkpoint_label=args.checkpoint_label,
    )
