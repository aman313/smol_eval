"""
SFT training script using TRL SFTTrainer + PEFT LoRA.

Supports:
  - Single-dataset mode: train on one glider dataset from the base model.
  - Continued mode:      load from a checkpoint and continue training on a second dataset.

Each invocation creates an isolated run directory:
  runs/<run_name>_<timestamp>/
    checkpoints/   ← LoRA adapter
    run_config.json
    wandb/         ← W&B local files (if online mode used)

Usage:
  python -m src.training.sft \\
      --dataset flask \\
      --run_name sft_sep_flask \\
      --config configs/base.yaml

  # continued:
  python -m src.training.sft \\
      --dataset feedback_bench \\
      --run_name sft_cont_fb \\
      --config configs/base.yaml \\
      --resume_from runs/sft_cont_f_20250101_120000/checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig

from src.data.converters import apply_sft_format, make_overfit_subset
from src.data.loader import load_all_splits
from src.tracking import finish_run, init_run, log_eval_metrics, make_run_dir
from src.utils import get_logger, load_config

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Prompt / completion formatting
# ---------------------------------------------------------------------------

def format_for_sft(examples: dict, tokenizer) -> dict:
    """Apply chat template + append score as the assistant turn."""
    texts = []
    for msgs, score in zip(examples["messages"], examples["score"]):
        full_msgs = msgs + [{"role": "assistant", "content": f"Score: {score}"}]
        text = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
        texts.append(text)
    return {"text": texts}


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    dataset_name: str,
    config_path: str,
    run_name: str,
    runs_base: str = "runs",
    resume_from: Optional[str] = None,
    max_steps: Optional[int] = None,
    overfit_subset: bool = False,
    wandb_mode: str = "online",
):
    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    data_cfg  = cfg["data"]
    sft_cfg   = cfg["sft"]
    lora_cfg  = sft_cfg["lora"]

    # ── Isolated run directory ────────────────────────────────────────────
    run_dir = make_run_dir(base=runs_base, run_name=run_name)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Augment config with run metadata for reproducibility
    cfg["_run"] = {
        "run_name": run_name,
        "dataset": dataset_name,
        "resume_from": resume_from,
        "method": "sft",
        "run_dir": str(run_dir),
    }

    # ── W&B ──────────────────────────────────────────────────────────────
    stage = "stage2_continued" if resume_from else "stage1"
    tags = ["sft", dataset_name, stage]
    if resume_from:
        tags.append("continued")
    init_run(
        run_dir=run_dir,
        run_name=run_name,
        cfg=cfg,
        tags=tags,
        wandb_mode=wandb_mode,
    )

    try:
        model_name = resume_from if resume_from else model_cfg["name"]
        logger.info(f"Run dir: {run_dir}")
        logger.info(f"Loading model from: {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Device detection: avoid meta-device offloading on Apple Silicon
        if torch.backends.mps.is_available():
            device, device_map = "mps", None
        elif torch.cuda.is_available():
            device, device_map = None, "auto"
        else:
            device, device_map = "cpu", None

        dtype = getattr(torch, model_cfg.get("torch_dtype", "bfloat16"))
        if device == "mps" and dtype == torch.bfloat16:
            logger.info("MPS detected: using float16 instead of bfloat16")
            dtype = torch.float16

        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device_map
        )
        if device is not None:
            model = model.to(device)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["lora_alpha"],
            lora_dropout=lora_cfg["lora_dropout"],
            target_modules=lora_cfg["target_modules"],
            bias="none",
        )

        splits = load_all_splits(
            flask_train_ratio=data_cfg["flask_train_ratio"],
            feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
            seed=data_cfg["seed"],
        )
        train_ds = splits[dataset_name]["train"]
        logger.info(f"Dataset '{dataset_name}' train split: {len(train_ds)} rows")

        if overfit_subset:
            train_ds = make_overfit_subset(train_ds, n=4, seed=data_cfg["seed"])
            logger.info("Using 4-example overfit subset.")

        train_sft = apply_sft_format(train_ds)
        train_sft = train_sft.map(
            lambda ex: format_for_sft(ex, tokenizer),
            batched=True,
            remove_columns=train_sft.column_names,
            desc="Applying chat template",
        )

        use_bf16 = bool(sft_cfg["bf16"]) and torch.cuda.is_available()
        use_fp16 = bool(sft_cfg["fp16"]) and torch.cuda.is_available()

        training_args = SFTConfig(
            output_dir=str(ckpt_dir),
            learning_rate=float(sft_cfg["learning_rate"]),
            num_train_epochs=int(sft_cfg["num_train_epochs"]),
            per_device_train_batch_size=int(sft_cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(sft_cfg["gradient_accumulation_steps"]),
            warmup_ratio=float(sft_cfg["warmup_ratio"]),
            lr_scheduler_type=sft_cfg["lr_scheduler_type"],
            logging_steps=int(sft_cfg["logging_steps"]),
            save_steps=int(sft_cfg["save_steps"]),
            bf16=use_bf16,
            fp16=use_fp16,
            max_length=int(sft_cfg["max_seq_length"]),
            seed=int(data_cfg["seed"]),
            report_to="wandb" if wandb_mode != "disabled" else "none",
            run_name=run_name,
            max_steps=max_steps if max_steps is not None else -1,
            dataset_text_field="text",
            packing=False,
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_sft,
            peft_config=peft_config,
            processing_class=tokenizer,
        )

        logger.info("Starting SFT training ...")
        # When resuming, pass False so the trainer uses fresh optimizer state —
        # model weights are already loaded from resume_from via from_pretrained above.
        # Passing True or the path here would cause Transformers to search output_dir
        # (the new empty run dir) for a checkpoint and fail.
        trainer.train(resume_from_checkpoint=False)
        trainer.save_model(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        logger.info(f"Model saved to {ckpt_dir}")

        # Write a pointer file so downstream scripts can find this run's checkpoint
        (run_dir / "checkpoint_path.txt").write_text(str(ckpt_dir))

    finally:
        finish_run()

    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="SFT training for judge task")
    p.add_argument("--dataset", required=True, choices=["flask", "feedback_bench"])
    p.add_argument("--run_name", required=True,
                   help="Short name for this run (e.g. sft_sep_flask). "
                        "A timestamp is appended automatically.")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--runs_base", default="runs",
                   help="Root directory for all run dirs.")
    p.add_argument("--resume_from", default=None,
                   help="Path to a previous run's checkpoint dir for continued training.")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--overfit_subset", action="store_true")
    p.add_argument("--wandb_mode", default="online",
                   choices=["online", "offline", "disabled"],
                   help="W&B logging mode.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dir = train(
        dataset_name=args.dataset,
        config_path=args.config,
        run_name=args.run_name,
        runs_base=args.runs_base,
        resume_from=args.resume_from,
        max_steps=args.max_steps,
        overfit_subset=args.overfit_subset,
        wandb_mode=args.wandb_mode,
    )
    print(f"Run dir: {run_dir}")
