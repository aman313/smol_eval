"""
SDFT training wrapper using idanshen/Self-Distillation.

Each invocation creates an isolated run directory:
  runs/<run_name>_<timestamp>/
    checkpoints/   ← model weights
    run_config.json
    checkpoint_path.txt
    wandb/

Usage:
  # SDFT full fine-tuning on flask (stage 1):
  python -m src.sdft.run_sdft \\
      --dataset flask \\
      --run_name sdft_full_s1 \\
      --config configs/sdft_full.yaml

  # SDFT with LoRA, continued on feedback-bench (stage 2):
  python -m src.sdft.run_sdft \\
      --dataset feedback_bench \\
      --run_name sdft_lora_s2 \\
      --config configs/sdft_lora.yaml \\
      --resume_from runs/sdft_lora_s1_20250101_120000/checkpoints
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# ── Self-Distillation on path ────────────────────────────────────────────
SD_PATH = Path(__file__).parent.parent.parent / "third_party" / "Self-Distillation"
if str(SD_PATH) not in sys.path:
    sys.path.insert(0, str(SD_PATH))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Patch TRL import paths before loading Self-Distillation trainer
from src.sdft.trl_compat import patch_trl_imports
patch_trl_imports()

from src.data.converters import apply_sdft_format, make_overfit_subset
from src.data.loader import load_all_splits
from src.tracking import finish_run, init_run, make_run_dir
from src.utils import get_logger, load_config

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def _get_device_and_dtype(model_cfg: dict):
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
    return device, device_map, dtype


def _load_model(model_name: str, model_cfg: dict):
    device, device_map, dtype = _get_device_and_dtype(model_cfg)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, device_map=device_map
    )
    if device is not None:
        model = model.to(device)
    return model, dtype


# ---------------------------------------------------------------------------
# Optional PEFT wrapping
# ---------------------------------------------------------------------------

def _maybe_wrap_peft(model, use_peft: bool, lora_cfg: dict):
    if not use_peft:
        return model
    from peft import LoraConfig, TaskType, get_peft_model
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Main SDFT training function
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
    from distil_trainer import DistilTrainer
    from distil_config import DistilConfig

    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    data_cfg  = cfg["data"]
    sdft_cfg  = cfg["sdft"]
    lora_cfg  = sdft_cfg.get("lora", {})

    use_peft = bool(sdft_cfg.get("use_peft", False))
    use_vllm = bool(sdft_cfg.get("use_vllm", False))

    # ── Isolated run directory ────────────────────────────────────────────
    run_dir = make_run_dir(base=runs_base, run_name=run_name)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg["_run"] = {
        "run_name": run_name,
        "dataset": dataset_name,
        "resume_from": resume_from,
        "method": "sdft",
        "use_peft": use_peft,
        "use_vllm": use_vllm,
        "run_dir": str(run_dir),
    }

    # ── W&B ──────────────────────────────────────────────────────────────
    stage = "stage2_continued" if resume_from else "stage1"
    peft_tag = "lora" if use_peft else "full"
    tags = ["sdft", peft_tag, dataset_name, stage]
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
        logger.info(f"Loading model from: {model_name}, use_peft={use_peft}, use_vllm={use_vllm}")

        tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model, _ = _load_model(model_name, model_cfg)
        model = _maybe_wrap_peft(model, use_peft, lora_cfg)

        ref_model, _ = _load_model(model_name, model_cfg)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        splits = load_all_splits(
            flask_train_ratio=data_cfg["flask_train_ratio"],
            feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
            seed=data_cfg["seed"],
        )
        train_ds_raw = splits[dataset_name]["train"]
        logger.info(f"Dataset '{dataset_name}' train split: {len(train_ds_raw)} rows")

        if overfit_subset:
            train_ds_raw = make_overfit_subset(train_ds_raw, n=4, seed=data_cfg["seed"])
            logger.info("Using 4-example overfit subset.")

        train_ds = apply_sdft_format(train_ds_raw)
        logger.info(f"SDFT dataset columns: {train_ds.column_names}")

        # Decide report_to: DistilConfig accepts a list or string
        report_to = "wandb" if wandb_mode != "disabled" else "none"

        grad_accum = int(sdft_cfg.get("num_prompts_per_batch", 32))
        num_epochs = int(sdft_cfg["num_train_epochs"])
        # Approximate total steps for warmup_steps (warmup_ratio is deprecated in transformers v5.2)
        total_steps_approx = (num_epochs * len(train_ds)) // (1 * grad_accum)
        if max_steps is not None and max_steps > 0:
            total_steps_approx = min(total_steps_approx, max_steps)
        warmup_steps = max(1, int(total_steps_approx * 0.1))

        distil_config = DistilConfig(
            seed=int(data_cfg["seed"]),
            use_vllm=use_vllm,
            vllm_mode="colocate",
            vllm_tensor_parallel_size=int(sdft_cfg.get("vllm_tensor_parallel_size", 1)),
            vllm_gpu_memory_utilization=float(sdft_cfg.get("vllm_gpu_memory_utilization", 0.3)),
            vllm_enable_sleep_mode=True,
            learning_rate=float(sdft_cfg["learning_rate"]),
            warmup_steps=warmup_steps,
            lr_scheduler_type="cosine",
            logging_steps=1,
            bf16=torch.cuda.is_available(),
            fp16=False,
            per_device_train_batch_size=1,
            num_generations=8,
            gradient_accumulation_steps=int(sdft_cfg.get("num_prompts_per_batch", 32)),
            max_prompt_length=int(sdft_cfg.get("max_prompt_length", 1024)),
            max_completion_length=int(sdft_cfg.get("max_completion_length", 512)),
            num_train_epochs=int(sdft_cfg["num_train_epochs"]),
            save_steps=100,
            max_grad_norm=1.0,
            report_to=report_to,
            run_name=run_name,
            output_dir=str(ckpt_dir),
            log_completions=False,
            sync_ref_model=True,
            ref_model_sync_steps=1,
            ref_model_mixup_alpha=float(sdft_cfg.get("ref_model_mixup_alpha", 0.01)),
            vllm_importance_sampling_correction=use_vllm,
            num_loss_tokens_to_skip=3,
            max_steps=max_steps if max_steps is not None else -1,
        )

        # Workaround: DistilTrainer expects model.warnings_issued (TRL/transformers internal);
        # SmolLM3 and some other models don't define it. Set it if missing to avoid AttributeError.
        if not hasattr(model, "warnings_issued"):
            model.warnings_issued = {}

        trainer = DistilTrainer(
            model=model,
            ref_model=ref_model,
            args=distil_config,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )

        logger.info("Starting SDFT training ...")
        trainer.train()
        trainer.save_model(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        logger.info(f"SDFT model saved to {ckpt_dir}")

        (run_dir / "checkpoint_path.txt").write_text(str(ckpt_dir))

    finally:
        finish_run()

    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="SDFT training using idanshen/Self-Distillation")
    p.add_argument("--dataset", required=True, choices=["flask", "feedback_bench"])
    p.add_argument("--run_name", required=True,
                   help="Short name for this run (e.g. sdft_full_s1).")
    p.add_argument("--config", default="configs/sdft_full.yaml")
    p.add_argument("--runs_base", default="runs")
    p.add_argument("--resume_from", default=None,
                   help="Path to a previous run's checkpoint dir.")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--overfit_subset", action="store_true")
    p.add_argument("--wandb_mode", default="online",
                   choices=["online", "offline", "disabled"])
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
