"""
Phase 3 smoke test: verify SDFT code structure and trainer instantiation.
- Checks all imports resolve (Self-Distillation submodule on path).
- Converts glider data to idanshen format.
- Instantiates DistilTrainer with tiny-gpt2 (no GPU required).
- Runs 2 steps to confirm forward/backward works.
Actual SmolLM3-3B SDFT must be run on a GPU server.
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

SD_PATH = Path(__file__).parent.parent / "third_party" / "Self-Distillation"
sys.path.insert(0, str(SD_PATH))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.sdft.trl_compat import patch_trl_imports
patch_trl_imports()

from src.data.loader import load_all_splits
from src.data.converters import apply_sdft_format, make_overfit_subset
from src.utils import get_logger, load_config

logger = get_logger("test_sdft_structure")

TINY_MODEL = "sshleifer/tiny-gpt2"


def main():
    # 1. Verify Self-Distillation imports
    from distil_trainer import DistilTrainer
    from distil_config import DistilConfig
    logger.info("Self-Distillation imports OK.")

    cfg = load_config("configs/base.yaml")
    data_cfg = cfg["data"]

    # 2. Load + convert 4-example subset
    splits = load_all_splits(
        flask_train_ratio=data_cfg["flask_train_ratio"],
        feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
        seed=data_cfg["seed"],
    )
    subset = make_overfit_subset(splits["flask"]["train"], n=4, seed=42)
    train_ds = apply_sdft_format(subset)
    logger.info(f"SDFT dataset: {len(train_ds)} examples, columns={train_ds.column_names}")

    # Verify required columns are present
    assert "prompt" in train_ds.column_names
    assert "teacher_prompt" in train_ds.column_names
    assert "score" in train_ds.column_names
    logger.info("Column check passed.")

    # Spot-check example structure
    ex = train_ds[0]
    assert isinstance(ex["prompt"], list) and ex["prompt"][0]["role"] == "user"
    assert isinstance(ex["teacher_prompt"], list) and ex["teacher_prompt"][0]["role"] == "user"
    assert "Example Response" in ex["teacher_prompt"][0]["content"], \
        "teacher_prompt should contain golden example"
    logger.info(f"Example score: {ex['score']!r}")
    logger.info(f"teacher_prompt contains golden score: {'Example Response' in ex['teacher_prompt'][0]['content']}")

    # 3. Instantiate tiny-gpt2 + DistilTrainer for structural test
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # tiny-gpt2 has no chat template; set a minimal one so DistilTrainer works
    if tokenizer.chat_template is None:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{ message['role'] + ': ' + message['content'] + '\n' }}"
            "{% endfor %}"
        )

    model     = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    ref_model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    distil_config = DistilConfig(
        seed=42,
        use_vllm=False,   # HF generate path
        learning_rate=2e-5,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        bf16=False,
        fp16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,   # must be divisible by num_generations (8)
        num_generations=8,
        max_prompt_length=128,
        max_completion_length=32,
        num_train_epochs=1,
        save_steps=9999,
        max_grad_norm=1.0,
        report_to="none",
        output_dir="checkpoints/sdft_structure_test",
        log_completions=False,
        sync_ref_model=True,
        ref_model_sync_steps=1,
        ref_model_mixup_alpha=0.01,
        vllm_importance_sampling_correction=False,
        num_loss_tokens_to_skip=3,
        max_steps=2,
    )

    trainer = DistilTrainer(
        model=model,
        ref_model=ref_model,
        args=distil_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    logger.info("DistilTrainer instantiated successfully.")

    logger.info("Running 2 training steps ...")
    trainer.train()
    logger.info("2-step SDFT training complete.")

    # 4. Verify optional PEFT wrapping
    from peft import LoraConfig, TaskType, get_peft_model
    model2 = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8,
        target_modules=["c_attn"], bias="none",
    )
    peft_model = get_peft_model(model2, lora_cfg)
    peft_model.print_trainable_parameters()
    logger.info("PEFT wrapping check passed.")

    logger.info("Phase 3 SDFT structure test PASSED.")
    logger.info("NOTE: Full SmolLM3-3B SDFT must be run on a GPU server.")


if __name__ == "__main__":
    main()
