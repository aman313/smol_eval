"""
Phase 2 smoke test: verify SFT code structure, data pipeline, trainer setup.
Uses a tiny model (distilgpt2) to avoid needing SmolLM3 download/GPU.
Actual training with SmolLM3-3B must be run on a GPU server.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer, SFTConfig

from src.data.loader import load_all_splits
from src.data.converters import apply_sft_format, make_overfit_subset
from src.utils import get_logger, load_config

logger = get_logger("test_sft_structure")

TINY_MODEL = "sshleifer/tiny-gpt2"  # 2-layer GPT-2, ~1MB, for structural testing only


def format_for_tiny(examples: dict, tokenizer) -> dict:
    texts = []
    for msgs, score in zip(examples["messages"], examples["score"]):
        text = " ".join(m["content"] for m in msgs) + f" Score: {score}"
        texts.append(text[:256])
    return {"text": texts}


def main():
    cfg = load_config("configs/base.yaml")
    data_cfg = cfg["data"]
    sft_cfg = cfg["sft"]
    lora_cfg = sft_cfg["lora"]

    # --- Load + format a tiny dataset subset ---
    splits = load_all_splits(
        flask_train_ratio=data_cfg["flask_train_ratio"],
        feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
        seed=data_cfg["seed"],
    )
    subset = make_overfit_subset(splits["flask"]["train"], n=4, seed=42)
    sft_subset = apply_sft_format(subset)

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted = sft_subset.map(
        lambda ex: format_for_tiny(ex, tokenizer),
        batched=True,
        remove_columns=sft_subset.column_names,
    )
    logger.info(f"Formatted dataset: {len(formatted)} examples, columns={formatted.column_names}")

    # --- Build a LoRA model from tiny-gpt2 ---
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["c_attn"],  # GPT-2-specific
        bias="none",
    )

    training_args = SFTConfig(
        output_dir="checkpoints/sft_structure_test",
        num_train_epochs=1,
        max_steps=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        logging_steps=1,
        save_steps=9999,
        max_length=128,
        report_to="none",
        dataset_text_field="text",
        packing=False,
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=formatted,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )

    logger.info("Starting 3-step training on tiny-gpt2 ...")
    trainer.train()
    trainer.save_model("checkpoints/sft_structure_test")
    tokenizer.save_pretrained("checkpoints/sft_structure_test")

    # Verify checkpoint exists
    assert Path("checkpoints/sft_structure_test/adapter_config.json").exists(), \
        "LoRA adapter_config.json not saved!"
    logger.info("Checkpoint saved with LoRA adapter.")

    # Quick inference
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    loaded = PeftModel.from_pretrained(base, "checkpoints/sft_structure_test")
    enc = tokenizer("Score this response:", return_tensors="pt")
    with torch.no_grad():
        out = loaded.generate(**enc, max_new_tokens=10, do_sample=False)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    logger.info(f"Inference output: {decoded!r}")

    logger.info("Phase 2 SFT structure test PASSED.")
    logger.info("NOTE: Full SmolLM3-3B training must be run on a GPU server.")


if __name__ == "__main__":
    main()
