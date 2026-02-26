"""
Phase 4 smoke test: verify eval pipeline on tiny-gpt2 (20 examples per test set).
Does NOT require SmolLM3 download. Just verifies the full pipeline runs end-to-end.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import get_logger, load_config
from src.eval.evaluate import evaluate_split, parse_score, load_model_and_tokenizer
from src.data.loader import load_all_splits
import torch

logger = get_logger("test_eval_structure")

TINY_MODEL = "sshleifer/tiny-gpt2"


def test_score_parser():
    """Unit test parse_score with known inputs."""
    assert parse_score("Score: 3") == 3
    assert parse_score("score:4") == 4
    assert parse_score("The answer is 5.") == 5
    assert parse_score("I think it's a 2 out of 5") == 2
    assert parse_score("4\njustification here") == 4
    assert parse_score("no score here at all XYZ") is None
    logger.info("parse_score unit tests passed.")


def main():
    test_score_parser()

    cfg = load_config("configs/base.yaml")
    data_cfg = cfg["data"]

    # Load test sets
    splits = load_all_splits(
        flask_train_ratio=data_cfg["flask_train_ratio"],
        feedback_bench_train_ratio=data_cfg["feedback_bench_train_ratio"],
        seed=data_cfg["seed"],
    )

    # Load tiny-gpt2 for structural test
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Set minimal chat template
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] + ': ' + message['content'] + '\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )

    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    device = "cpu"  # use CPU for the structural test (tiny model)
    model = model.to(device)
    model.eval()

    for ds_name in ["flask", "feedback_bench"]:
        test_ds = splits[ds_name]["test"]
        logger.info(f"Evaluating {ds_name} test set (first 10 examples) ...")
        # For tiny-gpt2 smoke test, use a short max_length to avoid context overflow
        metrics = evaluate_split(
            model, tokenizer, device, test_ds,
            max_new_tokens=5,
            max_examples=10,
            max_prompt_length=256,
        )
        logger.info(
            f"  {ds_name}: exact={metrics['exact_match']:.3f}  "
            f"within1={metrics['within_one']:.3f}  "
            f"coverage={metrics['coverage']:.3f}  "
            f"n_parsed={metrics['n_parsed']}/{metrics['n_examples']}"
        )
        assert "exact_match" in metrics
        assert "within_one" in metrics
        assert "coverage" in metrics
        assert "results" in metrics
        assert len(metrics["results"]) == 10

    # Save sample output
    Path("results/eval_structure_test").mkdir(parents=True, exist_ok=True)
    with open("results/eval_structure_test/metrics.json", "w") as f:
        json.dump({"checkpoint": TINY_MODEL, "note": "structure test only"}, f, indent=2)

    logger.info("Phase 4 eval structure test PASSED.")
    logger.info("NOTE: Real evaluation must run with SmolLM3-3B on GPU.")


if __name__ == "__main__":
    main()
