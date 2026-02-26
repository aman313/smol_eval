"""Phase 0 verification: load config, check SmolLM3 tokenizer + chat template."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils import load_config, get_logger

logger = get_logger("verify_env")


def main():
    cfg = load_config("configs/base.yaml")
    model_name = cfg["model"]["name"]
    logger.info(f"Config loaded. Model: {model_name}")

    logger.info("Loading tokenizer...")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    logger.info(f"Tokenizer loaded: vocab_size={tok.vocab_size}")

    sample = [{"role": "user", "content": "Rate the following response on a scale of 1-5."}]
    formatted = tok.apply_chat_template(sample, tokenize=False, add_generation_prompt=True)
    logger.info(f"Chat template sample:\n{formatted}")
    logger.info("Phase 0 verification PASSED.")


if __name__ == "__main__":
    main()
