"""Shared utilities: config loading, logging setup."""
import yaml
import logging
from pathlib import Path
from typing import Any


def load_config(path: str) -> dict:
    """Load a YAML config file, merging _base if specified."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "_base" in cfg:
        base_path = path.parent / cfg.pop("_base")
        base = load_config(str(base_path))
        cfg = _deep_merge(base, cfg)
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )
    return logging.getLogger(name)
