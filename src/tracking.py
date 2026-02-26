"""
Experiment tracking helpers (W&B).

Every run (SFT, SDFT, or eval) calls `init_run()` at startup to:
  - Create an isolated run directory: runs/<run_name>_<timestamp>/
  - Initialise a W&B run tagged with method, dataset, and stage.
  - Persist the full resolved config as run_config.json inside the run dir.

Then:
  - Training scripts pass `report_to="wandb"` to their trainer.
  - The eval script calls `log_eval_metrics()` to push final scores to W&B.
  - Call `finish_run()` at the end.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.utils import get_logger

logger = get_logger(__name__)

_wandb_run = None  # module-level handle so finish_run() can close it


def make_run_dir(base: str = "runs", run_name: str = "run") -> Path:
    """
    Create an isolated run directory:  <base>/<run_name>_<YYYYMMDD_HHMMSS>/
    Returns the Path object (directory is created immediately).
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]  # YYYYmmdd_HHMMSS_mmm (ms precision)
    run_dir = Path(base) / f"{run_name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def init_run(
    run_dir: Path,
    run_name: str,
    cfg: dict,
    tags: Optional[list[str]] = None,
    project: str = "smol_eval",
    wandb_mode: str = "online",
) -> Optional[Any]:
    """
    Initialise W&B for a training or eval run.

    Args:
        run_dir:    Isolated run directory (already created by make_run_dir).
        run_name:   Human-readable name for the W&B run.
        cfg:        Resolved config dict (will be saved as run_config.json).
        tags:       Optional list of tags e.g. ["sft", "flask", "stage1"].
        project:    W&B project name.
        wandb_mode: "online" | "offline" | "disabled".

    Returns:
        wandb run object (or None if W&B is disabled / not installed).
    """
    global _wandb_run

    # Save config to run dir for reproducibility
    config_path = run_dir / "run_config.json"
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    logger.info(f"Run config saved to {config_path}")

    if wandb_mode == "disabled":
        logger.info("W&B disabled (wandb_mode=disabled)")
        return None

    try:
        import wandb
    except ImportError:
        logger.warning("wandb not installed; skipping W&B logging. Install with: pip install wandb")
        return None

    _wandb_run = wandb.init(
        project=project,
        name=run_name,
        dir=str(run_dir),
        config=cfg,
        tags=tags or [],
        mode=wandb_mode,
        reinit=True,
    )
    logger.info(f"W&B run initialised: {_wandb_run.url if wandb_mode == 'online' else run_name}")
    return _wandb_run


def log_eval_metrics(metrics: dict, step: Optional[int] = None) -> None:
    """Log evaluation metrics to the active W&B run (no-op if not active)."""
    if _wandb_run is None:
        return
    try:
        import wandb
        flat = {}
        for ds_name, ds_metrics in metrics.items():
            if isinstance(ds_metrics, dict):
                for k, v in ds_metrics.items():
                    flat[f"eval/{ds_name}/{k}"] = v
            elif ds_name not in ("checkpoint",):
                flat[f"eval/{ds_name}"] = ds_metrics
        if step is not None:
            wandb.log(flat, step=step)
        else:
            wandb.log(flat)
    except Exception as e:
        logger.warning(f"W&B log_eval_metrics failed: {e}")


def finish_run() -> None:
    """Finish the active W&B run."""
    global _wandb_run
    if _wandb_run is not None:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass
        _wandb_run = None
