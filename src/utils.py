"""Shared utilities: seeding, logging, JSON/CSV serialization, and plotting helpers."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PLOT_DPI, RANDOM_SEED


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(data: dict[str, Any] | list[Any], path: Path) -> None:
    """Write JSON data cleanly with UTF-8 encoding and parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    """Load JSON data from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_figure(fig: plt.Figure, path: Path, dpi: int = PLOT_DPI) -> None:
    """Save a matplotlib figure at report-ready DPI and close it to free memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

