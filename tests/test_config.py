"""Phase 1 tests: configuration, directory setup, and security defaults."""

from __future__ import annotations

from src.config import (
    DL_CFG,
    ML_CFG,
    NLP_CFG,
    PROJECT_ROOT,
    RL_CFG,
    ensure_directories,
    get_groq_api_key,
)
from src.utils import set_global_seed


def test_directories_created() -> None:
    """ensure_directories creates all expected project folders."""
    ensure_directories()
    assert (PROJECT_ROOT / "data" / "raw").is_dir()
    assert (PROJECT_ROOT / "data" / "processed").is_dir()
    assert (PROJECT_ROOT / "data" / "kb").is_dir()
    assert (PROJECT_ROOT / "models").is_dir()
    assert (PROJECT_ROOT / "reports" / "figures").is_dir()


def test_configs_and_seed() -> None:
    """Configs expose valid defaults and global seeding runs cleanly."""
    set_global_seed(42)
    assert len(ML_CFG.feature_columns) == 7
    assert DL_CFG.max_classes >= 8
    assert NLP_CFG.top_k >= 1
    assert RL_CFG.episode_days == 120


def test_env_key_not_hardcoded(monkeypatch) -> None:
    """Missing GROQ_API_KEY returns None cleanly for offline mode."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_groq_api_key() is None

