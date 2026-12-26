"""Central configuration and path management for AgriMind."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Base paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
KB_DIR: Path = DATA_DIR / "kb"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Load environment variables from .env in project root (never hardcode secrets)
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

# Reproducibility
RANDOM_SEED: int = 42

# Plot styling
PLOT_DPI: int = 300

# LLM Settings (loaded strictly from environment)
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_groq_api_key() -> str | None:
    """Return GROQ_API_KEY from environment if set and non-empty, else None."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    return key if key else None


def is_online_llm_available() -> bool:
    """Return True when a Groq API key is configured."""
    return get_groq_api_key() is not None


@dataclass(frozen=True)
class MLConfig:
    """Configuration for the Crop Recommendation ML pipeline."""

    dataset_path: Path = RAW_DATA_DIR / "crop_recommendation.csv"
    model_path: Path = MODELS_DIR / "crop_recommender.joblib"
    metrics_json_path: Path = REPORTS_DIR / "ml_metrics.json"
    metrics_csv_path: Path = REPORTS_DIR / "ml_metrics.csv"
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = RANDOM_SEED
    feature_columns: tuple[str, ...] = (
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    )


@dataclass(frozen=True)
class DLConfig:
    """Configuration for the Plant Disease CNN & Grad-CAM pipeline."""

    dataset_dir: Path = RAW_DATA_DIR / "plantvillage"
    model_path: Path = MODELS_DIR / "disease_cnn.pt"
    class_map_path: Path = MODELS_DIR / "disease_classes.json"
    metrics_json_path: Path = REPORTS_DIR / "dl_metrics.json"
    metrics_csv_path: Path = REPORTS_DIR / "dl_per_class_f1.csv"
    image_size: int = 160
    batch_size: int = 16
    epochs: int = 8
    learning_rate: float = 3e-4
    patience: int = 3
    max_classes: int = 8
    synthetic_samples_per_class: int = 40
    backbone: str = "mobilenet_v2"
    random_state: int = RANDOM_SEED


@dataclass(frozen=True)
class NLPConfig:
    """Configuration for Intent Classification and FAISS RAG."""

    queries_path: Path = PROCESSED_DATA_DIR / "farmer_queries.csv"
    intent_model_path: Path = MODELS_DIR / "intent_classifier.joblib"
    intent_metrics_path: Path = REPORTS_DIR / "nlp_intent_metrics.json"
    rag_index_path: Path = MODELS_DIR / "kb_faiss.index"
    rag_metadata_path: Path = MODELS_DIR / "kb_metadata.json"
    rag_metrics_path: Path = REPORTS_DIR / "rag_metrics.json"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 3
    chunk_size: int = 500
    chunk_overlap: int = 80
    random_state: int = RANDOM_SEED


@dataclass(frozen=True)
class RLConfig:
    """Configuration for IrrigationEnv and SB3 PPO/DQN training."""

    ppo_model_path: Path = MODELS_DIR / "ppo_irrigation.zip"
    dqn_model_path: Path = MODELS_DIR / "dqn_irrigation.zip"
    metrics_json_path: Path = REPORTS_DIR / "rl_metrics.json"
    metrics_csv_path: Path = REPORTS_DIR / "rl_comparison.csv"
    episode_days: int = 120
    total_timesteps: int = 30_000
    eval_episodes: int = 100
    random_state: int = RANDOM_SEED


ML_CFG = MLConfig()
DL_CFG = DLConfig()
NLP_CFG = NLPConfig()
RL_CFG = RLConfig()


def ensure_directories() -> None:
    """Create all project runtime directories if they do not exist."""
    for path in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        KB_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)

