"""Intent Classification Pipeline: Synthetic farmer queries + TF-IDF + LogisticRegression."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, NLP_CFG, ensure_directories
from src.utils import get_logger, save_figure, save_json, set_global_seed

logger = get_logger(__name__)

INTENTS: tuple[str, ...] = ("disease", "crop", "irrigation", "general")

_DISEASE_TEMPLATES: list[str] = [
    "My {crop} leaves have {symptom}, what disease is this?",
    "How do I treat {disease} on my {crop} plants?",
    "What fungicide should I spray for {symptom} in {crop}?",
    "Brown spots and {symptom} appeared on {crop} foliage after rain",
    "Can you diagnose this leaf photo showing {symptom} on {crop}?",
    "Is {disease} contagious to nearby {crop} rows and how to stop it?",
    "Leaves are curling with {symptom} on young {crop} seedlings",
    "Best organic or chemical control for {disease} in {crop}?",
    "Why are lower {crop} leaves turning yellow with {symptom}?",
    "Uploaded a leaf image of {crop} with {symptom}, please check infection",
]

_CROP_TEMPLATES: list[str] = [
    "Which crop grows best with N={n}, P={p}, K={k} and pH {ph}?",
    "Recommend a suitable crop for {temp}C temperature and {rain}mm rainfall",
    "Soil test shows nitrogen {n}, phosphorus {p}, potassium {k}; what should I plant?",
    "What crop is ideal when humidity is {hum}% and soil pH is {ph}?",
    "Can I grow {crop} if my rainfall is {rain}mm and temperature is {temp}C?",
    "Suggest profitable crops for sandy loam soil with pH {ph} and {rain}mm rain",
    "Best crop recommendation for NPK {n}-{p}-{k} in {temp}C weather",
    "I have {hum}% humidity and {rain}mm annual rain, which crop fits best?",
    "Should I plant rice, maize, or chickpea given pH {ph} and N={n}?",
    "Help me choose a crop based on soil nutrients N={n}, P={p}, K={k}",
]

_IRRIGATION_TEMPLATES: list[str] = [
    "Should I irrigate today if soil moisture is {moist}% and rain forecast is {rain_fc}mm?",
    "How much water should I apply during the {stage} stage of my crop?",
    "Create an irrigation schedule for {crop} over a 120-day season",
    "My soil moisture dropped to {moist}% at {temp}C, do I need heavy watering?",
    "When is the best time to skip watering before rainfall of {rain_fc}mm?",
    "How often should I run drip irrigation in {stage} stage?",
    "Soil moisture is {moist}% right now; light or heavy irrigation?",
    "How can I save irrigation water without hurting {crop} yield?",
    "What is the optimal soil moisture band during {stage}?",
    "Should I water {crop} today when temperature is {temp}C and moisture is {moist}%?",
]

_GENERAL_TEMPLATES: list[str] = [
    "What is Integrated Pest Management and how does crop rotation help?",
    "How do I raise acidic soil pH from {ph} to neutral before sowing?",
    "Explain the difference between nitrogen, phosphorus, and potassium deficiency",
    "What are best practices for maintaining healthy {crop} plants?",
    "How does mulching help prevent soil-borne fungal spores?",
    "When should I apply basal fertilizer versus top dressing in {crop}?",
    "How do I sanitize pruning tools between infected rows?",
    "What are the symptoms of potassium deficiency on leaf margins?",
    "Why is morning drip watering better than evening overhead sprinklers?",
    "Give me general agronomic tips to improve {crop} soil health and yield",
]


def generate_synthetic_queries(
    n_per_intent: int = 50,
    seed: int = NLP_CFG.random_state,
    dest_path: Path = NLP_CFG.queries_path,
) -> pd.DataFrame:
    """Generate ~200 balanced, realistic farmer queries across 4 intents."""
    rng = random.Random(seed)
    crops = ["tomato", "potato", "corn", "rice", "cotton", "chickpea", "banana", "apple"]
    symptoms = [
        "concentric dark rings",
        "white fuzzy mold underneath",
        "small black water-soaked specks",
        "orange powdery rust pustules",
        "yellow halos around necrotic spots",
    ]
    diseases = [
        "early blight",
        "late blight",
        "bacterial spot",
        "common rust",
        "leaf spot",
    ]
    stages = ["seedling", "vegetative", "flowering", "grain-filling", "ripening"]

    rows: list[dict[str, str]] = []
    for _ in range(n_per_intent):
        ctx = {
            "crop": rng.choice(crops),
            "symptom": rng.choice(symptoms),
            "disease": rng.choice(diseases),
            "n": rng.randint(15, 130),
            "p": rng.randint(15, 130),
            "k": rng.randint(15, 200),
            "ph": round(rng.uniform(4.8, 8.0), 1),
            "temp": rng.randint(16, 36),
            "hum": rng.randint(25, 92),
            "rain": rng.randint(35, 250),
            "moist": rng.randint(20, 82),
            "rain_fc": rng.choice([0, 2, 5, 12, 20]),
            "stage": rng.choice(stages),
        }
        rows.append({"query": rng.choice(_DISEASE_TEMPLATES).format(**ctx), "intent": "disease"})
        rows.append({"query": rng.choice(_CROP_TEMPLATES).format(**ctx), "intent": "crop"})
        rows.append({"query": rng.choice(_IRRIGATION_TEMPLATES).format(**ctx), "intent": "irrigation"})
        rows.append({"query": rng.choice(_GENERAL_TEMPLATES).format(**ctx), "intent": "general"})

    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    logger.info("Generated %d labeled farmer queries at %s", len(df), dest_path)
    return df


def _plot_intent_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Farmer Query Intent Classification Confusion Matrix", fontsize=12)
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    save_figure(fig, out_path)


def train_and_evaluate_intent_classifier(
    seed: int = NLP_CFG.random_state,
    n_per_intent: int = 50,
) -> dict[str, Any]:
    """Train TF-IDF + LogisticRegression intent classifier and save metrics & plots."""
    ensure_directories()
    set_global_seed(seed)

    df = generate_synthetic_queries(n_per_intent=n_per_intent, seed=seed, dest_path=NLP_CFG.queries_path)
    X = df["query"].astype(str).values
    y = df["intent"].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=3000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.0,
                    random_state=seed,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    _plot_intent_confusion_matrix(
        y_test,
        y_pred,
        list(INTENTS),
        FIGURES_DIR / "nlp_intent_confusion_matrix.png",
    )

    metrics: dict[str, Any] = {
        "num_queries": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "intents": list(INTENTS),
        "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
        "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "per_intent": {
            intent: {
                "precision": round(float(report[intent]["precision"]), 4),
                "recall": round(float(report[intent]["recall"]), 4),
                "f1": round(float(report[intent]["f1-score"]), 4),
            }
            for intent in INTENTS
            if intent in report
        },
    }

    joblib.dump(pipeline, NLP_CFG.intent_model_path)
    save_json(metrics, NLP_CFG.intent_metrics_path)
    logger.info(
        "Intent classifier saved to %s | Test Acc=%.4f, Macro-F1=%.4f",
        NLP_CFG.intent_model_path,
        test_acc,
        test_f1,
    )
    return metrics


_CACHED_INTENT_MODEL: Pipeline | None = None


def load_intent_classifier() -> Pipeline:
    """Load persisted intent classifier, training it on first use if needed."""
    global _CACHED_INTENT_MODEL
    if _CACHED_INTENT_MODEL is None:
        if not NLP_CFG.intent_model_path.exists():
            train_and_evaluate_intent_classifier()
        _CACHED_INTENT_MODEL = joblib.load(NLP_CFG.intent_model_path)
    return _CACHED_INTENT_MODEL


def classify_intent(query: str) -> dict[str, Any]:
    """Predict intent label and per-class probabilities for a farmer query."""
    model = load_intent_classifier()
    probs = model.predict_proba([query])[0]
    classes = list(model.classes_)
    best_idx = int(np.argmax(probs))
    return {
        "intent": str(classes[best_idx]),
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, probs)},
    }


if __name__ == "__main__":
    train_and_evaluate_intent_classifier()

