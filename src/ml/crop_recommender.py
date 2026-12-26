"""Crop Recommendation ML Pipeline: RandomForest vs XGBoost with 5-fold CV."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, ML_CFG, ensure_directories
from src.utils import get_logger, save_csv, save_figure, save_json, set_global_seed

logger = get_logger(__name__)

# Agronomic parameter profiles (mean, std) for synthetic fallback:
# (N, P, K, temperature, humidity, ph, rainfall)
_CROP_PROFILES: dict[str, tuple[tuple[float, float], ...]] = {
    "rice": ((80, 12), (48, 8), (40, 6), (23.7, 2.0), (82.3, 3.0), (6.4, 0.5), (236, 30)),
    "maize": ((78, 12), (48, 8), (20, 4), (22.4, 2.5), (65.1, 6.0), (6.2, 0.4), (85, 15)),
    "chickpea": ((40, 8), (68, 10), (80, 10), (18.9, 2.0), (16.9, 3.0), (7.3, 0.5), (80, 12)),
    "kidneybeans": ((21, 5), (68, 8), (20, 4), (20.1, 2.0), (21.6, 3.0), (5.7, 0.3), (106, 18)),
    "pigeonpeas": ((21, 5), (68, 8), (20, 4), (27.7, 3.0), (48.1, 6.0), (5.8, 0.5), (149, 25)),
    "mothbeans": ((21, 5), (48, 8), (20, 4), (28.2, 2.5), (53.2, 6.0), (6.8, 0.6), (51, 12)),
    "mungbean": ((21, 5), (48, 8), (20, 4), (28.5, 2.0), (85.5, 4.0), (6.7, 0.4), (48, 10)),
    "blackgram": ((40, 8), (68, 8), (19, 4), (29.9, 2.0), (65.1, 5.0), (7.1, 0.4), (68, 10)),
    "lentil": ((19, 5), (68, 8), (19, 4), (24.5, 3.0), (64.8, 5.0), (6.9, 0.4), (46, 10)),
    "pomegranate": ((19, 5), (19, 5), (40, 6), (21.8, 2.5), (90.1, 3.0), (6.4, 0.4), (108, 15)),
    "banana": ((100, 12), (82, 10), (50, 6), (27.4, 2.0), (80.4, 4.0), (6.0, 0.3), (105, 15)),
    "mango": ((20, 5), (27, 6), (30, 5), (31.2, 2.5), (50.2, 5.0), (5.8, 0.5), (95, 15)),
    "grapes": ((23, 6), (132, 12), (200, 15), (23.8, 4.0), (81.9, 4.0), (6.0, 0.4), (70, 12)),
    "watermelon": ((99, 12), (17, 5), (50, 6), (25.6, 2.0), (85.2, 4.0), (6.5, 0.3), (51, 10)),
    "muskmelon": ((100, 12), (18, 5), (50, 6), (28.7, 2.0), (92.3, 3.0), (6.4, 0.3), (24, 6)),
    "apple": ((21, 5), (134, 12), (200, 15), (22.6, 2.0), (92.3, 3.0), (5.9, 0.3), (113, 15)),
    "orange": ((20, 5), (17, 5), (10, 3), (22.8, 3.0), (92.2, 3.0), (7.0, 0.5), (110, 15)),
    "papaya": ((50, 10), (59, 8), (50, 6), (33.7, 3.5), (92.4, 3.0), (6.7, 0.4), (143, 25)),
    "coconut": ((22, 5), (17, 5), (31, 5), (27.4, 2.0), (94.8, 3.0), (6.0, 0.4), (176, 25)),
    "cotton": ((118, 12), (46, 8), (20, 4), (24.0, 2.0), (79.8, 4.0), (6.9, 0.4), (80, 15)),
    "jute": ((78, 12), (47, 8), (40, 6), (25.0, 2.0), (79.6, 5.0), (6.7, 0.4), (175, 22)),
    "coffee": ((101, 12), (29, 6), (30, 5), (25.5, 2.0), (58.9, 5.0), (6.8, 0.4), (158, 22)),
}

_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 150.0),
    "P": (5.0, 150.0),
    "K": (5.0, 210.0),
    "temperature": (8.0, 44.0),
    "humidity": (14.0, 100.0),
    "ph": (3.5, 9.5),
    "rainfall": (20.0, 300.0),
}


def generate_synthetic_crop_dataset(
    dest_path: Path,
    samples_per_crop: int = 100,
    seed: int = ML_CFG.random_state,
) -> pd.DataFrame:
    """Generate a realistic synthetic Crop Recommendation dataset as a fallback."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    cols = ML_CFG.feature_columns

    for crop, stats in _CROP_PROFILES.items():
        for _ in range(samples_per_crop):
            row: dict[str, Any] = {}
            for col, (mean, std) in zip(cols, stats):
                lo, hi = _FEATURE_BOUNDS[col]
                val = float(np.clip(rng.normal(mean, std), lo, hi))
                row[col] = round(val, 2)
            row["label"] = crop
            rows.append(row)

    df = pd.DataFrame(rows)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    logger.warning(
        "Generated synthetic fallback crop dataset (%d rows, %d crops) at %s",
        len(df),
        df["label"].nunique(),
        dest_path,
    )
    return df


def load_or_fetch_crop_dataset(
    dest_path: Path = ML_CFG.dataset_path,
    allow_download: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load the Crop Recommendation CSV, downloading from Kaggle or synthesizing fallback."""
    expected = set(ML_CFG.feature_columns) | {"label"}
    if dest_path.exists() and dest_path.stat().st_size > 0:
        df = pd.read_csv(dest_path)
        if expected.issubset(df.columns):
            source = "cached_csv"
            return df, source

    if allow_download:
        try:
            import kagglehub

            downloaded_dir = Path(
                kagglehub.dataset_download("atharvaingle/crop-recommendation-dataset")
            )
            csv_files = list(downloaded_dir.glob("*.csv"))
            if csv_files:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(csv_files[0], dest_path)
                df = pd.read_csv(dest_path)
                if expected.issubset(df.columns):
                    logger.info("Downloaded Kaggle Crop Recommendation dataset to %s", dest_path)
                    return df, "kaggle"
        except Exception as exc:
            logger.warning("Kaggle crop dataset download unavailable (%s). Using synthetic fallback.", exc)

    df = generate_synthetic_crop_dataset(dest_path)
    return df, "synthetic_fallback"


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Plot and save a normalized confusion matrix heatmap at 300 DPI."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGn",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(f"Crop Recommendation Confusion Matrix ({model_name})", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Crop", fontsize=11)
    ax.set_ylabel("True Crop", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    save_figure(fig, out_path)


def _plot_feature_importance(
    importances: dict[str, np.ndarray],
    feature_names: list[str],
    out_path: Path,
) -> None:
    """Plot feature importances for RandomForest and XGBoost side by side."""
    df_imp = pd.DataFrame({"feature": feature_names})
    for name, vals in importances.items():
        df_imp[name] = vals / np.sum(vals)

    df_melted = df_imp.melt(id_vars="feature", var_name="Model", value_name="Importance")
    order = (
        df_melted.groupby("feature")["Importance"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=df_melted, x="Importance", y="feature", hue="Model", order=order, ax=ax)
    ax.set_title("Soil & Weather Feature Importance (Normalized)", fontsize=13)
    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("Feature")
    ax.legend(title="Model")
    save_figure(fig, out_path)


def _plot_model_comparison(results: list[dict[str, Any]], out_path: Path) -> None:
    """Plot CV and Test accuracy / macro-F1 comparison bar chart."""
    rows = []
    for res in results:
        rows.append({"Model": res["model"], "Metric": "CV Accuracy", "Score": res["cv_accuracy_mean"]})
        rows.append({"Model": res["model"], "Metric": "CV Macro-F1", "Score": res["cv_f1_macro_mean"]})
        rows.append({"Model": res["model"], "Metric": "Test Accuracy", "Score": res["test_accuracy"]})
        rows.append({"Model": res["model"], "Metric": "Test Macro-F1", "Score": res["test_f1_macro"]})

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=pd.DataFrame(rows), x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Crop Recommender Model Comparison (5-Fold CV & Test)", fontsize=13)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    save_figure(fig, out_path)


def train_and_evaluate_crop_models(
    allow_download: bool = True,
    seed: int = ML_CFG.random_state,
) -> dict[str, Any]:
    """Train RandomForest and XGBoost, evaluate with 5-fold CV, and persist the best model."""
    ensure_directories()
    set_global_seed(seed)

    df, dataset_source = load_or_fetch_crop_dataset(ML_CFG.dataset_path, allow_download=allow_download)
    features = list(ML_CFG.feature_columns)
    X = df[features].astype(float)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].astype(str))
    class_names = le.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ML_CFG.test_size, stratify=y, random_state=seed
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            eval_metric="mlogloss",
            n_jobs=4,
        ),
    }

    cv = StratifiedKFold(n_splits=ML_CFG.cv_folds, shuffle=True, random_state=seed)
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    test_preds: dict[str, np.ndarray] = {}
    importances: dict[str, np.ndarray] = {}

    for name, clf in candidates.items():
        cv_scores = cross_validate(
            clf,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        test_f1 = float(f1_score(y_test, y_pred, average="macro"))

        fitted_models[name] = clf
        test_preds[name] = y_pred
        importances[name] = np.asarray(clf.feature_importances_, dtype=float)

        record = {
            "model": name,
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
            "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1_macro": round(test_f1, 4),
        }
        results.append(record)
        logger.info(
            "%s -> CV Acc: %.4f, CV F1: %.4f, Test Acc: %.4f, Test F1: %.4f",
            name,
            record["cv_accuracy_mean"],
            record["cv_f1_macro_mean"],
            record["test_accuracy"],
            record["test_f1_macro"],
        )

    best_record = max(results, key=lambda r: (r["test_f1_macro"], r["test_accuracy"]))
    best_name = best_record["model"]
    best_model = fitted_models[best_name]

    # Save figures
    _plot_confusion_matrix(
        y_test,
        test_preds[best_name],
        class_names,
        best_name,
        FIGURES_DIR / "ml_confusion_matrix.png",
    )
    _plot_feature_importance(
        importances, features, FIGURES_DIR / "ml_feature_importance.png"
    )
    _plot_model_comparison(results, FIGURES_DIR / "ml_model_comparison.png")

    feature_importance_table = {
        feat: round(float(val), 4)
        for feat, val in zip(
            features, importances[best_name] / np.sum(importances[best_name])
        )
    }

    summary: dict[str, Any] = {
        "dataset_source": dataset_source,
        "num_rows": int(len(df)),
        "num_classes": int(len(class_names)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": ML_CFG.cv_folds,
        "best_model": best_name,
        "models": results,
        "best_feature_importance": feature_importance_table,
    }

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "label_encoder": le,
        "feature_columns": features,
        "dataset_source": dataset_source,
        "metrics": summary,
    }
    joblib.dump(artifact, ML_CFG.model_path)
    save_json(summary, ML_CFG.metrics_json_path)
    save_csv(pd.DataFrame(results), ML_CFG.metrics_csv_path)
    logger.info("Saved best crop recommender (%s) to %s", best_name, ML_CFG.model_path)
    return summary


_CACHED_ML_ARTIFACT: dict[str, Any] | None = None


def load_crop_recommender() -> dict[str, Any]:
    """Load the persisted crop recommender bundle, training if not present."""
    global _CACHED_ML_ARTIFACT
    if _CACHED_ML_ARTIFACT is None:
        if not ML_CFG.model_path.exists():
            train_and_evaluate_crop_models(allow_download=False)
        _CACHED_ML_ARTIFACT = joblib.load(ML_CFG.model_path)
    return _CACHED_ML_ARTIFACT


def predict_crop(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    top_k: int = 3,
) -> dict[str, Any]:
    """Recommend the best crop and top-k alternatives from soil and weather inputs."""
    bundle = load_crop_recommender()
    model = bundle["model"]
    le: LabelEncoder = bundle["label_encoder"]
    cols: list[str] = bundle["feature_columns"]

    row = pd.DataFrame(
        [
            {
                "N": float(N),
                "P": float(P),
                "K": float(K),
                "temperature": float(temperature),
                "humidity": float(humidity),
                "ph": float(ph),
                "rainfall": float(rainfall),
            }
        ],
        columns=cols,
    )
    probs = model.predict_proba(row)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]
    top_predictions = [
        {"crop": str(le.inverse_transform([idx])[0]), "probability": round(float(probs[idx]), 4)}
        for idx in top_indices
    ]

    return {
        "recommended_crop": top_predictions[0]["crop"],
        "confidence": top_predictions[0]["probability"],
        "top_k": top_predictions,
        "model_used": bundle["model_name"],
        "inputs": row.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    train_and_evaluate_crop_models(allow_download=True)

