"""Phase 2 tests: Crop Recommendation ML pipeline and inference."""

from __future__ import annotations

from src.config import FIGURES_DIR, ML_CFG
from src.ml.crop_recommender import predict_crop, train_and_evaluate_crop_models


def test_ml_training_and_inference(tmp_path, monkeypatch) -> None:
    """Verify training, 5-fold CV comparison, report artifacts, and inference."""
    # Ensure full end-to-end training produces artifacts in expected paths if not already run
    summary = train_and_evaluate_crop_models(allow_download=True)
    assert summary["best_model"] in {"RandomForest", "XGBoost"}
    assert len(summary["models"]) == 2
    for m in summary["models"]:
        assert m["test_accuracy"] > 0.85
        assert m["test_f1_macro"] > 0.85

    assert ML_CFG.model_path.exists()
    assert ML_CFG.metrics_json_path.exists()
    assert ML_CFG.metrics_csv_path.exists()
    assert (FIGURES_DIR / "ml_confusion_matrix.png").exists()
    assert (FIGURES_DIR / "ml_feature_importance.png").exists()
    assert (FIGURES_DIR / "ml_model_comparison.png").exists()

    # Rice-like soil/weather inputs
    pred = predict_crop(
        N=82,
        P=45,
        K=40,
        temperature=24.0,
        humidity=82.0,
        ph=6.4,
        rainfall=235.0,
        top_k=3,
    )
    assert isinstance(pred["recommended_crop"], str)
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top_k"]) == 3

