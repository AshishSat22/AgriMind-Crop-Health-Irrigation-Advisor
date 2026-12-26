"""Phase 3 tests: PlantVillage CNN training, evaluation artifacts, and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

from src.config import DL_CFG, FIGURES_DIR
from src.dl.disease_cnn import predict_disease, train_and_evaluate_disease_cnn


def test_dl_training_and_gradcam() -> None:
    """Verify Disease CNN trains, saves plots/metrics, and generates Grad-CAM overlays."""
    summary = train_and_evaluate_disease_cnn(allow_download=False, epochs=5)
    assert summary["num_classes"] >= 8
    assert summary["test_accuracy"] >= 0.65
    assert DL_CFG.model_path.exists()
    assert DL_CFG.metrics_json_path.exists()
    assert DL_CFG.metrics_csv_path.exists()
    assert (FIGURES_DIR / "dl_training_curves.png").exists()
    assert (FIGURES_DIR / "dl_confusion_matrix.png").exists()
    assert (FIGURES_DIR / "dl_gradcam_samples.png").exists()

    # Run inference + Grad-CAM on a sample image from the prepared dataset
    sample_dir = next(p for p in DL_CFG.dataset_dir.iterdir() if p.is_dir())
    sample_img = next(p for p in sample_dir.iterdir() if p.is_file())
    res = predict_disease(sample_img, with_gradcam=True)
    assert res["predicted_class"] in summary["class_names"]
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["gradcam_image"] is not None

