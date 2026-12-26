"""Generate reports/RESULTS.md summarizing all evaluated ML, DL, NLP, and RL metrics."""

from __future__ import annotations

from pathlib import Path

from src.config import DL_CFG, ML_CFG, NLP_CFG, REPORTS_DIR, RL_CFG
from src.utils import get_logger, load_json

logger = get_logger(__name__)


def generate_results_markdown(out_path: Path | None = None) -> Path:
    """Compile all JSON metrics from reports/ into a structured markdown report."""
    target = out_path or (REPORTS_DIR / "RESULTS.md")
    lines: list[str] = [
        "# AgriMind — Experimental Evaluation Results",
        "",
        "This report is auto-generated from persisted evaluation artifacts in `reports/`.",
        "",
    ]

    # 1. ML Crop Recommendation
    if ML_CFG.metrics_json_path.exists():
        ml = load_json(ML_CFG.metrics_json_path)
        lines.extend(
            [
                "## 1. Crop Recommendation (Classical ML)",
                f"- **Dataset Source:** `{ml['dataset_source']}` ({ml['num_rows']} samples, {ml['num_classes']} crop classes)",
                f"- **Split & CV:** 80/20 stratified train/test ({ml['train_rows']}/{ml['test_rows']}), {ml['cv_folds']}-fold stratified CV",
                f"- **Selected Best Model:** **{ml['best_model']}**",
                "",
                "| Model | CV Accuracy (Mean ± Std) | CV Macro-F1 (Mean ± Std) | Test Accuracy | Test Macro-F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for m in ml["models"]:
            lines.append(
                f"| {m['model']} | {m['cv_accuracy_mean']:.4f} ± {m['cv_accuracy_std']:.4f} "
                f"| {m['cv_f1_macro_mean']:.4f} ± {m['cv_f1_macro_std']:.4f} "
                f"| {m['test_accuracy']:.4f} | {m['test_f1_macro']:.4f} |"
            )
        lines.extend(
            [
                "",
                "**Top Feature Importances (Best Model):** "
                + ", ".join(f"`{k}`={v:.4f}" for k, v in ml["best_feature_importance"].items()),
                "",
                "- Figures: `reports/figures/ml_confusion_matrix.png`, `reports/figures/ml_feature_importance.png`, `reports/figures/ml_model_comparison.png`",
                "",
            ]
        )

    # 2. DL Plant Disease CNN
    if DL_CFG.metrics_json_path.exists():
        dl = load_json(DL_CFG.metrics_json_path)
        lines.extend(
            [
                "## 2. Leaf Disease Diagnosis (Deep Learning + Grad-CAM)",
                f"- **Dataset Source:** `{dl['dataset_source']}` ({dl['num_classes']} classes, "
                f"Train={dl['train_samples']}, Val={dl['val_samples']}, Test={dl['test_samples']})",
                f"- **Backbone:** `{dl['backbone']}` (epochs trained: {dl['epochs_trained']})",
                f"- **Overall Test Accuracy:** `{dl['test_accuracy']:.4f}` | **Test Macro-F1:** `{dl['test_macro_f1']:.4f}`",
                "",
                "| Class | Precision | Recall | F1-Score | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in dl["per_class_metrics"]:
            lines.append(
                f"| {row['class_name']} | {row['precision']:.4f} | {row['recall']:.4f} "
                f"| {row['f1_score']:.4f} | {row['support']} |"
            )
        lines.extend(
            [
                "",
                "- Figures: `reports/figures/dl_training_curves.png`, `reports/figures/dl_confusion_matrix.png`, `reports/figures/dl_gradcam_samples.png`",
                "",
            ]
        )

    # 3. NLP Intent & RAG
    if NLP_CFG.intent_metrics_path.exists():
        nlp = load_json(NLP_CFG.intent_metrics_path)
        lines.extend(
            [
                "## 3. Farmer Query Intent Classification & FAISS RAG",
                f"- **Intent Dataset:** {nlp['num_queries']} synthetic labeled queries "
                f"(Train={nlp['train_size']}, Test={nlp['test_size']})",
                f"- **5-Fold CV Accuracy:** `{nlp['cv_accuracy_mean']:.4f}` | **CV Macro-F1:** `{nlp['cv_f1_macro_mean']:.4f}`",
                f"- **Held-out Test Accuracy:** `{nlp['test_accuracy']:.4f}` | **Test Macro-F1:** `{nlp['test_macro_f1']:.4f}`",
                "",
                "| Intent | Precision | Recall | F1-Score |",
                "|---|---:|---:|---:|",
            ]
        )
        for intent, vals in nlp["per_intent"].items():
            lines.append(
                f"| `{intent}` | {vals['precision']:.4f} | {vals['recall']:.4f} | {vals['f1']:.4f} |"
            )
        lines.append("")

    if NLP_CFG.rag_metrics_path.exists():
        rag = load_json(NLP_CFG.rag_metrics_path)
        k = rag["top_k"]
        lines.extend(
            [
                f"### FAISS Knowledge Base Retrieval (`{rag['embedding_model']}`)",
                f"- **Indexed Notes:** {rag['num_notes']} markdown files -> {rag['num_chunks']} chunks (dim={rag['embedding_dim']})",
                f"- **Recall@{k}:** `{rag[f'recall_at_{k}']:.4f}` | **MRR@{k}:** `{rag[f'mrr_at_{k}']:.4f}` (on {rag['num_eval_queries']} curated queries)",
                "- Figure: `reports/figures/nlp_intent_confusion_matrix.png`",
                "",
            ]
        )

    # 4. RL Irrigation Scheduling
    if RL_CFG.metrics_json_path.exists():
        rl = load_json(RL_CFG.metrics_json_path)
        lines.extend(
            [
                "## 4. Smart Irrigation Scheduling (Reinforcement Learning)",
                f"- **Evaluation Protocol:** {rl['eval_episodes']} seeded {rl['episode_days']}-day stochastic weather episodes",
                "",
                "| Policy | Mean Reward ± Std | Mean Water Used (mm) | Water Saved vs Fixed (%) | Healthy Moisture Days (%) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for p in rl["policies"]:
            lines.append(
                f"| {p['policy']} | {p['mean_reward']:.2f} ± {p['std_reward']:.2f} "
                f"| {p['mean_water_mm']:.1f} | {p['water_saved_vs_fixed_pct']:+.2f}% "
                f"| {p['mean_healthy_day_pct']:.1f}% |"
            )
        lines.extend(
            [
                "",
                "- Figures: `reports/figures/rl_training_curves.png`, `reports/figures/rl_water_comparison.png`, `reports/figures/rl_trajectory_sample.png`",
                "",
            ]
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Generated consolidated report at %s", target)
    return target


if __name__ == "__main__":
    generate_results_markdown()

