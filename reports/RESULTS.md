# AgriMind — Experimental Evaluation Results

This report is auto-generated from persisted evaluation artifacts in `reports/`.

## 1. Crop Recommendation (Classical ML)
- **Dataset Source:** `cached_csv` (2200 samples, 22 crop classes)
- **Split & CV:** 80/20 stratified train/test (1760/440), 5-fold stratified CV
- **Selected Best Model:** **RandomForest**

| Model | CV Accuracy (Mean ± Std) | CV Macro-F1 (Mean ± Std) | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| RandomForest | 0.9943 ± 0.0048 | 0.9943 ± 0.0048 | 0.9955 | 0.9955 |
| XGBoost | 0.9915 ± 0.0031 | 0.9915 ± 0.0031 | 0.9909 | 0.9908 |

**Top Feature Importances (Best Model):** `N`=0.1034, `P`=0.1513, `K`=0.1808, `temperature`=0.0755, `humidity`=0.2171, `ph`=0.0523, `rainfall`=0.2196

- Figures: `reports/figures/ml_confusion_matrix.png`, `reports/figures/ml_feature_importance.png`, `reports/figures/ml_model_comparison.png`

## 2. Leaf Disease Diagnosis (Deep Learning + Grad-CAM)
- **Dataset Source:** `synthetic_fallback` (8 classes, Train=223, Val=49, Test=48)
- **Backbone:** `mobilenet_v2` (epochs trained: 8)
- **Overall Test Accuracy:** `0.8958` | **Test Macro-F1:** `0.8889`

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Corn_(maize)___Common_rust_ | 1.0000 | 1.0000 | 1.0000 | 6 |
| Corn_(maize)___healthy | 1.0000 | 1.0000 | 1.0000 | 6 |
| Potato___Early_blight | 1.0000 | 1.0000 | 1.0000 | 6 |
| Potato___healthy | 0.5556 | 0.8333 | 0.6667 | 6 |
| Tomato___Bacterial_spot | 1.0000 | 1.0000 | 1.0000 | 6 |
| Tomato___Early_blight | 1.0000 | 1.0000 | 1.0000 | 6 |
| Tomato___Late_blight | 1.0000 | 1.0000 | 1.0000 | 6 |
| Tomato___healthy | 0.6667 | 0.3333 | 0.4444 | 6 |

- Figures: `reports/figures/dl_training_curves.png`, `reports/figures/dl_confusion_matrix.png`, `reports/figures/dl_gradcam_samples.png`

## 3. Farmer Query Intent Classification & FAISS RAG
- **Intent Dataset:** 200 synthetic labeled queries (Train=160, Test=40)
- **5-Fold CV Accuracy:** `0.9812` | **CV Macro-F1:** `0.9806`
- **Held-out Test Accuracy:** `1.0000` | **Test Macro-F1:** `1.0000`

| Intent | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| `disease` | 1.0000 | 1.0000 | 1.0000 |
| `crop` | 1.0000 | 1.0000 | 1.0000 |
| `irrigation` | 1.0000 | 1.0000 | 1.0000 |
| `general` | 1.0000 | 1.0000 | 1.0000 |

### FAISS Knowledge Base Retrieval (`sentence-transformers/all-MiniLM-L6-v2`)
- **Indexed Notes:** 17 markdown files -> 33 chunks (dim=384)
- **Recall@3:** `1.0000` | **MRR@3:** `0.9500` (on 10 curated queries)
- Figure: `reports/figures/nlp_intent_confusion_matrix.png`

## 4. Smart Irrigation Scheduling (Reinforcement Learning)
- **Evaluation Protocol:** 100 seeded 120-day stochastic weather episodes

| Policy | Mean Reward ± Std | Mean Water Used (mm) | Water Saved vs Fixed (%) | Healthy Moisture Days (%) |
|---|---:|---:|---:|---:|
| Fixed Schedule | 71.27 ± 66.16 | 480.0 | +0.00% | 42.2% |
| Threshold Rule | 152.82 ± 9.91 | 388.1 | +19.15% | 70.8% |
| DQN | 177.86 ± 7.92 | 386.6 | +19.45% | 85.7% |
| PPO | 177.10 ± 7.73 | 383.2 | +20.17% | 85.2% |

- Figures: `reports/figures/rl_training_curves.png`, `reports/figures/rl_water_comparison.png`, `reports/figures/rl_trajectory_sample.png`
