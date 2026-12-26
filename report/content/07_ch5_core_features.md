# CHAPTER 5: CORE FEATURES IMPLEMENTED

AgriMind translates its trained predictive, retrieval, and control models into **10** interconnected software modules verified in the repository.

## 1. Leaf Disease Diagnosis Engine (`src/dl/disease_cnn.py`)

- **Transfer Learning Backbone:** Fine-tunes pretrained **MobileNetV2** weights across the top five inverted-residual layers and a custom 8-class linear head (`160x160` RGB input).
- **Training Safeguards:** Combines horizontal/vertical flips, 15-degree rotation, and color jitter with `ReduceLROnPlateau` scheduling and early stopping (`patience=3`).
- **Evaluation Performance:** Reaches **0.8958** test accuracy and **0.8889** macro-F1 over 5 epochs on the 8-class synthetic fallback leaf dataset, with **19.98 ms** forward inference latency.

[[FIGURE: dl_training_curves.png | MobileNetV2 Training and Validation Loss and Accuracy Curves]]

[[FIGURE: dl_confusion_matrix.png | Plant Disease CNN Test Confusion Matrix Across 8 Classes]]

## 2. Explainable AI with Grad-CAM (`src/dl/gradcam.py`)

- **Hook-Based Saliency:** Attaches PyTorch forward activation and full backward gradient hooks to `model.features[-1]` to compute class-specific spatial importance maps without modifying the backbone.
- **OpenCV-Free Blending:** Applies `matplotlib` `jet` colormaps and bilinear resizing in Pillow (`alpha=0.45`) to overlay lesion heatmaps onto uploaded leaf images in **35.87 ms** total time.
- **Diagnostic Transparency:** Confirms that predictions focus on pustules, concentric rings, and necrotic spots rather than uniform background pixels.

[[FIGURE: dl_gradcam_samples.png | Original Test Leaf Images Compared Against Grad-CAM Attention Overlays]]

## 3. Crop Recommendation Engine (`src/ml/crop_recommender.py`)

- **Model Benchmarking:** Trains **RandomForest** and **XGBoost** on the **2,200-row** Kaggle dataset (`22` crops) using an 80/20 stratified split and **5-fold** cross-validation.
- **Selected Accuracy:** **RandomForest** achieves **0.9943 ± 0.0048** CV accuracy and **0.9955** test accuracy/macro-F1, outperforming **XGBoost** (**0.9909** test accuracy).
- **Feature Attribution:** Identifies `rainfall` (**0.2196**), `humidity` (**0.2171**), and `K` (**0.1808**) as the dominant predictors, returning top-3 crop probabilities in **40.03 ms**.

[[FIGURE: ml_model_comparison.png | RandomForest vs XGBoost 5-Fold CV and Held-Out Test Comparison]]

[[FIGURE: ml_feature_importance.png | Normalized Soil and Weather Feature Importance Across Both Models]]

[[FIGURE: ml_confusion_matrix.png | Crop Recommendation Confusion Matrix for RandomForest Across 22 Crops]]

## 4. NLP Intent Router (`src/nlp/intent_classifier.py`)

- **Balanced Query Corpus:** Generates **200** labeled farmer queries (`50` per intent: `disease`, `crop`, `irrigation`, `general`) stored in `data/processed/farmer_queries.csv`.
- **Pipeline Performance:** **TfidfVectorizer** (1–2 n-grams) + **LogisticRegression** achieves **0.9812** 5-fold CV accuracy and **1.0000** held-out test accuracy (`40` queries) in **0.71 ms** per query.
- **Hybrid Fallback:** Routes high-confidence queries (`>= 0.55`) locally and falls back to **Groq** (`llama-3.3-70b-versatile`) or `general` RAG for ambiguous inputs.

[[FIGURE: nlp_intent_confusion_matrix.png | Farmer Query Intent Classification Confusion Matrix (Test Split)]]

## 5. Grounded RAG Knowledge Assistant (`src/nlp/rag.py`)

- **Curated Agronomy Corpus:** Indexes **17** markdown treatment and crop-care notes (`data/kb/*.md`) into **33** overlapping chunks (`384`-d embeddings from `all-MiniLM-L6-v2`).
- **Retrieval Quality:** Achieves **1.0000** `Recall@3` and **0.9500** `MRR@3` across 10 benchmark queries using `faiss.IndexFlatIP` cosine similarity in **12.99 ms**.
- **Strict Citation Enforcement:** Requires every response—in both Groq online mode and deterministic offline mode—to cite exact source filenames such as `[tomato_early_blight.md]`.

## 6. RL Irrigation Planner (`src/rl/irrigation_env.py`, `train_ppo.py`, `evaluate.py`)

- **Stochastic Weather MDP:** Simulates 120-day crop seasons with seasonal temperature curves, ~22% daily rain probability, noisy 24-hour rain forecasts, and stage-dependent evapotranspiration.
- **Baseline Superiority:** Evaluated over **100** paired seeded episodes, **PPO** earns **177.10** mean reward and saves **20.17%** water (`383.16 mm` vs `480.00 mm` fixed schedule), while keeping moisture inside the healthy band **85.16%** of days (**DQN** achieves **177.86** reward and **19.45%** water savings).
- **Sub-Millisecond Decisions:** Single-day policy queries (`predict_irrigation_action`) execute in **0.57 ms** on CPU.

[[FIGURE: rl_training_curves.png | PPO and DQN Cumulative Episode Reward Curves Over 30,000 Timesteps]]

[[FIGURE: rl_water_comparison.png | 100-Episode Mean Reward and Seasonal Water Usage Across Four Policies]]

[[FIGURE: rl_trajectory_sample.png | 120-Day Soil Moisture Trajectory and Irrigation Events (PPO vs Fixed Schedule)]]

## 7. LangGraph Multi-Agent Orchestrator (`src/agents/graph.py`, `src/agents/tools.py`)

- **Structured StateGraph:** Routes queries from `router` to `disease_tool`, `crop_tool`, `irrigation_tool`, or `rag_tool`, followed by `synthesizer` and `critic`.
- **Regex Parameter Extraction:** Parses inline soil values (`N=80`, `pH 6.4`, `230mm`) and moisture percentages directly from conversational queries while flagging default assumptions transparently.
- **Writer-Critic Grounding Loop:** Validates predicted labels and `[filename.md]` citations against tool outputs, permitting at most **1** revision loop to eliminate infinite cycles.

## 8. Four-Tab Streamlit Dashboard (`app/streamlit_app.py`)

- **Tab 1 — Diagnose:** Accepts uploaded or sample leaf images, renders side-by-side original and **Grad-CAM** overlays, displays top-3 probabilities, and surfaces matching KB notes.

[[FIGURE: ui_tab1_diagnose.png | Live Streamlit Screenshot: Tab 1 (Leaf Disease Diagnosis and Grad-CAM)]]

- **Tab 2 — Crop Advisor:** Provides seven interactive soil and weather sliders, displays the recommended crop banner, plots top-3 probabilities, and attaches agronomy notes.

[[FIGURE: ui_tab2_crop_advisor.png | Live Streamlit Screenshot: Tab 2 (Soil and Weather Crop Advisor)]]

- **Tab 3 — Irrigation Planner:** Supports both single-day PPO action queries and full 120-day seeded trajectory simulations comparing **PPO**, **Threshold Rule**, and **Fixed Schedule**.

[[FIGURE: ui_tab3_irrigation_planner.png | Live Streamlit Screenshot: Tab 3 (RL Irrigation Planner Simulation)]]

- **Tab 4 — Ask AgriMind:** Offers conversational chat with optional leaf image attachments, displaying detected intent, grounding verification status, revision count, and online/offline mode.

[[FIGURE: ui_tab4_ask_agrimind.png | Live Streamlit Screenshot: Tab 4 (Ask AgriMind Multi-Agent Chat)]]

## 9. Evaluation and Reporting Suite (`src/generate_report.py`)

- **Automated Artifacts:** Every training module exports structured JSON/CSV metrics and **300 DPI** PNG plots to `reports/` and `reports/figures/`.
- **Consolidated Summary:** `src/generate_report.py` compiles all persisted metrics into `reports/RESULTS.md` without manual transcription.

## 10. Reproducibility and Configuration (`src/config.py`, `src/utils.py`, `run_all.sh`)

- **Deterministic Seeding:** `set_global_seed(42)` fixes Python, NumPy, and PyTorch random generators and enables deterministic cuDNN behavior.
- **Single-Command Pipeline:** `run_all.sh` executes all training, evaluation, report compilation, and `pytest` checks sequentially.

## Functionalities:

- **Visual Pathology Screening:** Classifies leaf infections across 8 classes and localizes lesions via Grad-CAM heatmaps.
- **Data-Driven Crop Selection:** Recommends optimal crops across 22 varieties from NPK, pH, temperature, humidity, and rainfall inputs.
- **Forecast-Aware Water Scheduling:** Computes daily `{0, 12, 25 mm}` irrigation actions and simulates full 120-day seasons.
- **Citation-Backed Advisory:** Answers free-text agronomy questions strictly from verified markdown notes via FAISS and LangGraph.

## Benefits:

- **Reduced Water Waste:** RL scheduling cuts seasonal irrigation volume by **20.17%** while doubling days spent in the healthy moisture band (**85.16%** vs **42.20%**).
- **High Trust & Transparency:** Grad-CAM overlays, `[filename.md]` citations, and critic grounding checks prevent silent black-box or hallucinated advice.
- **Resilient Offline Execution:** Continues operating cleanly with zero API keys when rural internet or Groq credentials are unavailable.

## Summary:

Together, these 10 modules form a cohesive, tested, and explainable decision-support stack spanning visual diagnostics, tabular soil modeling, semantic retrieval, sequential control, and multi-agent verification.

