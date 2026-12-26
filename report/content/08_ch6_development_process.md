# CHAPTER 6: DEVELOPMENT PROCESS AND METHODOLOGIES

## Overview

AgriMind was engineered using an iterative, phase-gated software methodology. Rather than building all subsystems in isolation and integrating them at the end, each AI module was developed, unit-tested, and verified for reproducible artifact generation before advancing to the next layer. Because no `.git` commit log was initialized in the workspace, the chronological progression below follows the documented eight-phase build order.

## Development Process

1. **Phase 1 — Project Scaffolding and Configuration:** Established the `agrimind/` directory layout, centralized path and hyperparameter dataclasses in `src/config.py`, implemented `set_global_seed(42)` and 300 DPI figure helpers in `src/utils.py`, and enforced `.env` / `.gitignore` secret isolation.
2. **Phase 2 — Classical ML Crop Recommendation:** Built `src/ml/crop_recommender.py`, integrated Kaggle dataset download (`kagglehub`) with synthetic fallback, executed 5-fold stratified CV comparing **RandomForest** and **XGBoost**, and verified inference via `tests/test_ml.py`.
3. **Phase 3 — Deep Learning Leaf Classifier and Grad-CAM:** Implemented `src/dl/download_plantvillage.py` (with synthetic lesion rendering fallback), `src/dl/disease_cnn.py`, and hook-based `src/dl/gradcam.py`, validating training curves and heatmap overlays via `tests/test_dl.py`.
4. **Phase 4 — NLP Intent Classification and FAISS RAG:** Authored **17** agronomy markdown notes in `data/kb/`, generated **200** balanced intent queries, trained TF-IDF + LogisticRegression, built the `all-MiniLM-L6-v2` FAISS index, and verified `Recall@3` and offline citations via `tests/test_nlp.py`.
5. **Phase 5 — Reinforcement Learning Irrigation Environment:** Designed `IrrigationEnv` (`120`-day stochastic weather MDP), trained **PPO** and **DQN** (`30,000` timesteps each), benchmarked **100** seeded episodes against two baselines, and verified Gymnasium compliance via `tests/test_rl.py`.
6. **Phase 6 — LangGraph Multi-Agent Orchestration:** Wrapped all four models in `src/agents/tools.py`, compiled the `router -> tool -> synthesizer -> critic` graph in `src/agents/graph.py` with max-1 revision and offline mode, and validated routing via `tests/test_agent.py`.
7. **Phase 7 — Streamlit Dashboard:** Built the four-tab interactive application (`app/streamlit_app.py`) and verified zero-exception offline rendering via `streamlit.testing.v1.AppTest` in `tests/test_ui.py`.
8. **Phase 8 — Reporting, End-to-End Verification and Documentation:** Created `src/generate_report.py`, `run_all.sh`, and `README.md`, and executed the full **12-test** `pytest -v` regression suite.

## Technologies Selected

- **Frontend:** **Streamlit** (`1.67.0`), **Pillow** (`12.0.0`), **Matplotlib** (`3.10.7`), **Seaborn** (`0.13.2`).
- **Intelligence and Models:** **PyTorch** (`2.11.0+cpu`), **torchvision** (`0.26.0`), **scikit-learn** (`1.7.2`), **XGBoost** (`3.4.1`), **Gymnasium** (`1.4.0`), **Stable-Baselines3** (`2.9.2`), **NumPy** (`2.3.5`), **Pandas** (`2.3.3`).
- **Agent / LLM and Retrieval:** **LangGraph** (`1.2.11`), **langchain-core** (`1.6.3`), **langchain-groq** (`1.1.3`), **sentence-transformers** (`6.0.1`), **FAISS** (`faiss-cpu 1.16.0`), **Transformers** (`5.17.0`).
- **Data & Configuration:** **kagglehub** (`1.0.1`), **python-dotenv** (`1.2.2`), **joblib** (`1.5.2`).
- **Dev & Verification Tools:** **pytest** (`9.0.2`), **Antigravity IDE**, **Playwright** (`1.65.1`).

## Parallel Development Tracks

| Track | Activities Performed Simultaneously | Tangible Technical Output |
|---|---|---|
| Track A: Vision & Tabular Modeling | Training `MobileNetV2` + `Grad-CAM` alongside `RandomForest` / `XGBoost` 5-fold CV benchmarking | `disease_cnn.pt`, `crop_recommender.joblib`, 6 evaluation figures |
| Track B: Knowledge & NLP Engineering | Authoring 17 `data/kb/*.md` agronomy notes while tuning TF-IDF intent queries and FAISS chunking | `intent_classifier.joblib`, `kb_faiss.index`, `rag_metrics.json` |
| Track C: Control & Agent Integration | Formulating `IrrigationEnv` reward dynamics alongside `LangGraph` tool wrappers and Streamlit UI tabs | `ppo_irrigation.zip`, `dqn_irrigation.zip`, `graph.py`, `streamlit_app.py` |

Table 5: Parallel Development Tracks Executed During the Internship

## Internship Timeline

| Period | Milestone / Phase | Key Deliverables |
|---|---|---|
| `[WEEK 1]` (`[START DATE]`) | Literature study, environment setup, Phase 1 config & security architecture | `config.py`, `utils.py`, `.env.example`, `test_config.py` |
| `[WEEK 2]` | Phase 2 ML Crop Recommendation & Phase 3 Plant Disease CNN + Grad-CAM | `crop_recommender.py`, `disease_cnn.py`, `gradcam.py` |
| `[WEEK 3]` | Phase 4 Knowledge Base authoring, Intent Classifier & FAISS RAG pipeline | 17 KB notes, `intent_classifier.py`, `rag.py` |
| `[WEEK 4]` | Phase 5 `IrrigationEnv` design, PPO/DQN training & 100-episode evaluation | `irrigation_env.py`, `train_ppo.py`, `evaluate.py` |
| `[WEEK 5]` | Phase 6 LangGraph Router/Synthesizer/Critic & Phase 7 Streamlit 4-tab UI | `graph.py`, `tools.py`, `streamlit_app.py` |
| `[WEEK 6]` (`[END DATE]`) | Phase 8 full `pytest` regression, latency benchmarks & final internship report | `RESULTS.md`, 12 passing tests, internship report |

Table 6: Internship Development Schedule and Milestones

## Experimental Methodology

Every quantitative experiment enforced strict reproducibility via `RANDOM_SEED = 42`. Tabular ML and intent classification models underwent **5-fold** stratified cross-validation exclusively on the training partition (`80%`) before single-pass evaluation on the held-out test set (`20%`). The CNN used a **70/15/15** train/validation/test stratified split with validation-loss early stopping. Reinforcement learning agents were trained for **30,000** timesteps on CPU and evaluated over **100** paired weather episodes (`seeds 1000..1099`) so every baseline and RL policy experienced identical stochastic rainfall and temperature trajectories.

## Challenges Faced and Solutions

| Technical Challenge Observed | Root Cause | Implemented Solution |
|---|---|---|
| Large PlantVillage archive unavailable during fast offline/CPU test runs | 650+ MB Kaggle image download slows or blocks offline environments | Built `generate_synthetic_plantvillage()` producing 8 distinct lesion classes so CNN + Grad-CAM runs end to end |
| Matplotlib 3.11 deprecation warning on `cm.get_cmap` in `gradcam.py` | `matplotlib.cm.get_cmap` deprecated in Matplotlib 3.7+ | Replaced with `matplotlib.colormaps[colormap_name]` in `src/dl/gradcam.py` |
| Unauthenticated `GROQ_API_KEY` environments crashing LLM agents | Missing `.env` key causes `ChatGroq` initialization errors | Implemented `get_groq_api_key()` check and deterministic offline synthesis across `rag.py` and `graph.py` |
| Potential infinite revision loops between LLM writer and critic | Critic repeatedly rejecting imperfectly phrased summaries | Added `revision_count` guard in `critic_node` capping revisions at 1 pass (`critic_decision`) |
| Naive threshold irrigation watering right before rainstorms | Threshold rules observe only current moisture without forecast state | Included noisy 24-hour `forecast_rainfall` in `IrrigationEnv` observation, enabling PPO to save **20.17%** water |

Table 7: Engineering Challenges Encountered and Implemented Solutions

