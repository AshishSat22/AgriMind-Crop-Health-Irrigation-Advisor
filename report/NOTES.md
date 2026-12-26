# AgriMind Repository Inventory & Fact Audit Notes

## 1. Codebase Inventory
- **Root:** `agrimind/`
- **Total Python files:** 28 (`src/` 16 files, `app/` 1 file, `tests/` 7 files, plus `__init__.py` modules)
- **Total Python LOC:** 3,960 lines
- **Knowledge Base:** 17 markdown files in `data/kb/*.md`, chunked into 33 chunks (384-dim embeddings).
- **Test Suite:** `pytest -v` -> 12 passed in 153.40 s across 7 test modules (`test_config.py`, `test_ml.py`, `test_dl.py`, `test_nlp.py`, `test_rl.py`, `test_agent.py`, `test_ui.py`).
- **Git History:** `.git` directory not present; development sequence follows the 8-phase build order (Phase 1 Scaffold/Config -> Phase 2 ML -> Phase 3 DL -> Phase 4 NLP/RAG -> Phase 5 RL -> Phase 6 LangGraph Agent -> Phase 7 Streamlit UI -> Phase 8 Tests/Report).

## 2. Datasets & Fallback Status
- **Crop Recommendation (`data/raw/crop_recommendation.csv`):** Downloaded from Kaggle (`atharvaingle/crop-recommendation-dataset`); 2,200 rows, 22 crop classes, 7 features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`); 80/20 stratified split (1,760 train / 440 test).
- **PlantVillage Leaf Disease (`data/raw/plantvillage/`):** Trained on `synthetic_fallback` (8 classes × 40 = 320 images of 160×160 px; 223 train / 49 val / 48 test) because Kaggle PlantVillage archive download was skipped/unavailable in test mode; `download_plantvillage.py` supports real Kaggle download (`emmarex/plantdisease`).
- **Farmer Queries (`data/processed/farmer_queries.csv`):** 200 synthetic labeled queries (50 per intent: `disease`, `crop`, `irrigation`, `general`), 80/20 split (160 train / 40 test).
- **Agronomy Knowledge Base (`data/kb/*.md`):** 17 markdown notes -> 33 overlapping chunks (`chunk_size=500`, `chunk_overlap=80`).
- **Irrigation Simulation (`IrrigationEnv`):** 120-day stochastic weather episodes; 5-D continuous state `[0, 1]^5`, 3 discrete actions `{0: 0mm, 1: 12mm, 2: 25mm}`.

## 3. Verified Metrics (`reports/*.json`)
- **ML (`reports/ml_metrics.json`):**
  - RandomForest: CV Acc `0.9943 ± 0.0048`, CV Macro-F1 `0.9943 ± 0.0048`, Test Acc `0.9955`, Test Macro-F1 `0.9955` (selected best model).
  - XGBoost: CV Acc `0.9915 ± 0.0031`, CV Macro-F1 `0.9915 ± 0.0031`, Test Acc `0.9909`, Test Macro-F1 `0.9908`.
  - Feature Importances (RF): `rainfall=0.2196`, `humidity=0.2171`, `K=0.1808`, `P=0.1513`, `N=0.1034`, `temperature=0.0755`, `ph=0.0523`.
- **DL (`reports/dl_metrics.json`):**
  - Backbone: `mobilenet_v2`, 5 epochs trained, Test Loss `0.1803`, Test Acc `0.8958`, Test Macro-F1 `0.8889`.
  - Per-class Test F1 (`support=6` each): `Corn_(maize)___Common_rust_` `1.0000`, `Corn_(maize)___healthy` `1.0000`, `Potato___Early_blight` `1.0000`, `Potato___healthy` `0.6667`, `Tomato___Bacterial_spot` `1.0000`, `Tomato___Early_blight` `1.0000`, `Tomato___Late_blight` `1.0000`, `Tomato___healthy` `0.4444`.
- **NLP Intent (`reports/nlp_intent_metrics.json`):**
  - 5-fold CV Acc `0.9812`, CV Macro-F1 `0.9806`, Test Acc `1.0000`, Test Macro-F1 `1.0000` (40 test samples).
- **FAISS RAG (`reports/rag_metrics.json`):**
  - Model `sentence-transformers/all-MiniLM-L6-v2`, `dim=384`, `top_k=3`, `Recall@3 = 1.0000`, `MRR@3 = 0.9500` on 10 curated queries.
- **RL (`reports/rl_metrics.json`, 100 seeded 120-day episodes, 30,000 training timesteps):**
  - Fixed Schedule: Mean Reward `71.27 ± 66.16`, Mean Water `480.00 mm`, Healthy Days `42.20%`, Saved `0.00%`.
  - Threshold Rule: Mean Reward `152.82 ± 9.91`, Mean Water `388.08 mm`, Healthy Days `70.81%`, Saved `19.15%`.
  - DQN: Mean Reward `177.86 ± 7.92`, Mean Water `386.64 mm`, Healthy Days `85.65%`, Saved `19.45%`.
  - PPO: Mean Reward `177.10 ± 7.73`, Mean Water `383.16 mm`, Healthy Days `85.16%`, Saved `20.17%`.
- **Latency & Robustness (`report/benchmark_metrics.json`):**
  - Warm CPU Latency: Crop Recommender `40.03 ms`, CNN (no Grad-CAM) `19.98 ms`, CNN + Grad-CAM `35.87 ms`, Intent Classifier `0.71 ms`, FAISS RAG `12.99 ms`, RL PPO Action `0.57 ms`, Agent Crop Offline `65.21 ms`, Agent Disease Offline `54.54 ms`.
  - Robustness: Gaussian blur (`r=2.0`) reduced leaf confidence from `0.9822` to `0.1722` (misclassified as `Tomato___Late_blight`); additive noise (`±25`) reduced confidence to `0.2493` (`Corn_(maize)___healthy`).

## 4. Verified IIIT Allahabad Facts (`https://www.iiita.ac.in/`)
- Established in **1999** as a Centre of Excellence in IT and allied areas; Deemed University in **2000**; declared an **Institute of National Importance** by Act of Parliament in **2014** (`https://www.iiita.ac.in/about-us`).
- 100-acre campus situated at **Deoghat, Jhalwa, Prayagraj**, designed on the Penrose Geometry pattern (`https://www.iiita.ac.in/about-us`).
- **Vision & Mission:** Verbatim from `https://www.iiita.ac.in/vision-mission`.
- **Academic Departments (4):** Information Technology (IT), Electronics & Communication Engineering (ECE), Applied Sciences, Management Studies (`https://www.iiita.ac.in/about-us`).
- **Research Labs (`https://www.iiita.ac.in/research-labs`):** 66 total labs across 4 departments; ECE has 24 labs (including Embedded System Lab, VLSI Design Lab, VLSI Fabrication Lab, Fiber Optic Sensor Research Lab, Mobile and Wireless Networks Lab, PCB Design and Fabrication Lab, Digital Electronics Lab, etc.) plus Center for Intelligent Robotics (CIR) (`https://www.iiita.ac.in/center-intelligent-robotics-cir`).

