# AgriMind: Multi-Agent Crop Health & Irrigation Advisor

AgriMind is an end-to-end, reproducible multi-agent agricultural AI system built for decision support across four core tasks:
1. **Leaf Disease Diagnosis (DL + XAI):** Transfer learning with MobileNetV2 (or EfficientNet-B0) and **Grad-CAM** visual lesion heatmaps.
2. **Crop Recommendation (Classical ML):** 5-fold cross-validated comparison of **RandomForest** vs **XGBoost** on soil NPK, pH, temperature, humidity, and rainfall.
3. **Agronomy Q&A (NLP + FAISS RAG):** TF-IDF + LogisticRegression intent router paired with **FAISS** (`all-MiniLM-L6-v2`) retrieval over 17 curated markdown treatment & agronomy notes with mandatory source citations.
4. **Smart Irrigation Scheduling (Reinforcement Learning):** Custom 120-day stochastic Gymnasium environment (`IrrigationEnv`) comparing **PPO** and **DQN** (Stable-Baselines3) against **Fixed Schedule** and **Threshold Rule** baselines over 100 seeded episodes.
5. **LangGraph Orchestrator & Streamlit UI:** Stateful `Router → Tool → Synthesizer → Critic` workflow (max 1 grounding revision) powered by Groq (`llama-3.3-70b-versatile`) with full **offline fallback mode** when `GROQ_API_KEY` is absent.

---

## System Architecture

```mermaid
flowchart TD
    U["Farmer Input (Text Query and/or Leaf Image + Field Sliders)"] --> UI["Streamlit 4-Tab UI"]
    UI --> R["LangGraph Router Node\n(TF-IDF + LogisticRegression + LLM Fallback)"]

    R -->|intent = disease / image| T1["disease_tool\nMobileNetV2 + Grad-CAM + KB"]
    R -->|intent = crop| T2["crop_tool\nRandomForest / XGBoost"]
    R -->|intent = irrigation| T3["irrigation_tool\nSB3 PPO Policy"]
    R -->|intent = general| T4["rag_tool\nFAISS + all-MiniLM-L6-v2"]

    T1 --> S["Synthesizer Node\n(Groq llama-3.3-70b-versatile or Offline Formatter)"]
    T2 --> S
    T3 --> S
    T4 --> S

    S --> C{"Critic Node\nGrounded in Tool Outputs?"}
    C -->|"No (revision < 1)"| S
    C -->|"Yes or revision = 1"| OUT["Final Cited Farmer Advisory"]
```

---

## Project Structure

```text
agrimind/
├── app/
│   └── streamlit_app.py          # 4-tab Streamlit UI
├── data/
│   ├── raw/                      # Crop Recommendation CSV & PlantVillage images
│   ├── processed/                # Generated labeled farmer queries CSV
│   └── kb/                       # 17 agronomy & disease treatment markdown notes
├── models/                       # Saved ML, DL, NLP, FAISS, and RL checkpoints
├── reports/
│   ├── RESULTS.md                # Consolidated evaluation summary tables
│   ├── *.json / *.csv            # Machine-readable metrics per component
│   └── figures/                  # 300 DPI report-ready PNG plots
├── src/
│   ├── config.py                 # Paths, hyperparameters, env loading
│   ├── utils.py                  # Seeding, logging, JSON/CSV/figure helpers
│   ├── generate_report.py        # Builds reports/RESULTS.md
│   ├── ml/crop_recommender.py
│   ├── dl/download_plantvillage.py
│   ├── dl/disease_cnn.py
│   ├── dl/gradcam.py
│   ├── nlp/intent_classifier.py
│   ├── nlp/rag.py
│   ├── rl/irrigation_env.py
│   ├── rl/train_ppo.py
│   ├── rl/evaluate.py
│   └── agents/
│       ├── tools.py
│       └── graph.py
├── tests/                        # pytest test suite for all phases
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── run_all.sh
```

---

## Security & Offline Mode

- **Never commit `.env` or hardcode API keys.** `.env` is ignored via `.gitignore`.
- Copy `.env.example` to `.env` and add your Groq API key for online LLM synthesis and critic verification:
  ```bash
  cp .env.example .env
  # Edit .env and set GROQ_API_KEY=your_key_here
  ```
- If `GROQ_API_KEY` is missing or blank, AgriMind automatically runs in **offline degraded mode**: all ML, CNN + Grad-CAM, FAISS retrieval, RL scheduling, intent routing, deterministic synthesis, and grounding checks continue to work locally.

---

## Exact Commands to Install, Train, Test & Launch

### 1. Install Dependencies
```bash
cd agrimind
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train & Evaluate Every Component
```bash
# Phase 2: Crop Recommendation (RandomForest vs XGBoost, 5-fold CV)
python -m src.ml.crop_recommender

# Phase 3: Plant Disease CNN + Grad-CAM (downloads PlantVillage if Kaggle auth exists, else synthetic fallback)
python -m src.dl.disease_cnn

# Phase 4: Intent Classifier (~200 queries) + FAISS RAG Evaluation
python -m src.nlp.intent_classifier
python -m src.nlp.rag

# Phase 5: RL Irrigation (PPO & DQN training + 100-episode comparison vs baselines)
python -m src.rl.train_ppo
python -m src.rl.evaluate

# Generate consolidated markdown report (reports/RESULTS.md)
python -m src.generate_report
```
*(Or run the full pipeline on Linux/macOS/Git Bash with `bash run_all.sh`.)*

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch the Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

