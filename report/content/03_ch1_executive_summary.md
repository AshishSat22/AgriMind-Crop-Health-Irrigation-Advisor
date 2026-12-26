# CHAPTER 1: EXECUTIVE SUMMARY

## Agricultural Challenge

Modern agriculture operates under tightening margins driven by climate variability, erratic monsoon rainfall, soil nutrient degradation, and rapid spread of foliar pathogens such as early blight, late blight, bacterial spot, and common rust. Farmers often rely on fragmented advisory channels: visual inspection of leaf lesions without laboratory confirmation, static fertilizer or crop choices disconnected from measured N-P-K and pH profiles, and calendar-based irrigation routines that ignore incoming rainfall forecasts. These uncoordinated decisions simultaneously depress crop yield and deplete freshwater aquifers [CITE: global agricultural water usage and crop loss statistics].

## The Solution: AgriMind

**AgriMind: Crop Health and Irrigation Advisor** is a unified decision-support software platform engineered during the internship at the **Department of Electronics and Communication Engineering (ECE), IIIT Allahabad**. Rather than exposing isolated single-purpose scripts, AgriMind wraps four specialized predictive and decision models inside a **LangGraph** multi-agent orchestrator and surfaces them through an accessible **4-tab** **Streamlit** dashboard. A farmer can upload a leaf photograph for instant disease classification with **Grad-CAM** heatmaps, adjust soil and weather sliders to obtain data-driven crop recommendations, simulate or query a **reinforcement learning (RL)** irrigation schedule over a **120-day** growing season, or converse in natural language with a citation-grounded agronomy assistant.

## Architectural & Core Technical Highlights

AgriMind is structured into six clean, decoupled architectural layers:

- **Perception Layer:** **MobileNetV2** transfer learning (`src/dl/disease_cnn.py`) paired with hook-based **Grad-CAM** (`src/dl/gradcam.py`) highlights symptomatic lesion regions on uploaded leaf images at **35.87 ms** warm CPU latency.
- **Prediction Layer:** **RandomForest** and **XGBoost** ensembles (`src/ml/crop_recommender.py`) evaluate **7** soil and weather features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) across **22** crop classes, achieving **0.9955** test accuracy.
- **Knowledge Layer:** A **FAISS** cosine-similarity index (`src/nlp/rag.py`) embeds **17** curated agronomy markdown notes (`33` chunks, `384` dimensions) via `all-MiniLM-L6-v2` to ground every treatment recommendation in explicit `[filename.md]` citations (**1.0000** Recall@3).
- **Decision Layer:** A custom **Gymnasium** environment (`IrrigationEnv` in `src/rl/irrigation_env.py`) models daily soil water balance, crop growth stages, evapotranspiration, and noisy 24-hour rainfall forecasts; **PPO** and **DQN** agents trained for **30,000** timesteps save **20.17%** and **19.45%** water respectively versus a fixed 3-day schedule.
- **Orchestration Layer:** **LangGraph** (`src/agents/graph.py`) connects a **TF-IDF + LogisticRegression** intent router (with optional **Groq** LLM fallback) to specialized tool nodes, a **Groq** (`llama-3.3-70b-versatile`) or offline deterministic synthesizer, and a grounding **critic** node limited to at most **1** revision pass.
- **Interface Layer:** A **4-tab** **Streamlit** application (`app/streamlit_app.py`) delivers **Diagnose**, **Crop Advisor**, **Irrigation Planner**, and **Ask AgriMind** workflows while displaying live online/offline LLM mode indicators.

## Farmer-Centric Workflow & Integration

Every design decision prioritizes usability and fault tolerance under rural connectivity constraints. When `GROQ_API_KEY` is configured in `.env`, AgriMind synthesizes conversational explanations via **Groq** while verifying factual grounding through the critic node. When internet access or API credentials are unavailable, the system automatically transitions to an **offline degraded mode** using deterministic grounded templates without crashing or leaking secrets, ensuring uninterrupted field decision support.

| Component | Algorithm / Framework | Primary Input | Measured Headline Result |
|---|---|---|---|
| Crop Recommender | RandomForest (selected) vs XGBoost | 7 soil/weather features | Test Accuracy **0.9955**, Macro-F1 **0.9955** |
| Disease Classifier | MobileNetV2 + Grad-CAM | 160x160 RGB leaf image | Test Accuracy **0.8958**, Macro-F1 **0.8889** (synthetic fallback) |
| Intent Router | TF-IDF + LogisticRegression | Farmer text query | 5-Fold CV **0.9812**, Test Accuracy **1.0000** |
| Knowledge Retriever | FAISS (`all-MiniLM-L6-v2`) | Natural language query | Recall@3 **1.0000**, MRR@3 **0.9500** |
| Irrigation Policy | Stable-Baselines3 PPO & DQN | 5-D field state | Mean Reward **177.10** (PPO) / **177.86** (DQN), **20.17%** water saved |

Table 1: Summary of AgriMind Subsystems and Measured Evaluation Results

