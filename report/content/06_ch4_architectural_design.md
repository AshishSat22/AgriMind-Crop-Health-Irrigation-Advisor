# CHAPTER 4: ARCHITECTURAL DESIGN

## Layered Architecture Description

AgriMind follows a four-tier modular architecture designed to isolate user-interface concerns from orchestration logic, model inference, and persistent storage:

- **Presentation Layer (`app/streamlit_app.py`):** Renders the four user tabs (**Diagnose**, **Crop Advisor**, **Irrigation Planner**, and **Ask AgriMind**), handles image uploads and numerical sliders, and displays **Grad-CAM** overlays, RL trajectories, and sidebar LLM mode indicators.
- **Agent Orchestration Layer (`src/agents/graph.py`, `src/agents/tools.py`):** Uses **LangGraph** `StateGraph` (`AgentState`) to execute deterministic or LLM-assisted intent routing, invoke domain tools, synthesize responses, and enforce factual grounding via a critic node.
- **Model Services Layer (`src/ml/`, `src/dl/`, `src/nlp/`, `src/rl/`):** Encapsulates lazy-loaded singleton model bundles (`_CACHED_ML_ARTIFACT`, `_CACHED_DL_BUNDLE`, `_CACHED_INTENT_MODEL`, `_CACHED_FAISS_INDEX`, `_CACHED_PPO`) so repeated queries incur **0.57–65.21 ms** CPU latency without disk reload overhead.
- **Data, Knowledge & Configuration Layer (`src/config.py`, `data/`, `models/`, `.env`):** Centralizes typed dataclass configurations (`MLConfig`, `DLConfig`, `NLPConfig`, `RLConfig`), global seed control (`RANDOM_SEED = 42`), **17** curated markdown notes, and persisted model artifacts.

## Data Communication & Integration Specification

| Component Pair | Implementation Mechanism | Direction | Primary Use Case |
|---|---|---|---|
| Streamlit UI <-> LangGraph Agent | Direct Python call `run_agrimind_agent()` | Bidirectional | Tab 4 chat queries, optional image path, returns `AgentState` |
| Streamlit Tabs 1–3 <-> Model Services | Direct calls (`predict_disease`, `predict_crop`, `predict_irrigation_action`, `run_episode`) | Bidirectional | Interactive diagnosis, NPK sliders, 120-day season simulation |
| LangGraph Router <-> Intent Classifier | In-process `classify_intent(query)` (`joblib` pipeline) | Request / Probabilities | Zero-network routing when confidence >= **0.55** |
| Synthesizer / Critic / RAG <-> Groq API | HTTPS via `langchain_groq.ChatGroq` (`llama-3.3-70b-versatile`) | Outbound / Response | Grounded prose synthesis, low-confidence routing fallback, critic check |
| RAG Tool <-> FAISS & MiniLM | `SentenceTransformer` + `faiss.IndexFlatIP` | Local Disk / Memory | Top-3 cosine similarity retrieval over 33 KB chunks (`384`-d) |

Table 3: Data Communication and Integration Specification Across AgriMind Subsystems

## Model Architecture Details

- **Leaf Disease CNN (`src/dl/disease_cnn.py`):** Uses **MobileNetV2** (with configurable **EfficientNet-B0** option) initialized from ImageNet weights. Early feature blocks (`features[:-5]`) are frozen while the top five inverted-residual blocks and replaced linear classifier head (`in_features -> 8`) are fine-tuned at `160x160` RGB resolution using `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=1`), and early stopping (`patience=3`).
- **Crop Recommendation Ensemble (`src/ml/crop_recommender.py`):** Benchmarks **RandomForestClassifier** (`n_estimators=200`) against **XGBClassifier** (`n_estimators=200`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.9`, `colsample_bytree=0.9`) using 5-fold stratified cross-validation on `N`, `P`, `K`, `temperature`, `humidity`, `ph`, and `rainfall`.
- **Intent Classifier & FAISS Index (`src/nlp/`):** Uses a scikit-learn `Pipeline` combining `TfidfVectorizer` (`ngram_range=(1, 2)`, `max_features=3000`, `sublinear_tf=True`) and `LogisticRegression` (`C=2.0`, `max_iter=1000`). The RAG module splits markdown notes into `500`-character chunks (`80`-character overlap) and stores L2-normalized `all-MiniLM-L6-v2` embeddings in `faiss.IndexFlatIP`.

## Reinforcement Learning Formulation

| Parameter | Specification in `src/rl/irrigation_env.py` & `src/config.py` |
|---|---|
| State Space (`Box(5,)`) | `[soil_moisture, growth_stage_norm, forecast_rainfall_norm, temperature_norm, day_norm]` in `[0, 1]` |
| Action Space (`Discrete(3)`) | `0`: No Water (`0.0 mm`), `1`: Light (`12.0 mm`), `2`: Heavy (`25.0 mm`) |
| Episode Horizon | `120` days across 4 stages (`Initial`: 0–20, `Vegetative`: 20–55, `Flowering`: 55–90, `Ripening`: 90–120) |
| Healthy Moisture Bands | `[0.42, 0.72]` (Initial), `[0.45, 0.75]` (Vegetative), `[0.50, 0.78]` (Flowering), `[0.35, 0.62]` (Ripening) |
| Daily Reward Function | `+yield_reward` (`1.5 * stage_weight` in band) `- 0.032 * water_mm` `- under_penalty` `- over_penalty` |
| PPO Hyperparameters | `MlpPolicy`, `learning_rate=3e-4`, `n_steps=1024`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `30,000` timesteps |
| DQN Hyperparameters | `MlpPolicy`, `learning_rate=5e-4`, `buffer_size=20000`, `learning_starts=1000`, `batch_size=64`, `30,000` timesteps |

Table 4: Markov Decision Process Formulation and Stable-Baselines3 Hyperparameters

## Security & Secrets Management

All external credentials are isolated from source code and version control:

- **Environment Loading:** `src/config.py` calls `load_dotenv(PROJECT_ROOT / ".env", override=False)` and exposes `get_groq_api_key()`, returning `None` when `GROQ_API_KEY` is absent or blank.
- **Repository Hygiene:** `.env` is explicitly excluded in `.gitignore`, while `.env.example` documents the expected `GROQ_API_KEY` and `GROQ_MODEL=llama-3.3-70b-versatile` variables without any credential values.
- **Degraded Offline Mode:** When `get_groq_api_key()` returns `None` or a network error occurs, `rag.py` and `graph.py` automatically switch to deterministic grounded synthesis (`mode="offline"`), preserving 100% local functionality.

## Architectural Flow

[[FIGURE: arch_flow_5box.png | Five-Stage AgriMind Architectural Data and Decision Flow]]

## Code: Core Implementation Snapshots

The following snapshots are rendered directly from the active AgriMind repository modules:

[[FIGURE: code_irrigation_env.png | Code Snapshot: IrrigationEnv.step() Soil-Water Balance and Reward Logic]]

[[FIGURE: code_langgraph_orchestrator.png | Code Snapshot: LangGraph StateGraph Construction and Critic Loop]]

[[FIGURE: code_faiss_rag.png | Code Snapshot: FAISS Semantic Retriever and Offline Grounded Citation Formatter]]

[[FIGURE: code_disease_cnn.png | Code Snapshot: MobileNetV2 / EfficientNet-B0 Transfer Learning Builder]]

[[FIGURE: table_rl_comparison_snapshot.png | Result Snapshot: 100-Episode RL Policy Comparison Table]]

