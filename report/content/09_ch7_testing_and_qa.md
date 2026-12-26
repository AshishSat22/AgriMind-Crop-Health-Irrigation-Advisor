# CHAPTER 7: TESTING AND QUALITY ASSURANCE

Verification of AgriMind combined automated unit and integration tests (`pytest 9.0.2`), quantitative model benchmarks, CPU latency profiling, robustness stress checks, and secret-isolation audits. All **12** tests across **7** test files passed in **153.40 s** on Python **3.13.5**.

## Testing Activities:

### Functional Testing

- **Configuration and Environment Contracts (`tests/test_config.py`, `tests/test_rl.py`):** Verified directory initialization, hyperparameter defaults, global seed reproducibility (`np.allclose` across identically seeded `IrrigationEnv` resets), and exact **120-day** episode termination.
- **UI Smoke Rendering (`tests/test_ui.py`):** Executed `streamlit.testing.v1.AppTest` against `app/streamlit_app.py` with `GROQ_API_KEY` unset, confirming all **4** tabs mount without runtime exceptions.

### Model Evaluation and Validation

| Disease Class (`test_samples = 48`) | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `Corn_(maize)___Common_rust_` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Corn_(maize)___healthy` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Potato___Early_blight` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Potato___healthy` | 0.5556 | 0.8333 | 0.6667 | 6 |
| `Tomato___Bacterial_spot` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Tomato___Early_blight` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Tomato___Late_blight` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `Tomato___healthy` | 0.6667 | 0.3333 | 0.4444 | 6 |
| **Overall / Macro Average** | **0.9028** | **0.8958** | **0.8889** | **48** |

Table 8: Per-Class Evaluation Metrics for MobileNetV2 Disease CNN (Synthetic Fallback Test Split)

- **Classical ML & NLP Validation:** `RandomForest` reached **0.9955** test accuracy (**0.9943** 5-fold CV); `XGBoost` reached **0.9909** test accuracy (**0.9915** 5-fold CV). The TF-IDF intent router achieved **0.9812** 5-fold CV accuracy and **1.0000** test accuracy (`1.0000` F1 across all four intents), while FAISS retrieval achieved **1.0000** `Recall@3` and **0.9500** `MRR@3`.

| Policy | Mean Reward ± Std | Mean Water Used (mm) | Water Saved vs Fixed (%) | Healthy Moisture Days (%) |
|---|---|---|---|---|
| Fixed Schedule (every 3 days) | 71.27 ± 66.16 | 480.00 | +0.00% | 42.20% |
| Threshold Rule | 152.82 ± 9.91 | 388.08 | +19.15% | 70.81% |
| DQN (30,000 steps) | 177.86 ± 7.92 | 386.64 | +19.45% | 85.65% |
| PPO (30,000 steps) | 177.10 ± 7.73 | 383.16 | +20.17% | 85.16% |

Table 9: Reinforcement Learning vs Baseline Irrigation Policies Over 100 Seeded 120-Day Episodes

### Integration Testing

- **Agent-to-Tool Pipelines (`tests/test_agent.py`):** Verified `router_node` routes disease, crop, irrigation, and general queries accurately and confirmed `run_agrimind_agent` executes full end-to-end offline flows—including leaf image attachment triggering `image_input` routing, Grad-CAM generation, KB retrieval, and `is_grounded == True`.

### Performance Testing

Warm CPU inference latency was measured across repeated calls after singleton model initialization (`report/benchmark_metrics.json`):

| Measured Operation | Warm CPU Latency (ms) |
|---|---|
| RL PPO Single-Day Action (`predict_irrigation_action`) | 0.57 |
| Intent Classification (`classify_intent`) | 0.71 |
| FAISS Knowledge Base Retrieval (`retrieve_kb`, top-3) | 12.99 |
| MobileNetV2 Forward Pass (`with_gradcam=False`) | 19.98 |
| MobileNetV2 + Grad-CAM Overlay (`with_gradcam=True`) | 35.87 |
| Crop Recommendation (`predict_crop`, RandomForest) | 40.03 |
| Full LangGraph Disease Agent (Offline, Image + Grad-CAM + RAG) | 54.54 |
| Full LangGraph Crop Agent (Offline, RF + RAG) | 65.21 |

Table 10: Measured Warm CPU Inference Latency Across AgriMind Components

[[FIGURE: latency_benchmark.png | Measured Warm CPU Inference Latency Across AgriMind Subsystems]]

### Robustness Testing

- **Noisy and Blurred Leaf Images:** Perturbing a `Corn_(maize)___Common_rust_` test sample (`0.9822` baseline confidence) with Gaussian blur (`radius=2.0`) reduced confidence to **0.1722** (misclassified as `Tomato___Late_blight`), while `±25` additive pixel noise reduced confidence to **0.2493** (`Corn_(maize)___healthy`). This quantifies sensitivity to severely degraded imaging and motivates pre-inference blur detection in field deployment.
- **Out-of-Range Tabular Inputs & Missing Key:** Passing extreme soil inputs (`N=200, P=0, K=300, temperature=50, ph=3.0, rainfall=400`) returned a valid bounded probability prediction (`apple`, `0.19`) without crashing; deleting `GROQ_API_KEY` cleanly triggered `offline` mode across RAG and LangGraph.

### Security Testing

- **Secret Isolation (`tests/test_config.py::test_env_key_not_hardcoded`):** Verified `get_groq_api_key()` returns `None` when `GROQ_API_KEY` is absent from environment variables, `.env` is ignored via `.gitignore`, and `.env.example` contains empty placeholder values only.

## Quality Assurance Measures:

- **Fixed Random Seeds:** `RANDOM_SEED = 42` controls NumPy, Python `random`, PyTorch CPU/CUDA generators, scikit-learn splits, and SB3 RL training.
- **Automated Regression Suite:** Running `pytest -v` verified **12/12** passing tests (`test_config.py`: 3, `test_ml.py`: 1, `test_dl.py`: 1, `test_nlp.py`: 2, `test_rl.py`: 2, `test_agent.py`: 2, `test_ui.py`: 1).
- **Consolidated Report Generation:** `src/generate_report.py` programmatically aggregates JSON metrics into `reports/RESULTS.md`, preventing manual copy errors.

| Test Module | Tests | Scope Verified | Status |
|---|---|---|---|
| `tests/test_config.py` | 3 | Directory creation, config defaults, global seed, missing API key handling | PASSED |
| `tests/test_ml.py` | 1 | Kaggle dataset loading, RF vs XGBoost 5-fold CV, plots, `predict_crop()` | PASSED |
| `tests/test_dl.py` | 1 | MobileNetV2 training, early stopping, per-class F1, Grad-CAM overlay | PASSED |
| `tests/test_nlp.py` | 2 | 200-query intent classifier, FAISS `Recall@3`, offline `[note.md]` citations | PASSED |
| `tests/test_rl.py` | 2 | `IrrigationEnv` contract, 30k-step PPO/DQN training, 100-episode baseline beats | PASSED |
| `tests/test_agent.py` | 2 | Router accuracy across 4 intents, image override, offline critic grounding | PASSED |
| `tests/test_ui.py` | 1 | Streamlit 4-tab headless `AppTest` initialization without exceptions | PASSED |

Table 11: Summary of Automated Pytest Verification Suite (`12 passed in 153.40 s`)

