# AgriMind Report Fact-Check Ledger (`FACT_CHECK.md`)

Every quantitative metric, dataset count, hyperparameter, latency measurement, and institutional fact reported in `AgriMind_Internship_Report.docx` maps directly to a verified repository file or official URL below.

## 1. Repository & Codebase Metrics
| Claimed Fact / Number | Exact Source File / Command | Key / Evidence |
|---|---|---|
| 28 Python files, 3,960 LOC | Repository Python file inventory command | Sum of `.py` files across `app/`, `src/`, `tests/` |
| 12 `pytest` tests passed in 153.40 s across 7 test files | `pytest -v` output (`tests/test_*.py`) | `test_config.py` (3), `test_ml.py` (1), `test_dl.py` (1), `test_nlp.py` (2), `test_rl.py` (2), `test_agent.py` (2), `test_ui.py` (1) |
| `RANDOM_SEED = 42`, `PLOT_DPI = 300`, `GROQ_MODEL = "llama-3.3-70b-versatile"` | `src/config.py` | Constants & default env model |

## 2. Classical ML (`reports/ml_metrics.json`, `src/ml/crop_recommender.py`)
| Metric / Value | Source File | JSON Key / Field |
|---|---|---|
| Dataset: 2,200 rows, 22 crops, 7 features, 1,760 train / 440 test, 5-fold CV | `reports/ml_metrics.json` | `num_rows`, `num_classes`, `train_rows`, `test_rows`, `cv_folds` |
| RandomForest (best): CV Acc `0.9943 ± 0.0048`, CV F1 `0.9943 ± 0.0048`, Test Acc `0.9955`, Test F1 `0.9955` | `reports/ml_metrics.json` | `models[0]` |
| XGBoost: CV Acc `0.9915 ± 0.0031`, CV F1 `0.9915 ± 0.0031`, Test Acc `0.9909`, Test F1 `0.9908` | `reports/ml_metrics.json` | `models[1]` |
| Feature Importances: `rainfall=0.2196`, `humidity=0.2171`, `K=0.1808`, `P=0.1513`, `N=0.1034`, `temperature=0.0755`, `ph=0.0523` | `reports/ml_metrics.json` | `best_feature_importance` |
| RF `n_estimators=200`; XGB `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.9`, `colsample_bytree=0.9` | `src/ml/crop_recommender.py` | `train_and_evaluate_crop_models` |

## 3. Deep Learning & Grad-CAM (`reports/dl_metrics.json`, `src/dl/disease_cnn.py`, `src/dl/gradcam.py`)
| Metric / Value | Source File | JSON Key / Field |
|---|---|---|
| `dataset_source="synthetic_fallback"`, `backbone="mobilenet_v2"`, `num_classes=8`, 320 images (223 train / 49 val / 48 test) | `reports/dl_metrics.json` | `dataset_source`, `backbone`, `num_classes`, `train_samples`, `val_samples`, `test_samples` |
| 5 epochs trained, `test_loss=0.1803`, `test_accuracy=0.8958`, `test_macro_f1=0.8889` | `reports/dl_metrics.json` | `epochs_trained`, `test_loss`, `test_accuracy`, `test_macro_f1` |
| Per-class F1 (`support=6` each): `Corn_(maize)___Common_rust_` `1.0000`, `Corn_(maize)___healthy` `1.0000`, `Potato___Early_blight` `1.0000`, `Potato___healthy` `0.6667`, `Tomato___Bacterial_spot` `1.0000`, `Tomato___Early_blight` `1.0000`, `Tomato___Late_blight` `1.0000`, `Tomato___healthy` `0.4444` | `reports/dl_metrics.json` | `per_class_metrics` |
| `image_size=160`, `batch_size=16`, `lr=3e-4`, `patience=3`, `alpha=0.45` | `src/config.py`, `src/dl/gradcam.py` | `DLConfig`, `overlay_heatmap_on_image` |

## 4. NLP Intent Classification & FAISS RAG (`reports/nlp_intent_metrics.json`, `reports/rag_metrics.json`)
| Metric / Value | Source File | JSON Key / Field |
|---|---|---|
| 200 queries (50/intent, 160 train / 40 test), 5-fold CV Acc `0.9812`, CV F1 `0.9806`, Test Acc `1.0000`, Test F1 `1.0000` | `reports/nlp_intent_metrics.json` | `num_queries`, `cv_accuracy_mean`, `cv_f1_macro_mean`, `test_accuracy`, `test_macro_f1` |
| 17 markdown notes (`data/kb/*.md`), 33 chunks, `chunk_size=500`, `chunk_overlap=80`, `dim=384`, `all-MiniLM-L6-v2` | `reports/rag_metrics.json`, `src/config.py` | `num_notes`, `num_chunks`, `embedding_dim`, `NLPConfig` |
| `Recall@3 = 1.0000`, `MRR@3 = 0.9500` on 10 curated queries | `reports/rag_metrics.json` | `recall_at_3`, `mrr_at_3`, `num_eval_queries` |

## 5. Reinforcement Learning (`reports/rl_metrics.json`, `src/rl/irrigation_env.py`, `src/rl/train_ppo.py`)
| Metric / Value | Source File | JSON Key / Field |
|---|---|---|
| `100` eval episodes, `120` days/episode, `30,000` training timesteps, actions `{0: 0.0, 1: 12.0, 2: 25.0}` mm | `reports/rl_metrics.json`, `src/rl/irrigation_env.py` | `eval_episodes`, `episode_days`, `ACTION_WATER_MM` |
| Fixed Schedule: `71.27 ± 66.16` reward, `480.00` mm water, `42.20%` healthy days, `0.00%` saved | `reports/rl_metrics.json` | `policies[0]` |
| Threshold Rule: `152.82 ± 9.91` reward, `388.08` mm water, `70.81%` healthy days, `+19.15%` saved | `reports/rl_metrics.json` | `policies[1]` |
| DQN: `177.86 ± 7.92` reward, `386.64` mm water, `85.65%` healthy days, `+19.45%` saved | `reports/rl_metrics.json` | `policies[2]` |
| PPO: `177.10 ± 7.73` reward, `383.16` mm water, `85.16%` healthy days, `+20.17%` saved | `reports/rl_metrics.json` | `policies[3]` |

## 6. Latency, Robustness & UI (`report/benchmark_metrics.json`)
| Metric / Value | Source File | JSON Key / Field |
|---|---|---|
| Latencies (ms): PPO `0.57`, Intent `0.71`, FAISS `12.99`, CNN `19.98`, CNN+GradCAM `35.87`, RF `40.03`, Agent Disease `54.54`, Agent Crop `65.21` | `report/benchmark_metrics.json` | `latency_ms` |
| Robustness: Orig `0.9822`, Gaussian blur `r=2.0` -> `0.1722` (`Tomato___Late_blight`), Noise `±25` -> `0.2493` (`Corn_(maize)___healthy`), OOB crop -> `apple` (`0.19`) | `report/benchmark_metrics.json` | `robustness` |
| Tab 2 UI screenshot prediction: `Rice` (`92.5%`, `RandomForest`); Tab 3 UI simulation (`seed=42`): `179.3` reward, `420 mm`, `+12.5% saved`, `87.5%` healthy days | `report/figures/ui_tab2_crop_advisor.png`, `ui_tab3_irrigation_planner.png` | Captured live Playwright renders |

## 7. IIIT Allahabad Institutional Facts
| Fact | Official Verified URL |
|---|---|
| Established 1999, Deemed University 2000, Institute of National Importance 2014; 100-acre campus at Deoghat, Jhalwa, Penrose Geometry pattern | `https://www.iiita.ac.in/about-us` |
| Verbatim Vision, Mission, and Charter | `https://www.iiita.ac.in/vision-mission` |
| 4 departments (IT, ECE, Applied Sciences, Management Studies); 66 total labs, 24 ECE labs (Embedded System Lab, VLSI Design/Fab, Fiber Optic Sensor, Mobile & Wireless Networks, PCB Design, etc.) | `https://www.iiita.ac.in/research-labs` |
| Center for Intelligent Robotics (CIR) | `https://www.iiita.ac.in/center-intelligent-robotics-cir` |

