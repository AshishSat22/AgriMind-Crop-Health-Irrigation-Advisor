#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/6] Training & evaluating Crop Recommendation ML models (RandomForest vs XGBoost)..."
python -m src.ml.crop_recommender

echo "[2/6] Training & evaluating Leaf Disease CNN (MobileNetV2 + Grad-CAM)..."
python -m src.dl.disease_cnn

echo "[3/6] Training Intent Classifier & building FAISS RAG index..."
python -m src.nlp.intent_classifier
python -m src.nlp.rag

echo "[4/6] Training & evaluating RL Irrigation agents (PPO & DQN vs Baselines)..."
python -m src.rl.train_ppo
python -m src.rl.evaluate

echo "[5/6] Generating consolidated reports/RESULTS.md..."
python -m src.generate_report

echo "[6/6] Running pytest suite..."
pytest -v

echo "Done! Launch UI with: streamlit run app/streamlit_app.py"

