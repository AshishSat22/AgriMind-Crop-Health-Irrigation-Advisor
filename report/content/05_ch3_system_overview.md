# CHAPTER 3: SYSTEM OVERVIEW

## Conceptual Workflow & Lifecycle

AgriMind models farm advisory as a continuous four-stage closed-loop decision workflow:

1. **Multi-Modal Input Acquisition:** The farmer supplies a leaf photograph (`JPG`/`PNG`), numeric soil and weather parameters (`N`, `P`, `K`, `pH`, temperature, humidity, rainfall), irrigation field state (moisture, growth stage, 24-hour rain forecast, day), or a free-text question.
2. **Intent Classification and Routing:** The **LangGraph** router inspects whether an image was attached and runs the **TF-IDF + LogisticRegression** intent classifier (with optional **Groq** LLM fallback below **0.55** confidence) to select one of four specialized tools.
3. **Domain Inference & Retrieval:** The selected tool executes its trained ML, DL, or RL model and augments numeric predictions with relevant chunks retrieved from the **FAISS** agronomy knowledge base.
4. **Grounded Synthesis & Critic Verification:** A synthesizer node formats a farmer-friendly recommendation citing exact `[filename.md]` sources, and a critic node verifies factual consistency against tool outputs (allowing at most **1** revision cycle) before rendering the answer in **Streamlit**.

[[FIGURE: system_block_diagram.png | AgriMind Four-Layer System Block Diagram]]

## Key Subsystems

- **Leaf Disease Diagnosis Engine (`src/dl/disease_cnn.py`, `src/dl/gradcam.py`):** Uses a **MobileNetV2** backbone with **ImageNet** normalization, training-time geometric and color augmentations, and **Grad-CAM** hook extraction on `model.features[-1]` to superimpose lesion-attention heatmaps onto the original leaf image.
- **Crop Recommendation Engine (`src/ml/crop_recommender.py`):** Evaluates **RandomForestClassifier** (`n_estimators=200`) and **XGBClassifier** (`n_estimators=200`, `max_depth=6`, `lr=0.1`) via **5-fold** stratified cross-validation and automatically persists the top-performing model by test macro-F1.
- **NLP Intent Router & FAISS RAG (`src/nlp/intent_classifier.py`, `src/nlp/rag.py`):** Classifies farmer questions into `disease`, `crop`, `irrigation`, or `general` using unigram/bigram TF-IDF features (`max_features=3000`), and retrieves top-3 chunks (`chunk_size=500`, `overlap=80`) from **17** markdown notes using `all-MiniLM-L6-v2` embeddings in `faiss.IndexFlatIP`.
- **RL Irrigation Planner (`src/rl/irrigation_env.py`, `src/rl/train_ppo.py`, `src/rl/evaluate.py`):** Simulates **120-day** crop seasons across four phenological stages (`Initial`, `Vegetative`, `Flowering`, `Ripening`) with stochastic rainfall and evapotranspiration, comparing **PPO** and **DQN** against **Fixed Schedule** and **Threshold Rule** baselines.
- **LangGraph Orchestrator (`src/agents/graph.py`, `src/agents/tools.py`):** Compiles a stateful graph connecting `router`, `disease_tool`, `crop_tool`, `irrigation_tool`, `rag_tool`, `synthesizer`, and `critic` nodes, supporting both online **Groq** execution and deterministic offline fallback.
- **Streamlit Web Dashboard (`app/streamlit_app.py`):** Presents four interactive tabs (**Diagnose**, **Crop Advisor**, **Irrigation Planner**, and **Ask AgriMind**) backed by cached model loaders.

## Datasets Used

| Dataset / Knowledge Source | Purpose in AgriMind | Size & Classes | Source & Fallback | Train / Val / Test Split |
|---|---|---|---|---|
| Crop Recommendation CSV (`crop_recommendation.csv`) | Soil & climate crop classification | 2,200 rows, 22 crops, 7 features | Kaggle (`atharvaingle/crop-recommendation-dataset`); synthetic fallback available | 80% Train (1,760) / 20% Test (440), 5-fold CV |
| PlantVillage Leaf Dataset (`data/raw/plantvillage/`) | Leaf disease CNN & Grad-CAM | 320 images (160x160 RGB), 8 classes | `synthetic_fallback` used in run (`download_plantvillage.py` supports Kaggle `emmarex/plantdisease`) | 70% Train (223) / 15% Val (49) / 15% Test (48) |
| Farmer Intent Queries (`farmer_queries.csv`) | Intent router training & eval | 200 queries, 4 balanced intents (50 each) | Template-generated (`generate_synthetic_queries`, seed 42) | 80% Train (160) / 20% Test (40), 5-fold CV |
| Agronomy Knowledge Base (`data/kb/*.md`) | Grounded RAG treatment notes | 17 markdown notes -> 33 text chunks (384-d) | Authored curated agronomy notes in repo | Indexed in FAISS; evaluated on 10 curated queries |
| Irrigation Simulation (`IrrigationEnv`) | RL policy training & comparison | 120-day episodes, 5-D state, 3 actions | Stochastic weather simulator (`seed=42`, eval seeds `1000..1099`) | 30,000 train timesteps; 100 eval episodes |

Table 2: Inventory of Datasets, Knowledge Sources, and Splits Used in AgriMind

[[FIGURE: table_crop_dataset_head.png | Sample Records from the Kaggle Crop Recommendation Dataset]]

