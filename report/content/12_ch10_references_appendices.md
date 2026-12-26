# CHAPTER 10: REFERENCES AND APPENDICES

## Verified References and Official Documentation

- Indian Institute of Information Technology Allahabad (IIIT-A) Official Portal: https://www.iiita.ac.in/
- IIIT Allahabad — About Us: https://www.iiita.ac.in/about-us
- IIIT Allahabad — Vision & Mission: https://www.iiita.ac.in/vision-mission
- IIIT Allahabad — Department of Electronics & Communication Engineering: https://www.iiita.ac.in/department-electronics-and-communication-engineering/home
- IIIT Allahabad — Research Laboratories Registry: https://www.iiita.ac.in/research-labs
- IIIT Allahabad — Center for Intelligent Robotics (CIR): https://www.iiita.ac.in/center-intelligent-robotics-cir
- PyTorch Official Documentation: https://docs.pytorch.org/docs/stable/index.html
- torchvision Official Documentation: https://docs.pytorch.org/vision/stable/index.html
- scikit-learn Official Documentation: https://scikit-learn.org/stable/
- XGBoost Official Documentation: https://xgboost.readthedocs.io/en/stable/
- Gymnasium Official Documentation: https://gymnasium.farama.org/
- Stable-Baselines3 Official Documentation: https://stable-baselines3.readthedocs.io/en/master/
- FAISS Official Documentation: https://faiss.ai/
- Sentence-Transformers Official Documentation: https://www.sbert.net/
- LangGraph Official Documentation: https://langchain-ai.github.io/langgraph/
- Groq API Documentation: https://console.groq.com/docs/overview
- Streamlit Official Documentation: https://docs.streamlit.io/
- Kaggle Crop Recommendation Dataset (`atharvaingle/crop-recommendation-dataset`): https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
- Kaggle PlantVillage Disease Dataset (`emmarex/plantdisease`): https://www.kaggle.com/datasets/emmarex/plantdisease

## Appendix A: Project Folder Structure

[[FIGURE: folder_tree_diagram.png | Complete AgriMind Repository Directory Tree]]

## Appendix B: Key Configuration Excerpt (`src/config.py`, Secrets Removed)

- `RANDOM_SEED = 42`, `PLOT_DPI = 300`, `GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")`.
- `get_groq_api_key()` reads `GROQ_API_KEY` dynamically from environment / `.env` and returns `None` when absent; no secret key is stored in source control.
- `MLConfig`: `test_size=0.2`, `cv_folds=5`, `feature_columns=("N", "P", "K", "temperature", "humidity", "ph", "rainfall")`.
- `DLConfig`: `image_size=160`, `batch_size=16`, `epochs=8`, `learning_rate=3e-4`, `patience=3`, `max_classes=8`, `backbone="mobilenet_v2"`.
- `NLPConfig`: `embedding_model="sentence-transformers/all-MiniLM-L6-v2"`, `top_k=3`, `chunk_size=500`, `chunk_overlap=80`.
- `RLConfig`: `episode_days=120`, `total_timesteps=30000`, `eval_episodes=100`.

## Appendix C: Glossary of Technical Terms

- **CNN (Convolutional Neural Network):** Deep neural network architecture utilizing spatial convolution filters for image classification (`MobileNetV2`).
- **Grad-CAM (Gradient-weighted Class Activation Mapping):** Post-hoc explainability technique computing class-specific spatial heatmaps from final convolutional gradients.
- **5-Fold Stratified Cross-Validation:** Resampling procedure partitioning training data into five class-balanced folds to estimate generalization variance.
- **TF-IDF (Term Frequency-Inverse Document Frequency):** Lexical weighting scheme transforming text into sparse n-gram feature vectors.
- **FAISS (Facebook AI Similarity Search):** High-speed vector index supporting cosine-similarity dense retrieval over 384-dimensional embeddings.
- **RAG (Retrieval-Augmented Generation):** Architecture grounding LLM responses in retrieved domain documents with explicit citations.
- **MDP (Markov Decision Process):** Mathematical framework (`State`, `Action`, `Transition`, `Reward`) underlying sequential reinforcement learning.
- **PPO (Proximal Policy Optimization) & DQN (Deep Q-Network):** On-policy actor-critic and off-policy value-based RL algorithms implemented via Stable-Baselines3.
- **LangGraph StateGraph:** Stateful directed graph framework orchestrating router, tool execution, synthesis, and critic verification nodes.

