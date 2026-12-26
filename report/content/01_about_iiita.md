# ABOUT IIIT ALLAHABAD

## Institute Overview and Campus

The **Indian Institute of Information Technology Allahabad (IIIT-A)** was established in **1999** by the Government of India as a Centre of Excellence in Information Technology and allied disciplines. The institute was conferred **Deemed University** status in the year **2000** and was subsequently declared an **Institute of National Importance** by an Act of Parliament (IIIT Act) in **2014**. Situated on a **100-acre** residential campus at **Deoghat, Jhalwa, Prayagraj, Uttar Pradesh**, the campus layout follows a distinctive Penrose Geometry pattern integrating academic blocks, computing centres, research laboratories, and student residences on a unified high-speed institute network.

[[FIGURE: placeholder_photo_campus.png | Placeholder for IIIT Allahabad Campus, Deoghat, Jhalwa, Prayagraj]]

## Vision and Mission of IIIT Allahabad {underline}

**Vision:** To strive perpetually in developing knowledgeable, skilled and ethical human resource which contributes to cutting edge translational research in the areas of Information and Communication Technologies (ICT) and Allied Sciences.

**Mission:** To be a unique, world-class and pace-setting institution towards nucleation as an "Apex Centre of Excellence" in the area of ICT and Allied Sciences for enhancing India's technological strength.

**Institutional Charter Highlights:**

- **Scientific Temperament:** Instill a scientific temperament and research attitude in human resources with persistent observance of academic rigor and entrepreneurial orientation.
- **Holistic Community:** Build a multi-faceted, holistic, and inclusive scientific community that translates fundamental sciences into practical technological and managerial solutions.
- **Global Linkages:** Promote national and international academic mobility and collaborative research to establish benchmark engineering practices in service of the nation.

## Academic Departments and Research Infrastructure

Academic and research activities at IIIT Allahabad are organized across four core departments: **Department of Information Technology (IT)**, **Department of Electronics and Communication Engineering (ECE)**, **Department of Applied Sciences**, and **Department of Management Studies**. According to the institute's official research laboratories registry, **66** specialized laboratories operate across these four departments, supplemented by interdisciplinary research centres such as the **Center for Intelligent Robotics (CIR)** and the **Center for Cognitive Computing (CCC)**.

The **Department of Electronics and Communication Engineering (ECE)** operates **24** laboratories spanning embedded systems, sensing, microelectronics, and wireless communications, including the **Embedded System Lab**, **VLSI Design Lab**, **VLSI Fabrication Lab**, **Fiber Optic Sensor Research Lab**, **Mobile and Wireless Networks Lab**, **PCB Design and Fabrication Lab**, **Digital Electronics Lab**, and **M.Tech ECE Lab**.

[[FIGURE: placeholder_photo_ece.png | Placeholder for Department of Electronics and Communication Engineering, IIIT Allahabad]]

## About the Department of ECE and the Research Guide

The Department of ECE bridges physical hardware sensing—such as agricultural soil moisture probes, micro-controller telemetry, and optical cameras—with signal processing, embedded intelligence, and communication networks. This project was carried out under the guidance of **Dr. Surya Prakash**, Department of Electronics and Communication Engineering, IIIT Allahabad [VERIFY: guide designation and exact laboratory room affiliation]. Under his supervision, the AgriMind software architecture was designed so its perception, prediction, and reinforcement learning irrigation modules align cleanly with downstream embedded and IoT field deployment.

[[FIGURE: placeholder_photo_cir.png | Placeholder for Research Laboratory / Center for Intelligent Robotics, IIIT Allahabad]]

## Tools, Platforms and Computing Resources Used During the Internship

1. **Python 3.13 & Scientific Stack (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`)**
Features:
- **Array & DataFrame Processing:** Vectorized numerical simulation (`numpy 2.3.5`) and tabular feature engineering (`pandas 2.3.3`).
- **Publication Plotting:** High-resolution **300 DPI** chart rendering (`matplotlib 3.10.7`, `seaborn 0.13.2`) for confusion matrices, learning curves, and policy comparisons.
Benefits:
- **Unified Ecosystem:** Enables seamless handoff between classical tabular ML, deep learning tensors, and RL environments in a single runtime.

2. **PyTorch & torchvision (`torch 2.11.0+cpu`, `torchvision 0.26.0`)**
Features:
- **Transfer Learning:** Supports pretrained **MobileNetV2** and **EfficientNet-B0** image classification backbones with custom fine-tuning.
- **Hook-Based Explainability:** Exposes forward activations and backward gradients for real-time **Grad-CAM** visual explanations.
Benefits:
- **CPU Accessibility:** Compact inverted-residual architectures allow rapid training and **19.98 ms** forward inference on standard CPU hardware.

3. **scikit-learn (`1.7.2`) & XGBoost (`3.4.1`)**
Features:
- **Ensemble Classifiers:** Implements **RandomForestClassifier** and **XGBClassifier** alongside stratified **5-fold cross-validation**.
- **NLP Pipeline:** Provides **TfidfVectorizer** (unigrams and bigrams) and **LogisticRegression** for deterministic intent classification.
Benefits:
- **Interpretability & Speed:** Extracts normalized feature importances directly from trained tree ensembles with sub-50 ms inference.

4. **Gymnasium (`1.4.0`) & Stable-Baselines3 (`2.9.2`)**
Features:
- **Custom Environment API:** Standardizes `reset()` and `step()` contracts in `IrrigationEnv` across 120-day stochastic seasons.
- **Policy Optimization:** Trains both **PPO** (on-policy) and **DQN** (off-policy) Multi-Layer Perceptron agents.
Benefits:
- **Reproducible Benchmarking:** Seeded `np_random` weather generators allow fair paired comparisons across 100 evaluation episodes.

5. **Sentence-Transformers (`6.0.1`), FAISS (`faiss-cpu 1.16.0`) & LangGraph (`1.2.11`)**
Features:
- **Dense Vector Retrieval:** Indexes **all-MiniLM-L6-v2** 384-dimensional normalized embeddings inside `faiss.IndexFlatIP`.
- **Stateful Orchestration:** Implements a cyclic `StateGraph` (`router -> tool -> synthesizer -> critic`) with **Groq** (`llama-3.3-70b-versatile`) and offline fallback.
Benefits:
- **Grounded Reliability:** Enforces strict `[filename.md]` source citations and caps critic-driven revisions to one pass.

6. **Streamlit (`1.67.0`), pytest (`9.0.2`) & Antigravity IDE**
Features:
- **Interactive Dashboard:** Delivers four dedicated user workflows in `app/streamlit_app.py` with live charts and image uploads.
- **Automated Verification:** Executes 12 unit and integration tests via `pytest` covering configuration, training, routing, and UI rendering.
Benefits:
- **Report-Ready Reproducibility:** Persists every model checkpoint, JSON/CSV metric, and figure automatically from modular CLI entrypoints.

[[FIGURE: placeholder_photo_workstation.png | Placeholder for AgriMind Local Development and Evaluation Workstation]]

