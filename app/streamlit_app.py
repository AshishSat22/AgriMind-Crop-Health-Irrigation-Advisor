"""AgriMind Streamlit Web Application (4 Tabs: Diagnose, Crop Advisor, Irrigation Planner, Ask AgriMind)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

# Ensure `agrimind/` is on sys.path when launched via `streamlit run app/streamlit_app.py`
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.agents.graph import run_agrimind_agent
from src.config import DL_CFG, GROQ_MODEL, RL_CFG, is_online_llm_available
from src.dl.disease_cnn import predict_disease
from src.ml.crop_recommender import predict_crop
from src.nlp.rag import retrieve_kb
from src.rl.evaluate import (
    fixed_schedule_policy,
    predict_irrigation_action,
    run_episode,
    threshold_rule_policy,
)
from src.rl.irrigation_env import IrrigationEnv

st.set_page_config(
    page_title="AgriMind — Multi-Agent Crop Health & Irrigation Advisor",
    page_icon="🌱",
    layout="wide",
)

# Sidebar status
with st.sidebar:
    st.title("🌱 AgriMind")
    st.caption("Multi-Agent Crop Health & Irrigation Advisor")
    if is_online_llm_available():
        st.success(f"LLM Mode: Online (Groq `{GROQ_MODEL}`)")
    else:
        st.warning("LLM Mode: Offline Fallback (`GROQ_API_KEY` not set in `.env`)")
        st.caption("All ML, CNN+Grad-CAM, FAISS RAG, RL, and LangGraph routing run locally.")

    st.divider()
    st.markdown("**Architecture Modules**")
    st.markdown(
        "- **DL:** MobileNetV2 + Grad-CAM\n"
        "- **ML:** RandomForest / XGBoost\n"
        "- **NLP:** TF-IDF Intent + FAISS MiniLM RAG\n"
        "- **RL:** SB3 PPO & DQN (`IrrigationEnv`)\n"
        "- **Agent:** LangGraph Router → Tool → Synthesizer → Critic"
    )

st.title("AgriMind: Multi-Agent Crop Health & Irrigation Advisor")

tab_diag, tab_crop, tab_irr, tab_chat = st.tabs(
    ["🔬 Diagnose", "🌾 Crop Advisor", "💧 Irrigation Planner", "🤖 Ask AgriMind"]
)

# ---------------------------------------------------------------------------
# TAB 1: DIAGNOSE (Upload + Grad-CAM)
# ---------------------------------------------------------------------------
with tab_diag:
    st.subheader("Leaf Disease Diagnosis & Grad-CAM Explainability")
    col_in, col_res = st.columns([1, 2])

    with col_in:
        uploaded_leaf = st.file_uploader(
            "Upload a leaf photo (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            key="diag_uploader",
        )
        sample_images: list[Path] = []
        if DL_CFG.dataset_dir.exists():
            sample_images = sorted(
                p
                for cdir in DL_CFG.dataset_dir.iterdir()
                if cdir.is_dir()
                for p in list(cdir.glob("*.png"))[:1] + list(cdir.glob("*.jpg"))[:1]
            )
        selected_sample = None
        if sample_images:
            labels = ["(None)"] + [f"{p.parent.name} / {p.name}" for p in sample_images]
            choice = st.selectbox("Or pick a sample leaf from dataset:", labels)
            if choice != "(None)":
                selected_sample = sample_images[labels.index(choice) - 1]

    pil_leaf: Image.Image | None = None
    if uploaded_leaf is not None:
        pil_leaf = Image.open(uploaded_leaf).convert("RGB")
    elif selected_sample is not None:
        pil_leaf = Image.open(selected_sample).convert("RGB")

    with col_res:
        if pil_leaf is None:
            st.info("Upload a leaf image or choose a sample leaf on the left to run diagnosis.")
        else:
            with st.spinner("Running MobileNetV2 + Grad-CAM..."):
                diag = predict_disease(pil_leaf, with_gradcam=True, top_k=3)

            c1, c2 = st.columns(2)
            c1.image(pil_leaf, caption="Input Leaf Image", use_container_width=True)
            if diag["gradcam_image"] is not None:
                c2.image(
                    diag["gradcam_image"],
                    caption=f"Grad-CAM Focus ({diag['display_name']})",
                    use_container_width=True,
                )

            st.success(
                f"**Predicted Condition:** {diag['display_name']} "
                f"(Confidence: {diag['confidence']*100:.1f}%)"
            )
            st.dataframe(pd.DataFrame(diag["top_k"]), use_container_width=True, hide_index=True)

            kb_hits = retrieve_kb(f"{diag['display_name']} treatment control", top_k=2)
            if kb_hits:
                with st.expander("📚 Retrieved Treatment Notes", expanded=True):
                    for hit in kb_hits:
                        st.markdown(f"**[{hit['source']}]** *(score: {hit['score']:.3f})*")
                        st.write(hit["text"])


# ---------------------------------------------------------------------------
# TAB 2: CROP ADVISOR (Sliders)
# ---------------------------------------------------------------------------
with tab_crop:
    st.subheader("Soil & Weather Crop Recommendation")
    s1, s2, s3 = st.columns(3)
    with s1:
        n_val = st.slider("Nitrogen (N)", 0, 140, 80)
        p_val = st.slider("Phosphorus (P)", 5, 145, 48)
        k_val = st.slider("Potassium (K)", 5, 205, 40)
    with s2:
        temp_val = st.slider("Temperature (°C)", 8.0, 44.0, 24.0, step=0.5)
        hum_val = st.slider("Humidity (%)", 14.0, 100.0, 82.0, step=1.0)
    with s3:
        ph_val = st.slider("Soil pH", 3.5, 9.5, 6.4, step=0.1)
        rain_val = st.slider("Rainfall (mm)", 20.0, 300.0, 220.0, step=5.0)

    if st.button("Recommend Best Crop", type="primary"):
        crop_res = predict_crop(
            N=n_val,
            P=p_val,
            K=k_val,
            temperature=temp_val,
            humidity=hum_val,
            ph=ph_val,
            rainfall=rain_val,
            top_k=3,
        )
        st.success(
            f"**Recommended Crop:** {crop_res['recommended_crop'].title()} "
            f"(Confidence: {crop_res['confidence']*100:.1f}%, Model: {crop_res['model_used']})"
        )
        top_df = pd.DataFrame(crop_res["top_k"])
        st.bar_chart(top_df.set_index("crop")["probability"])

        kb_crop = retrieve_kb(f"{crop_res['recommended_crop']} cultivation care", top_k=2)
        if kb_crop:
            with st.expander("📚 Agronomy Care Notes"):
                for hit in kb_crop:
                    st.markdown(f"**[{hit['source']}]**")
                    st.write(hit["text"])


# ---------------------------------------------------------------------------
# TAB 3: IRRIGATION PLANNER (RL Policy vs Baselines)
# ---------------------------------------------------------------------------
with tab_irr:
    st.subheader("Reinforcement Learning Irrigation Planner (PPO vs Baselines)")

    st.markdown("#### 1. Single-Day Field Decision")
    i1, i2, i3, i4, i5 = st.columns(5)
    moist_pct = i1.slider("Soil Moisture (%)", 10, 95, 38)
    stage_label = i2.selectbox(
        "Growth Stage",
        ["0 - Initial", "1 - Vegetative", "2 - Flowering", "3 - Ripening"],
        index=2,
    )
    rain_fc = i3.slider("24h Rain Forecast (mm)", 0.0, 40.0, 0.0, step=1.0)
    temp_irr = i4.slider("Temperature (°C)", 12.0, 40.0, 30.0, step=0.5, key="irr_temp")
    day_irr = i5.slider("Season Day", 0, 119, 65)

    stage_idx = int(stage_label.split(" ")[0])
    single_rec = predict_irrigation_action(
        soil_moisture=moist_pct / 100.0,
        growth_stage=stage_idx,
        forecast_rainfall_mm=rain_fc,
        temperature_c=temp_irr,
        day=day_irr,
    )
    st.info(f"**PPO Policy Action:** {single_rec['recommendation']}")

    st.divider()
    st.markdown("#### 2. 120-Day Season Simulation (PPO vs Baselines)")
    sim_col1, sim_col2 = st.columns([1, 3])
    with sim_col1:
        sim_seed = st.number_input("Weather Seed", min_value=0, max_value=9999, value=42, step=1)
        run_sim = st.button("Simulate 120-Day Season", type="primary")

    if run_sim:
        from stable_baselines3 import PPO

        ppo_model = PPO.load(str(RL_CFG.ppo_model_path), device="cpu")
        env = IrrigationEnv(episode_days=RL_CFG.episode_days)

        ppo_ep = run_episode(
            env,
            lambda obs, _d: int(ppo_model.predict(obs, deterministic=True)[0]),
            seed=int(sim_seed),
            record_trajectory=True,
        )
        thresh_ep = run_episode(env, threshold_rule_policy, seed=int(sim_seed), record_trajectory=True)
        fixed_ep = run_episode(env, fixed_schedule_policy, seed=int(sim_seed), record_trajectory=True)

        m1, m2, m3 = st.columns(3)
        saved_vs_fixed = 100.0 * (fixed_ep["total_water_mm"] - ppo_ep["total_water_mm"]) / max(
            1e-6, fixed_ep["total_water_mm"]
        )
        m1.metric("PPO Cumulative Reward", f"{ppo_ep['total_reward']:.1f}", f"{ppo_ep['total_reward'] - fixed_ep['total_reward']:+.1f} vs Fixed")
        m2.metric("PPO Water Used", f"{ppo_ep['total_water_mm']:.0f} mm", f"{saved_vs_fixed:+.1f}% saved vs Fixed")
        m3.metric("PPO Healthy Moisture Days", f"{ppo_ep['healthy_day_pct']:.1f}%")

        df_ppo = pd.DataFrame(ppo_ep["trajectory"])
        df_fix = pd.DataFrame(fixed_ep["trajectory"])
        df_thr = pd.DataFrame(thresh_ep["trajectory"])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
        ax1.fill_between(df_ppo["day"], df_ppo["band_low"], df_ppo["band_high"], color="#c7e9c0", alpha=0.55, label="Healthy Band")
        ax1.plot(df_ppo["day"], df_ppo["soil_moisture"], color="#1b7837", lw=2, label="PPO")
        ax1.plot(df_thr["day"], df_thr["soil_moisture"], color="#d95f02", lw=1.4, linestyle=":", label="Threshold Rule")
        ax1.plot(df_fix["day"], df_fix["soil_moisture"], color="#7f7f7f", lw=1.4, linestyle="--", label="Fixed Schedule")
        ax1.set_ylabel("Soil Moisture")
        ax1.set_title(f"120-Day Soil Moisture Trajectory (Seed={int(sim_seed)})")
        ax1.legend(loc="upper right")
        ax1.grid(alpha=0.25)

        ax2.bar(df_ppo["day"], df_ppo["water_mm"], width=0.6, color="#1b7837", alpha=0.85, label="PPO Irrigation (mm)")
        ax2.plot(df_ppo["day"], df_ppo["rain_mm"], color="#2b8cbe", lw=1.5, label="Actual Rain (mm)")
        ax2.set_xlabel("Day")
        ax2.set_ylabel("Water (mm)")
        ax2.legend(loc="upper right")
        ax2.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    if RL_CFG.metrics_csv_path.exists():
        with st.expander("📊 100-Episode Benchmark Summary Table"):
            st.dataframe(pd.read_csv(RL_CFG.metrics_csv_path), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# TAB 4: ASK AGRIMIND (LangGraph Multi-Agent Chat)
# ---------------------------------------------------------------------------
with tab_chat:
    st.subheader("Ask AgriMind (LangGraph Multi-Agent Orchestrator)")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    chat_img = st.file_uploader(
        "Optional: Attach a leaf photo with your question",
        type=["jpg", "jpeg", "png"],
        key="chat_leaf_uploader",
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("gradcam") is not None:
                st.image(msg["gradcam"], caption="Grad-CAM Overlay", width=260)

    prompt = st.chat_input("Ask about crop selection, leaf diseases, irrigation, or soil care...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        temp_img_path: str | None = None
        if chat_img is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                Image.open(chat_img).convert("RGB").save(tmp.name)
                temp_img_path = tmp.name

        with st.chat_message("assistant"):
            with st.spinner("AgriMind agent routing, running tools, and verifying grounding..."):
                result = run_agrimind_agent(query=prompt, image_path=temp_img_path)

            answer = result["final_answer"]
            meta = (
                f"Route: `{result.get('intent')}` ({result.get('router_method')}, "
                f"conf={result.get('intent_confidence', 0):.2f}) | "
                f"Grounded: `{result.get('is_grounded')}` | "
                f"Revisions: `{result.get('revision_count', 0)}` | "
                f"Mode: `{result.get('mode')}`"
            )
            st.markdown(answer)
            st.caption(meta)
            gradcam_img = result.get("gradcam_image")
            if gradcam_img is not None:
                st.image(gradcam_img, caption="Grad-CAM Overlay", width=260)

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": meta,
                "gradcam": gradcam_img,
            }
        )

