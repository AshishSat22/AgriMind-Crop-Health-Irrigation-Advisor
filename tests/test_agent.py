"""Phase 6 tests: LangGraph router, tool orchestration, offline mode, and critic loop."""

from __future__ import annotations

from src.agents.graph import router_node, run_agrimind_agent
from src.config import DL_CFG


def test_agent_router_intents(monkeypatch) -> None:
    """Verify router selects the correct tool route for each intent category."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert router_node({"query": "My tomato leaves have dark concentric spots"})["intent"] == "disease"
    assert router_node({"query": "Which crop grows best with N=90 P=45 K=40 pH=6.5?"})["intent"] == "crop"
    assert router_node({"query": "Should I irrigate if soil moisture is 28%?"})["intent"] == "irrigation"
    assert router_node({"query": "How do I raise acidic soil pH with lime?"})["intent"] == "general"


def test_agent_end_to_end_offline_mode(monkeypatch) -> None:
    """Verify end-to-end execution across all routes without a Groq API key."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    crop_state = run_agrimind_agent("Recommend a crop for N=80 P=45 K=40 pH 6.4 rainfall 230mm")
    assert crop_state["intent"] == "crop"
    assert crop_state["is_grounded"] is True
    assert crop_state["mode"] == "offline"
    assert crop_state["final_answer"]

    irr_state = run_agrimind_agent("My soil moisture is 32%, temperature 30C, should I water?")
    assert irr_state["intent"] == "irrigation"
    assert irr_state["is_grounded"] is True
    assert "Irrigation" in irr_state["final_answer"]

    rag_state = run_agrimind_agent("How do I treat tomato early blight?")
    assert "[tomato_early_blight.md]" in rag_state["final_answer"]

    # Image-driven disease route
    sample_dir = next(p for p in DL_CFG.dataset_dir.iterdir() if p.is_dir())
    sample_img = next(p for p in sample_dir.iterdir() if p.is_file())
    img_state = run_agrimind_agent("Please inspect this leaf photo", image_path=sample_img)
    assert img_state["intent"] == "disease"
    assert img_state["router_method"] == "image_input"
    assert img_state["gradcam_image"] is not None
    assert img_state["is_grounded"] is True

