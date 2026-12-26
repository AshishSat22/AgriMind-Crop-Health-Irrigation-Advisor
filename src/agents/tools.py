"""Model tool wrappers for the AgriMind LangGraph orchestrator."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.dl.disease_cnn import predict_disease
from src.ml.crop_recommender import predict_crop
from src.nlp.rag import answer_with_rag, retrieve_kb
from src.rl.evaluate import predict_irrigation_action


def _extract_float(pattern: str, text: str, default: float) -> tuple[float, bool]:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match:
        try:
            return float(match.group(1)), False
        except ValueError:
            pass
    return default, True


def run_disease_tool(
    query: str,
    image_path: str | Path | None = None,
) -> tuple[dict[str, Any], Any]:
    """Run Plant Disease CNN + Grad-CAM (if image supplied) and retrieve KB treatment notes."""
    gradcam_img = None
    if image_path is not None and Path(image_path).exists():
        dl_res = predict_disease(Path(image_path), with_gradcam=True, top_k=3)
        gradcam_img = dl_res.pop("gradcam_image", None)
        disease_query = f"{dl_res['display_name']} treatment symptoms control"
        kb_hits = retrieve_kb(disease_query, top_k=2)
        output = {
            "tool": "disease_tool",
            "has_image": True,
            "diagnosis": dl_res,
            "kb_notes": kb_hits,
            "citations": list(dict.fromkeys(hit["source"] for hit in kb_hits)),
        }
        return output, gradcam_img

    # Text-only symptom fallback via KB retrieval
    rag_res = answer_with_rag(query, top_k=3)
    output = {
        "tool": "disease_tool",
        "has_image": False,
        "diagnosis": None,
        "kb_notes": rag_res["retrieved"],
        "kb_answer": rag_res["answer"],
        "citations": rag_res["citations"],
    }
    return output, None


def run_crop_tool(
    query: str,
    soil_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the Crop Recommendation ML model using explicit or parsed soil/weather values."""
    params = dict(soil_params or {})
    defaults_used: list[str] = []

    spec = (
        ("N", r"\bN\s*[:=]?\s*(\d+(?:\.\d+)?)", 75.0),
        ("P", r"\bP\s*[:=]?\s*(\d+(?:\.\d+)?)", 45.0),
        ("K", r"\bK\s*[:=]?\s*(\d+(?:\.\d+)?)", 40.0),
        ("temperature", r"(\d+(?:\.\d+)?)\s*(?:°?C|deg|celsius|temp)", 25.0),
        ("humidity", r"(\d+(?:\.\d+)?)\s*%?\s*humidity|humidity\s*[:=]?\s*(\d+(?:\.\d+)?)", 75.0),
        ("ph", r"pH\s*[:=]?\s*(\d+(?:\.\d+)?)", 6.5),
        ("rainfall", r"(\d+(?:\.\d+)?)\s*mm\s*(?:rain|rainfall)?|rainfall\s*[:=]?\s*(\d+(?:\.\d+)?)", 120.0),
    )

    for key, pattern, default_val in spec:
        if key not in params or params[key] is None:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                val_str = next((g for g in match.groups() if g is not None), None)
                if val_str is not None:
                    params[key] = float(val_str)
                    continue
            params[key] = default_val
            defaults_used.append(key)

    pred = predict_crop(
        N=float(params["N"]),
        P=float(params["P"]),
        K=float(params["K"]),
        temperature=float(params["temperature"]),
        humidity=float(params["humidity"]),
        ph=float(params["ph"]),
        rainfall=float(params["rainfall"]),
        top_k=3,
    )
    kb_hits = retrieve_kb(f"{pred['recommended_crop']} cultivation soil care", top_k=2)
    return {
        "tool": "crop_tool",
        "prediction": pred,
        "defaults_used": defaults_used,
        "kb_notes": kb_hits,
        "citations": list(dict.fromkeys(hit["source"] for hit in kb_hits)),
    }


def run_irrigation_tool(
    query: str,
    irrigation_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the trained PPO RL irrigation policy using explicit or parsed field state."""
    params = dict(irrigation_params or {})
    defaults_used: list[str] = []

    if "soil_moisture" not in params:
        val, used_def = _extract_float(r"(?:moisture|moist)\s*(?:is|at|=|:)?\s*(\d+(?:\.\d+)?)", query, 45.0)
        # Convert percentage (0-100) to normalized [0, 1] if > 1.0
        params["soil_moisture"] = val / 100.0 if val > 1.0 else val
        if used_def:
            defaults_used.append("soil_moisture")

    if "forecast_rainfall_mm" not in params:
        val, used_def = _extract_float(
            r"(?:rain(?:fall)?(?:\s*forecast)?)\s*(?:is|of|=|:)?\s*(\d+(?:\.\d+)?)\s*mm",
            query,
            0.0,
        )
        params["forecast_rainfall_mm"] = val
        if used_def:
            defaults_used.append("forecast_rainfall_mm")

    if "temperature_c" not in params:
        val, used_def = _extract_float(r"(\d+(?:\.\d+)?)\s*°?\s*C\b", query, 28.0)
        params["temperature_c"] = val
        if used_def:
            defaults_used.append("temperature_c")

    if "growth_stage" not in params:
        q_low = query.lower()
        if "initial" in q_low or "seedling" in q_low:
            params["growth_stage"] = 0
        elif "vegetative" in q_low:
            params["growth_stage"] = 1
        elif "flower" in q_low or "silking" in q_low or "tassel" in q_low:
            params["growth_stage"] = 2
        elif "ripen" in q_low or "harvest" in q_low:
            params["growth_stage"] = 3
        else:
            params["growth_stage"] = 2
            defaults_used.append("growth_stage")

    if "day" not in params:
        val, used_def = _extract_float(r"day\s*(\d+)", query, 60.0)
        params["day"] = int(val)
        if used_def:
            defaults_used.append("day")

    rl_res = predict_irrigation_action(
        soil_moisture=float(params["soil_moisture"]),
        growth_stage=int(params["growth_stage"]),
        forecast_rainfall_mm=float(params["forecast_rainfall_mm"]),
        temperature_c=float(params["temperature_c"]),
        day=int(params["day"]),
    )
    kb_hits = retrieve_kb("irrigation soil moisture threshold rain forecast", top_k=2)
    return {
        "tool": "irrigation_tool",
        "policy_output": rl_res,
        "defaults_used": defaults_used,
        "kb_notes": kb_hits,
        "citations": list(dict.fromkeys(hit["source"] for hit in kb_hits)),
    }


def run_rag_tool(query: str, top_k: int = 3) -> dict[str, Any]:
    """Run FAISS RAG over agronomy markdown notes with strict citation tracking."""
    rag_res = answer_with_rag(query, top_k=top_k)
    return {
        "tool": "rag_tool",
        "rag_output": rag_res,
        "citations": rag_res["citations"],
    }

