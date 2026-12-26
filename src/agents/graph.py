"""LangGraph Multi-Agent Orchestrator for AgriMind.

Flow:
    router_node (Intent Classifier + optional Groq LLM fallback)
        -> tool_node (disease_tool | crop_tool | irrigation_tool | rag_tool)
        -> synthesizer_node (Groq LLM or deterministic offline formatter)
        -> critic_node (verifies grounding in tool outputs; at most 1 revision loop)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.tools import (
    run_crop_tool,
    run_disease_tool,
    run_irrigation_tool,
    run_rag_tool,
)
from src.config import GROQ_MODEL, get_groq_api_key
from src.nlp.intent_classifier import INTENTS, classify_intent
from src.utils import get_logger

logger = get_logger(__name__)

_CONFIDENCE_THRESHOLD = 0.55


class AgentState(TypedDict, total=False):
    """Shared state passed through the AgriMind LangGraph workflow."""

    query: str
    image_path: str | None
    soil_params: dict[str, float] | None
    irrigation_params: dict[str, Any] | None
    intent: str
    intent_confidence: float
    router_method: str
    tool_outputs: dict[str, Any]
    gradcam_image: Any
    draft_answer: str
    critic_feedback: str
    is_grounded: bool
    revision_count: int
    final_answer: str
    mode: str


def _llm_route_fallback(query: str) -> str | None:
    api_key = get_groq_api_key()
    if api_key is None:
        return None
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_groq import ChatGroq

        llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0.0)
        resp = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Classify the farmer's query into exactly one word from: "
                        "disease, crop, irrigation, general. Reply with ONLY that word."
                    )
                ),
                HumanMessage(content=query),
            ]
        )
        cand = str(resp.content).strip().lower()
        for intent in INTENTS:
            if intent in cand:
                return intent
    except Exception as exc:
        logger.warning("LLM router fallback failed (%s); keeping classifier intent.", exc)
    return None


def router_node(state: AgentState) -> dict[str, Any]:
    """Route query using TF-IDF+LR intent classifier, image presence, and LLM fallback."""
    query = (state.get("query") or "").strip()
    image_path = state.get("image_path")

    if image_path and Path(image_path).exists():
        return {
            "intent": "disease",
            "intent_confidence": 1.0,
            "router_method": "image_input",
            "revision_count": 0,
            "mode": "online_groq" if get_groq_api_key() else "offline",
        }

    clf_res = classify_intent(query or "general crop advice")
    intent = clf_res["intent"]
    conf = float(clf_res["confidence"])
    method = "intent_classifier"

    if conf < _CONFIDENCE_THRESHOLD:
        llm_intent = _llm_route_fallback(query)
        if llm_intent is not None:
            intent = llm_intent
            method = "llm_fallback"
        else:
            intent = "general"
            method = "low_conf_general_fallback"

    return {
        "intent": intent,
        "intent_confidence": conf,
        "router_method": method,
        "revision_count": 0,
        "mode": "online_groq" if get_groq_api_key() else "offline",
    }


def route_to_tool(state: AgentState) -> Literal["disease", "crop", "irrigation", "general"]:
    """Conditional edge selecting the appropriate specialized tool node."""
    intent = state.get("intent", "general")
    if intent in ("disease", "crop", "irrigation", "general"):
        return intent  # type: ignore[return-value]
    return "general"


def disease_tool_node(state: AgentState) -> dict[str, Any]:
    output, gradcam_img = run_disease_tool(
        query=state.get("query", ""),
        image_path=state.get("image_path"),
    )
    return {"tool_outputs": output, "gradcam_image": gradcam_img}


def crop_tool_node(state: AgentState) -> dict[str, Any]:
    output = run_crop_tool(
        query=state.get("query", ""),
        soil_params=state.get("soil_params"),
    )
    return {"tool_outputs": output}


def irrigation_tool_node(state: AgentState) -> dict[str, Any]:
    output = run_irrigation_tool(
        query=state.get("query", ""),
        irrigation_params=state.get("irrigation_params"),
    )
    return {"tool_outputs": output}


def rag_tool_node(state: AgentState) -> dict[str, Any]:
    output = run_rag_tool(query=state.get("query", ""))
    return {"tool_outputs": output}


def _offline_synthesize(state: AgentState) -> str:
    """Create a deterministic, farmer-friendly, strictly grounded answer without an LLM."""
    tool_out = state.get("tool_outputs", {})
    tool_name = tool_out.get("tool", "rag_tool")
    citations = tool_out.get("citations", [])
    cite_str = ", ".join(f"[{c}]" for c in citations) if citations else "N/A"

    if tool_name == "disease_tool":
        diag = tool_out.get("diagnosis")
        if diag:
            lines = [
                f"**Leaf Diagnosis:** {diag['display_name']} (confidence: {diag['confidence']*100:.1f}%).",
                f"Top candidates: "
                + ", ".join(f"{t['display_name']} ({t['probability']*100:.1f}%)" for t in diag["top_k"]),
            ]
            notes = tool_out.get("kb_notes", [])
            if notes:
                lines.append("\n**Recommended Treatment Steps (from KB):**")
                for note in notes:
                    snippet = " ".join(
                        ln.strip()
                        for ln in note["text"].splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    )[:380]
                    lines.append(f"- [{note['source']}] {snippet}")
            lines.append(f"\nSources cited: {cite_str}")
            return "\n".join(lines)
        return str(tool_out.get("kb_answer", "No disease guidance found."))

    if tool_name == "crop_tool":
        pred = tool_out["prediction"]
        alts = ", ".join(f"{t['crop']} ({t['probability']*100:.1f}%)" for t in pred["top_k"])
        defaults = tool_out.get("defaults_used", [])
        note_line = (
            f"\n*(Note: default assumptions used for {', '.join(defaults)})*" if defaults else ""
        )
        return (
            f"**Recommended Crop:** {pred['recommended_crop']} "
            f"(confidence: {pred['confidence']*100:.1f}%, model: {pred['model_used']}).\n"
            f"Top 3 suitable crops: {alts}.{note_line}\n"
            f"Sources cited: {cite_str}"
        )

    if tool_name == "irrigation_tool":
        pol = tool_out["policy_output"]
        inp = pol["inputs"]
        defaults = tool_out.get("defaults_used", [])
        note_line = (
            f"\n*(Note: default assumptions used for {', '.join(defaults)})*" if defaults else ""
        )
        return (
            f"**Irrigation Recommendation (PPO Policy):** {pol['recommendation']}.\n"
            f"Evaluated state — Soil moisture: {inp['soil_moisture']*100:.0f}%, "
            f"Forecast rain: {inp['forecast_rainfall_mm']} mm, "
            f"Temperature: {inp['temperature_c']} °C, Day: {inp['day']}.{note_line}\n"
            f"Sources cited: {cite_str}"
        )

    rag_out = tool_out.get("rag_output", {})
    return str(rag_out.get("answer", "No information available."))


def synthesizer_node(state: AgentState) -> dict[str, Any]:
    """Synthesize a clear, farmer-friendly response grounded in tool outputs."""
    api_key = get_groq_api_key()
    tool_outputs = state.get("tool_outputs", {})
    feedback = state.get("critic_feedback", "")
    revision_count = int(state.get("revision_count", 0))

    if api_key is None:
        return {"draft_answer": _offline_synthesize(state)}

    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_groq import ChatGroq

        llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0.1)
        sys_msg = (
            "You are AgriMind, a helpful agricultural advisor. Write a clear, practical, "
            "farmer-friendly answer using ONLY the facts in the Tool Output JSON below. "
            "Do NOT invent numbers, chemicals, or citations not present in the tool output. "
            "When referencing knowledge base notes, cite them as [filename.md]."
        )
        revision_note = (
            f"\n\nPrevious draft failed grounding check with feedback: {feedback}\n"
            "Fix every issue strictly using the tool output."
            if revision_count > 0 and feedback
            else ""
        )
        user_msg = (
            f"Farmer Question: {state.get('query', '')}\n"
            f"Detected Intent: {state.get('intent', '')}\n"
            f"Tool Output JSON:\n{json.dumps(tool_outputs, indent=2, default=str)}"
            f"{revision_note}"
        )
        resp = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
        return {"draft_answer": str(resp.content)}
    except Exception as exc:
        logger.warning("Groq synthesizer failed (%s); using offline synthesis.", exc)
        return {"draft_answer": _offline_synthesize(state)}


def _deterministic_grounding_check(draft: str, tool_outputs: dict[str, Any]) -> tuple[bool, str]:
    """Check that draft contains key predicted entities and no fabricated KB citations."""
    allowed_cites = set(tool_outputs.get("citations", []))
    found_cites = set(re.findall(r"\[([a-zA-Z0-9_]+\.md)\]", draft))
    invented = found_cites - allowed_cites
    if invented:
        return False, f"Remove unretrieved citations: {sorted(invented)}"

    if allowed_cites and not found_cites:
        return False, f"Cite at least one retrieved source from {sorted(allowed_cites)}"

    tool_name = tool_outputs.get("tool")
    if tool_name == "crop_tool":
        crop = tool_outputs["prediction"]["recommended_crop"].lower()
        if crop not in draft.lower():
            return False, f"Include the predicted crop '{crop}' in the answer."
    elif tool_name == "disease_tool" and tool_outputs.get("diagnosis"):
        disp = tool_outputs["diagnosis"]["display_name"].lower()
        cls_raw = tool_outputs["diagnosis"]["predicted_class"].lower()
        if disp not in draft.lower() and cls_raw not in draft.lower():
            return False, f"Include the diagnosed class '{disp}' in the answer."
    elif tool_name == "irrigation_tool":
        rec = tool_outputs["policy_output"]["recommendation"].lower()
        keyword = rec.split()[0]
        if keyword not in draft.lower():
            return False, f"Include the irrigation action '{rec}' in the answer."

    return True, "Grounded"


def critic_node(state: AgentState) -> dict[str, Any]:
    """Verify the draft answer is grounded in tool outputs (at most 1 revision loop)."""
    draft = state.get("draft_answer", "")
    tool_outputs = state.get("tool_outputs", {})
    revision_count = int(state.get("revision_count", 0))

    ok, reason = _deterministic_grounding_check(draft, tool_outputs)

    # Optional LLM grounding verification when online & deterministic check passed
    api_key = get_groq_api_key()
    if ok and api_key is not None and revision_count == 0:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langchain_groq import ChatGroq

            llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0.0)
            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a strict fact-checking critic. Verify whether the Draft Answer "
                            "is fully supported by the Tool Output JSON without hallucinated facts. "
                            "Reply with 'GROUNDED' if valid, or 'REVISE: <short reason>' otherwise."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Tool Output JSON:\n{json.dumps(tool_outputs, default=str)}\n\n"
                            f"Draft Answer:\n{draft}"
                        )
                    ),
                ]
            )
            verdict = str(resp.content).strip()
            if verdict.upper().startswith("REVISE"):
                ok = False
                reason = verdict
        except Exception as exc:
            logger.warning("Groq critic check failed (%s); relying on deterministic check.", exc)

    if ok or revision_count >= 1:
        return {
            "is_grounded": ok,
            "critic_feedback": reason,
            "final_answer": draft,
        }

    return {
        "is_grounded": False,
        "critic_feedback": reason,
        "revision_count": revision_count + 1,
    }


def critic_decision(state: AgentState) -> Literal["revise", "finish"]:
    """Allow at most one writer/critic revision."""
    if not state.get("is_grounded", True) and int(state.get("revision_count", 0)) <= 1:
        if state.get("final_answer"):
            return "finish"
        return "revise"
    return "finish"


def build_agrimind_graph() -> Any:
    """Compile and return the AgriMind LangGraph StateGraph."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("disease_tool", disease_tool_node)
    graph.add_node("crop_tool", crop_tool_node)
    graph.add_node("irrigation_tool", irrigation_tool_node)
    graph.add_node("rag_tool", rag_tool_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_to_tool,
        {
            "disease": "disease_tool",
            "crop": "crop_tool",
            "irrigation": "irrigation_tool",
            "general": "rag_tool",
        },
    )
    graph.add_edge("disease_tool", "synthesizer")
    graph.add_edge("crop_tool", "synthesizer")
    graph.add_edge("irrigation_tool", "synthesizer")
    graph.add_edge("rag_tool", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges(
        "critic",
        critic_decision,
        {
            "revise": "synthesizer",
            "finish": END,
        },
    )
    return graph.compile()


_COMPILED_GRAPH: Any = None


def run_agrimind_agent(
    query: str,
    image_path: str | Path | None = None,
    soil_params: dict[str, float] | None = None,
    irrigation_params: dict[str, Any] | None = None,
) -> AgentState:
    """Execute the full AgriMind multi-agent workflow and return final state."""
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_agrimind_graph()

    initial_state: AgentState = {
        "query": query,
        "image_path": str(image_path) if image_path is not None else None,
        "soil_params": soil_params,
        "irrigation_params": irrigation_params,
    }
    return _COMPILED_GRAPH.invoke(initial_state)

