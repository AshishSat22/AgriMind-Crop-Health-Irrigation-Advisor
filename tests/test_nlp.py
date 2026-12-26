"""Phase 4 tests: Intent classification and FAISS RAG retrieval with citations."""

from __future__ import annotations

from src.config import FIGURES_DIR, NLP_CFG
from src.nlp.intent_classifier import classify_intent, train_and_evaluate_intent_classifier
from src.nlp.rag import answer_with_rag, evaluate_rag_retrieval


def test_intent_classifier_pipeline() -> None:
    """Verify ~200 synthetic queries, TF-IDF+LR training, accuracy, and inference."""
    metrics = train_and_evaluate_intent_classifier()
    assert metrics["num_queries"] == 200
    assert metrics["test_accuracy"] >= 0.90
    assert NLP_CFG.intent_model_path.exists()
    assert (FIGURES_DIR / "nlp_intent_confusion_matrix.png").exists()

    assert classify_intent("My tomato leaves have dark concentric spots")["intent"] == "disease"
    assert classify_intent("Which crop fits N=80 P=45 K=40 pH=6.5?")["intent"] == "crop"
    assert classify_intent("Should I irrigate if soil moisture is 30%?")["intent"] == "irrigation"


def test_faiss_rag_and_citations(monkeypatch) -> None:
    """Verify FAISS retrieval metrics and offline grounded citation behavior."""
    metrics = evaluate_rag_retrieval(top_k=3)
    assert metrics["num_notes"] >= 15
    assert metrics["recall_at_3"] >= 0.80
    assert NLP_CFG.rag_index_path.exists()

    # Force offline mode to verify deterministic grounded citations without API key
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    rag_res = answer_with_rag("How do I treat tomato early blight?", top_k=3)
    assert "tomato_early_blight.md" in rag_res["citations"]
    assert "[tomato_early_blight.md]" in rag_res["answer"]

