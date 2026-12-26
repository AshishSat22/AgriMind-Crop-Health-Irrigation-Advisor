"""FAISS Retrieval-Augmented Generation (RAG) over agronomy markdown notes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config import GROQ_MODEL, KB_DIR, NLP_CFG, ensure_directories, get_groq_api_key
from src.utils import get_logger, load_json, save_json

logger = get_logger(__name__)

# Ground-truth evaluation queries for measuring retrieval Recall@3 & MRR@3
_RAG_EVAL_QUERIES: list[tuple[str, str]] = [
    ("How do I treat concentric brown rings on tomato leaves?", "tomato_early_blight.md"),
    ("White fuzzy sporulation under tomato leaves in cool wet weather", "tomato_late_blight.md"),
    ("Copper bactericide spray for small black specks on tomato", "tomato_bacterial_spot.md"),
    ("Cinnamon brown orange rust pustules on maize corn leaves", "corn_common_rust.md"),
    ("Hilling soil over potato tubers and managing early blight", "potato_blight_care.md"),
    ("Alternate wetting and drying irrigation for paddy rice", "rice_cultivation.md"),
    ("Moisture threshold and skipping irrigation before rain", "precision_irrigation_guide.md"),
    ("How to raise acidic soil pH with agricultural lime", "soil_npk_ph_guide.md"),
    ("Rhizobium nitrogen fixation in chickpea and lentil", "legume_pulse_care.md"),
    ("High potassium requirement for grapes and apples", "orchard_apple_grape_care.md"),
]


def _chunk_markdown(
    text: str,
    source_name: str,
    chunk_size: int = NLP_CFG.chunk_size,
    overlap: int = NLP_CFG.chunk_overlap,
) -> list[dict[str, str]]:
    """Split a markdown note into overlapping semantic chunks preserving source filename."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0].lstrip("# ").strip() if lines else source_name
    clean_text = "\n".join(lines)

    if len(clean_text) <= chunk_size:
        return [{"source": source_name, "title": title, "text": clean_text}]

    chunks: list[dict[str, str]] = []
    start = 0
    step = max(100, chunk_size - overlap)
    while start < len(clean_text):
        end = min(len(clean_text), start + chunk_size)
        snippet = clean_text[start:end].strip()
        if snippet:
            chunks.append({"source": source_name, "title": title, "text": snippet})
        if end >= len(clean_text):
            break
        start += step
    return chunks


_CACHED_EMBEDDER: Any = None


def _get_embedder() -> Any:
    """Lazy-load sentence-transformers/all-MiniLM-L6-v2 embedder."""
    global _CACHED_EMBEDDER
    if _CACHED_EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _CACHED_EMBEDDER = SentenceTransformer(NLP_CFG.embedding_model)
    return _CACHED_EMBEDDER


def build_kb_index(kb_dir: Path = KB_DIR) -> dict[str, Any]:
    """Load data/kb/*.md, embed with all-MiniLM-L6-v2, and build a FAISS IndexFlatIP."""
    ensure_directories()
    md_files = sorted(kb_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown knowledge base files found in {kb_dir}")

    chunks: list[dict[str, str]] = []
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        chunks.extend(_chunk_markdown(content, source_name=md_path.name))

    embedder = _get_embedder()
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(
        "float32"
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(NLP_CFG.rag_index_path))
    save_json({"chunks": chunks, "num_notes": len(md_files)}, NLP_CFG.rag_metadata_path)
    logger.info(
        "Built FAISS KB index: %d notes -> %d chunks (dim=%d)",
        len(md_files),
        len(chunks),
        dim,
    )
    return {"num_notes": len(md_files), "num_chunks": len(chunks), "embedding_dim": dim}


_CACHED_FAISS_INDEX: faiss.Index | None = None
_CACHED_KB_CHUNKS: list[dict[str, str]] | None = None


def _load_kb_index() -> tuple[faiss.Index, list[dict[str, str]]]:
    global _CACHED_FAISS_INDEX, _CACHED_KB_CHUNKS
    if _CACHED_FAISS_INDEX is None or _CACHED_KB_CHUNKS is None:
        if not NLP_CFG.rag_index_path.exists() or not NLP_CFG.rag_metadata_path.exists():
            build_kb_index()
        _CACHED_FAISS_INDEX = faiss.read_index(str(NLP_CFG.rag_index_path))
        meta = load_json(NLP_CFG.rag_metadata_path)
        _CACHED_KB_CHUNKS = meta["chunks"]
    return _CACHED_FAISS_INDEX, _CACHED_KB_CHUNKS


def retrieve_kb(query: str, top_k: int = NLP_CFG.top_k) -> list[dict[str, Any]]:
    """Retrieve top-k most relevant knowledge base chunks with cosine similarity scores."""
    index, chunks = _load_kb_index()
    embedder = _get_embedder()
    q_emb = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(
        "float32"
    )
    scores, indices = index.search(q_emb, min(top_k, len(chunks)))
    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[int(idx)]
        results.append(
            {
                "source": chunk["source"],
                "title": chunk["title"],
                "text": chunk["text"],
                "score": round(float(score), 4),
            }
        )
    return results


def _offline_grounded_answer(query: str, retrieved: list[dict[str, Any]]) -> str:
    """Build a deterministic, strictly cited answer when GROQ_API_KEY is absent."""
    if not retrieved or retrieved[0]["score"] < 0.15:
        return (
            "I could not find relevant guidance in the AgriMind knowledge base for that query. "
            "Please ask about crop diseases, soil nutrients, or irrigation management."
        )

    lines = [
        f"**Grounded Advisory (Offline Mode — retrieved from {len(retrieved)} KB notes):**",
        "",
    ]
    seen_sources: list[str] = []
    for item in retrieved:
        src = item["source"]
        if src not in seen_sources:
            seen_sources.append(src)
        snippet_lines = [
            ln.strip()
            for ln in item["text"].splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        summary = " ".join(snippet_lines[:4])
        lines.append(f"- **From [{src}]**: {summary}")

    lines.append("")
    lines.append("Sources cited: " + ", ".join(f"[{s}]" for s in seen_sources))
    return "\n".join(lines)


def answer_with_rag(query: str, top_k: int = NLP_CFG.top_k) -> dict[str, Any]:
    """Retrieve KB notes and generate an answer strictly grounded in retrieved context."""
    retrieved = retrieve_kb(query, top_k=top_k)
    citations = list(dict.fromkeys(item["source"] for item in retrieved))
    context_block = "\n\n".join(
        f"[Note: {item['source']} | Relevance: {item['score']:.3f}]\n{item['text']}"
        for item in retrieved
    )

    api_key = get_groq_api_key()
    if api_key is None:
        answer = _offline_grounded_answer(query, retrieved)
        mode = "offline_grounded"
    else:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langchain_groq import ChatGroq

            llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0.0)
            sys_prompt = (
                "You are AgriMind's agronomy assistant. Answer the farmer's question using ONLY "
                "the provided Knowledge Base context. Cite the exact note filename in square "
                "brackets (e.g., [tomato_early_blight.md]) for every recommendation. If the "
                "context does not cover the question, state clearly that the knowledge base does "
                "not contain that information."
            )
            user_prompt = f"Context:\n{context_block}\n\nFarmer Question: {query}"
            response = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
            answer = str(response.content)
            # Ensure at least the primary citation is surfaced if LLM omitted brackets
            if citations and not any(f"[{c}]" in answer for c in citations):
                answer += f"\n\nSources: {', '.join(f'[{c}]' for c in citations)}"
            mode = "groq_rag"
        except Exception as exc:
            logger.warning("Groq RAG call failed (%s); falling back to offline grounded mode.", exc)
            answer = _offline_grounded_answer(query, retrieved)
            mode = "offline_fallback"

    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "retrieved": retrieved,
        "mode": mode,
    }


def evaluate_rag_retrieval(top_k: int = NLP_CFG.top_k) -> dict[str, Any]:
    """Evaluate FAISS retrieval quality (Recall@K and MRR@K) on curated queries."""
    build_info = build_kb_index()
    hits = 0
    reciprocal_ranks: list[float] = []
    details: list[dict[str, Any]] = []

    for query, expected_file in _RAG_EVAL_QUERIES:
        res = retrieve_kb(query, top_k=top_k)
        sources = [r["source"] for r in res]
        rr = 0.0
        if expected_file in sources:
            hits += 1
            rank = sources.index(expected_file) + 1
            rr = 1.0 / rank
        reciprocal_ranks.append(rr)
        details.append(
            {
                "query": query,
                "expected": expected_file,
                "retrieved": sources,
                "top_score": res[0]["score"] if res else 0.0,
                "hit": expected_file in sources,
            }
        )

    metrics = {
        **build_info,
        "embedding_model": NLP_CFG.embedding_model,
        "top_k": top_k,
        "num_eval_queries": len(_RAG_EVAL_QUERIES),
        f"recall_at_{top_k}": round(hits / len(_RAG_EVAL_QUERIES), 4),
        f"mrr_at_{top_k}": round(float(np.mean(reciprocal_ranks)), 4),
        "details": details,
    }
    save_json(metrics, NLP_CFG.rag_metrics_path)
    logger.info(
        "RAG Eval -> Recall@%d=%.4f, MRR@%d=%.4f",
        top_k,
        metrics[f"recall_at_{top_k}"],
        top_k,
        metrics[f"mrr_at_{top_k}"],
    )
    return metrics


if __name__ == "__main__":
    evaluate_rag_retrieval()

