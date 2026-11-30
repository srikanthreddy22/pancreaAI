"""Retrieve educational passages relevant to a model result."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from .embeddings import embed_texts
from .vector_store import INDEX_DIR, load_document_records, load_documents

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_faiss_index():
    index_path = INDEX_DIR / "medical.faiss"
    if not index_path.exists():
        return None
    try:
        import faiss
        return faiss.read_index(str(index_path))
    except Exception as exc:
        logger.info("FAISS index unavailable (%s); using keyword ranking.", exc)
        return None


def initialize_retrieval() -> dict:
    """Warm static RAG records and any prebuilt vector index at application startup."""
    records = load_document_records()
    index = _load_faiss_index()
    if index is not None:
        from .embeddings import get_embedder
        get_embedder()
    return {"documents": len(records), "faiss": index is not None}


def _query_text(case: dict) -> str:
    return " ".join([
        str(case.get("diagnosis", "")),
        str(case.get("risk_level", "")),
        str(case.get("suspicion_status", "")),
        "pancreatic tumour cancer screening follow-up symptoms risk factors lifestyle diet WHO NIH",
    ]).lower()


def retrieve(case: dict, top_k: int = 3) -> list[str]:
    """Use FAISS if an index exists, otherwise rank local documents by terms."""
    return [item["excerpt"] for item in retrieve_with_sources(case, top_k=top_k)]


def retrieve_with_sources(case: dict, top_k: int = 4) -> list[dict]:
    """Return ranked evidence chunks with source names for the evidence panel."""
    return [dict(item) for item in _retrieve_cached(_query_text(case), top_k)]


@lru_cache(maxsize=128)
def _retrieve_cached(query_text: str, top_k: int) -> tuple[dict, ...]:
    records = load_document_records()
    if not records:
        return ()
    index = _load_faiss_index()
    if index is not None:
        try:
            query = embed_texts([query_text])
            if query is not None:
                _, indices = index.search(query, min(top_k, len(records)))
                hits = []
                for rank, idx in enumerate(indices[0].tolist()):
                    if 0 <= idx < len(records):
                        rec = records[idx]
                        hits.append({
                            "source": rec["source"],
                            "path": rec["path"],
                            "score": round(1.0 - rank * 0.08, 3),
                            "excerpt": rec["text"][:900],
                        })
                if hits:
                    return tuple(hits)
        except Exception as exc:
            logger.info("FAISS retrieval unavailable (%s); using keyword ranking.", exc)

    terms = set(re.findall(r"[a-z]{4,}", query_text))
    ranked = sorted(
        records,
        key=lambda rec: sum(rec["text"].lower().count(term) for term in terms),
        reverse=True,
    )
    results = []
    for rec in ranked[:top_k]:
        results.append({
            "source": rec["source"],
            "path": rec["path"],
            "score": None,
            "excerpt": rec["text"][:900],
        })
    return tuple(results)
