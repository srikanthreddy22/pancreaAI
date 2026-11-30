"""Public RAG service used by clinical enrichment and the evidence panel."""

from __future__ import annotations

from typing import Any

from .retriever import retrieve, retrieve_with_sources


def retrieve_evidence(case: dict, top_k: int = 4) -> list[dict[str, Any]]:
    """Structured evidence records with source titles and excerpts."""
    return retrieve_with_sources(case, top_k=top_k)


def context_passages(case: dict, top_k: int = 4) -> list[str]:
    """Plain passages for the language-model prompt."""
    return retrieve(case, top_k=top_k)
