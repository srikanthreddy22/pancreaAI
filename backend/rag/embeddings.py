"""Cached Sentence Transformer helper for the medical RAG pipeline."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedder(model_name: str | None = None):
    """Load and cache the embedding model. Returns None if the package is missing."""
    name = model_name or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.info("sentence-transformers not installed; RAG will use keyword retrieval.")
        return None
    try:
        model = SentenceTransformer(name)
        logger.info("Loaded embedding model %s", name)
        return model
    except Exception as exc:
        logger.warning("Could not load embedding model %s: %s", name, exc)
        return None


def embed_texts(texts: list[str], model_name: str | None = None) -> Any:
    """Encode texts with L2-normalised vectors, or return None."""
    model = get_embedder(model_name)
    if model is None or not texts:
        return None
    return model.encode(texts, normalize_embeddings=True)
