"""Optional FAISS/Sentence Transformer store with a dependency-free fallback."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from .embeddings import embed_texts

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
DOCS_DIR = Path(os.getenv("RAG_DOCS_DIR", str(ROOT / "medical_docs")))
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", str(ROOT / "index")))

SOURCE_TITLES = {
    "pancreatic_guidance": "Clinical Guidance Documents",
    "who_cancer": "WHO Cancer Information",
    "nih_pancreatic": "NIH Pancreatic Resources",
    "acs_guidance": "American Cancer Society",
    "lifestyle_guidance": "Lifestyle Guidance",
    "screening_guidance": "Screening Guidance",
    "followup_guidance": "Follow-up Guidance",
}


def _title_for(path: Path) -> str:
    return SOURCE_TITLES.get(path.stem, path.stem.replace("_", " ").title())


@lru_cache(maxsize=1)
def load_document_records() -> list[dict]:
    """Load markdown files as structured records with source titles."""
    records: list[dict] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        records.append({
            "id": path.stem,
            "source": _title_for(path),
            "path": str(path.name),
            "text": text,
        })
    return records


def load_documents() -> list[str]:
    """Backward-compatible plain-text loader used by keyword retrieval."""
    return [record["text"] for record in load_document_records()]


def build_index(documents: Iterable[str] | None = None) -> dict:
    """Build a FAISS index when optional packages are installed."""
    records = load_document_records()
    docs = list(documents) if documents is not None else [r["text"] for r in records]
    vectors = embed_texts(docs)
    if vectors is None:
        return {"backend": "keyword", "documents": docs, "count": len(docs)}
    try:
        import faiss
        import json
    except ImportError:
        return {"backend": "keyword", "documents": docs, "count": len(docs)}
    index = faiss.IndexFlatIP(int(vectors.shape[1]))
    index.add(vectors)
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "medical.faiss"))
    (INDEX_DIR / "documents.txt").write_text("\n\n---DOCUMENT---\n\n".join(docs), encoding="utf-8")
    meta = records if documents is None else [
        {"id": f"doc-{i}", "source": "Clinical Guidance Documents", "path": "", "text": text}
        for i, text in enumerate(docs)
    ]
    (INDEX_DIR / "metadata.json").write_text(
        json.dumps([{k: v for k, v in item.items() if k != "text"} | {"excerpt": item["text"][:400]} for item in meta], indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote FAISS index with %s documents", len(docs))
    return {"backend": "faiss", "count": len(docs)}
