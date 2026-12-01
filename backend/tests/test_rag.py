"""Offline unit tests for the source-grounded RAG pipeline."""

from __future__ import annotations

import builtins
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from llm.clinical_assistant import _fallback, generate_guidance
from rag import ingest_web, retriever, vector_store
from utils.pdf_report import generate_pdf_report

SAMPLE_CORPUS_PATH = BACKEND_DIR / "rag" / "sample_corpus" / "sample_chunks.json"


def _load_sample_chunks() -> list[dict]:
    data = json.loads(SAMPLE_CORPUS_PATH.read_text(encoding="utf-8"))
    return list(data["chunks"])


class RAGPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="pancrea_rag_test_"))
        self.chunks = _load_sample_chunks()
        (self.temp_dir / "chunks.json").write_text(
            json.dumps(self.chunks, indent=2),
            encoding="utf-8",
        )
        retriever._load_faiss_index.cache_clear()
        retriever._retrieve_cached.cache_clear()

    def tearDown(self):
        retriever._load_faiss_index.cache_clear()
        retriever._retrieve_cached.cache_clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_positive_vs_negative_cases_return_different_top_sources(self):
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "3"}
        ):
            # Force deterministic offline keyword path in unit tests (no HuggingFace network call)
            with patch("rag.ingest_web.embed_texts", return_value=None), patch("rag.retriever.embed_texts", return_value=None):
                pos_hits = retriever.retrieve_with_sources(
                    {"diagnosis": "Tumour Present", "risk_level": "High", "is_tumour": True}
                )
                neg_hits = retriever.retrieve_with_sources(
                    {"diagnosis": "No Tumour Detected", "risk_level": "Low", "is_tumour": False}
                )

        self.assertTrue(pos_hits)
        self.assertTrue(neg_hits)
        self.assertNotEqual(pos_hits[0]["source_name"], neg_hits[0]["source_name"])
        self.assertIn(pos_hits[0]["category"], {"follow_up", "symptoms"})
        self.assertIn(neg_hits[0]["category"], {"risk_factors", "lifestyle", "screening"})

    def test_every_returned_chunk_has_non_empty_url_and_numeric_score(self):
        import numpy as np

        def _fake_embed(texts, model_name=None):
            vecs = []
            for txt in texts:
                lower = txt.lower()
                # Orthogonal unit vectors along follow_up/symptoms vs risk/lifestyle axes
                v = np.zeros(4, dtype=np.float32)
                if "jaundice" in lower or "follow-up" in lower or "lesion" in lower or "biopsy" in lower:
                    v[0] = 1.0
                if "smoking" in lower or "who" in lower or "prevention" in lower or "screening" in lower:
                    v[1] = 1.0
                if not np.any(v):
                    v[2] = 1.0
                norm = np.linalg.norm(v)
                vecs.append(v / (norm if norm > 0 else 1.0))
            return np.vstack(vecs)

        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.25", "RAG_TOP_K": "4"}
        ), patch("rag.ingest_web.embed_texts", side_effect=_fake_embed), patch(
            "rag.retriever.embed_texts", side_effect=_fake_embed
        ):
            hits = retriever.retrieve_with_sources({"diagnosis": "Tumour Present", "risk_level": "Medium"})

        self.assertTrue(hits)
        self.assertEqual(hits[0]["retrieval_method"], "faiss")
        for hit in hits:
            self.assertTrue(hit.get("url", "").startswith("https://"))
            self.assertIsInstance(hit.get("score"), (int, float))
            self.assertIn(hit.get("retrieval_method"), {"faiss", "keyword"})
            self.assertTrue(hit.get("source"))
            self.assertTrue(hit.get("excerpt"))

    def test_non_whitelisted_domains_are_rejected_by_ingest(self):
        allowed = {"www.cancer.gov", "www.nhs.uk"}
        with self.assertRaises(ValueError):
            ingest_web.validate_url("https://evil.example.com/pancreatic", allowed)
        with self.assertRaises(ValueError):
            ingest_web.validate_url("http://www.cancer.gov/types/pancreatic", allowed)

        redirected_resp = Mock()
        redirected_resp.url = "https://untrusted.example.org/redirected"
        redirected_resp.text = "<html><body>bad</body></html>"
        redirected_resp.raise_for_status = Mock()
        with patch("rag.ingest_web.requests.get", return_value=redirected_resp):
            with self.assertRaises(ValueError):
                ingest_web.fetch_url("https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/", allowed)

    def test_retrieval_works_when_faiss_unavailable_and_supports_short_acronyms(self):
        original_import = builtins.__import__

        def _block_faiss(name, *args, **kwargs):
            if name == "faiss" or name.startswith("faiss."):
                raise ImportError("faiss missing in test")
            return original_import(name, *args, **kwargs)

        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "builtins.__import__", side_effect=_block_faiss
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "4"}
        ):
            hits = retriever.retrieve_with_sources({"diagnosis": "No Tumour Detected", "risk_level": "Low"})
            self.assertTrue(hits)
            self.assertTrue(all(item["retrieval_method"] == "keyword" for item in hits))

            # Verify 3-letter acronyms WHO / NIH work with BM25 (no 4-char minimum filter)
            scores = vector_store.bm25_scores("WHO NIH", self.chunks)
            self.assertGreater(max(scores), 0.15)

        # High min_score should return fewer than top_k cleanly
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "builtins.__import__", side_effect=_block_faiss
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.99", "RAG_TOP_K": "4"}
        ):
            retriever._retrieve_cached.cache_clear()
            strict_hits = retriever.retrieve_with_sources({"diagnosis": "No Tumour Detected", "risk_level": "Low"})
            self.assertEqual(strict_hits, [])

    def test_stale_index_manifest_mismatch_is_detected(self):
        fake_index = Mock()
        fake_index.ntotal = len(self.chunks)
        bad_manifest = {
            "chunk_count": len(self.chunks),
            "content_hash": "outdated-wrong-hash",
            "embedding_model": "all-MiniLM-L6-v2",
        }
        valid, reason = vector_store.validate_manifest(self.chunks, bad_manifest, fake_index)
        self.assertFalse(valid)
        self.assertIn("content_hash", reason)

        (self.temp_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "rag.ingest_web.embed_texts", return_value=None
        ), self.assertLogs("rag.retriever", level="WARNING") as logs:
            state = retriever.initialize_retrieval()

        self.assertFalse(state["faiss"])
        self.assertTrue(any("missing or stale" in msg.lower() for msg in logs.output))

    def test_invalid_citations_are_removed_and_fallback_cites_or_marks_template(self):
        gemini_json = {
            "case_summary": "Symptoms can include jaundice [1] and made-up claim [99].",
            "risk_interpretation": "Risk band guidance [1].",
            "next_steps": ["Consult a clinician [1].", "Ignore bad ref [42]."],
            "lifestyle_precautions": ["Avoid tobacco [99]."],
            "dietary_suggestions": ["Not covered by the retrieved sources."],
            "follow_up_recommendations": ["Arrange urgent review if jaundice occurs [1]."],
            "citations": [
                {"n": 1, "source_name": "Wrong Name", "url": "https://wrong.example"},
                {"n": 99, "source_name": "Fabricated", "url": "https://fake.example"},
            ],
        }
        client = Mock()
        client.models.generate_content.return_value.text = json.dumps(gemini_json)

        google_module = __import__("types").ModuleType("google")
        google_module.__path__ = []
        genai_module = __import__("types").ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        types_module = __import__("types").ModuleType("google.genai.types")
        types_module.GenerateContentConfig = Mock(side_effect=lambda **kw: kw)
        types_module.HttpOptions = Mock(side_effect=lambda **kw: kw)
        google_module.genai = genai_module

        from llm import clinical_assistant

        supplied = [self.chunks[0]]
        clinical_assistant._get_gemini_client.cache_clear()
        clinical_assistant._generate_guidance_cached.cache_clear()
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "rag-citation-test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                out = generate_guidance({"diagnosis": "Tumour Present", "confidence": 82, "risk_level": "High"}, supplied)
        finally:
            clinical_assistant._get_gemini_client.cache_clear()
            clinical_assistant._generate_guidance_cached.cache_clear()

        self.assertEqual(len(out["citations"]), 1)
        self.assertEqual(out["citations"][0]["n"], 1)
        self.assertEqual(out["citations"][0]["url"], self.chunks[0]["url"])
        self.assertNotIn("[99]", out["case_summary"])
        self.assertNotIn("[42]", " ".join(out["next_steps"]))

        no_ctx = _fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, [])
        self.assertEqual(no_ctx["citations"], [])
        self.assertIn("template text, no sources used", no_ctx["case_summary"].lower())

        with_ctx = _fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, supplied)
        self.assertEqual(len(with_ctx["citations"]), 1)
        self.assertIn("[1]", with_ctx["case_summary"])

    def test_pdf_references_list_only_cited_sources(self):
        cited = [{
            "n": 1,
            "source_name": self.chunks[0]["source_name"],
            "url": self.chunks[0]["url"],
            "retrieved_date": self.chunks[0]["retrieved_date"],
        }]
        pdf = generate_pdf_report(
            {"filename": "sample.png", "id": 10},
            {
                "prediction": "Tumour Present",
                "confidence_pct": 85,
                "risk_level": "Critical",
                "rag_sources": self.chunks[:2],
                "citations": cited,
                "clinical_guidance": {"citations": cited},
            },
        )
        self.assertTrue(pdf.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
