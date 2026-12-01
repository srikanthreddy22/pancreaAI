"""LLM adapter with source-grounded prompting, citation validation, and safe fallback."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any

from .prompts import SYSTEM_PROMPT, case_prompt, format_numbered_context

DISCLAIMER = (
    "This is informational only and is not a medical diagnosis or treatment recommendation. "
    "Consult a qualified healthcare professional."
)


def _snippet(text: str, max_len: int = 180) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_len:
        return clean
    clipped = clean[:max_len].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{clipped}..."


def validate_citations(raw_citations: Any, supplied_chunks: list[dict]) -> list[dict]:
    """Keep only citations whose [n] exists in the supplied context chunks."""
    by_num = {chunk["n"]: chunk for chunk in supplied_chunks}
    seen: set[int] = set()
    valid: list[dict] = []
    if not isinstance(raw_citations, list):
        return valid

    for entry in raw_citations:
        if not isinstance(entry, dict):
            continue
        try:
            num = int(entry.get("n"))
        except (TypeError, ValueError):
            continue
        if num not in by_num or num in seen:
            continue
        seen.add(num)
        authoritative = by_num[num]
        valid.append({
            "n": num,
            "source_name": authoritative["source_name"],
            "url": authoritative["url"],
            "retrieved_date": authoritative.get("retrieved_date", ""),
        })
    return valid


def _strip_invalid_inline_citations(value: Any, valid_nums: set[int]) -> Any:
    pattern = re.compile(r"\[(\d+)\]")

    def clean_str(text: str) -> str:
        return pattern.sub(lambda m: m.group(0) if int(m.group(1)) in valid_nums else "", text).strip()

    if isinstance(value, str):
        return clean_str(value)
    if isinstance(value, list):
        return [clean_str(str(item)) for item in value if clean_str(str(item))]
    return value


def _fallback(case: dict, context: list[dict | str] | None = None) -> dict:
    _, supplied = format_numbered_context(context or [])
    diagnosis = case.get("diagnosis", "an indeterminate finding")
    confidence = float(case.get("confidence", 0) or 0)
    risk = case.get("risk_level", "Low")
    positive = "Present" in str(diagnosis)

    if not supplied:
        return {
            "case_summary": (
                f"[Template text, no sources used] The screening pipeline reported {diagnosis} "
                f"with {confidence:.1f}% model confidence. This summary is template text, no sources used, "
                "and requires review by a qualified healthcare professional."
            ),
            "risk_interpretation": (
                f"The configured confidence band is {risk} (template text, no sources used). "
                "Model confidence is not the same as clinical risk and should not be interpreted as a diagnosis."
            ),
            "next_steps": [
                "Template text, no sources used: discuss the complete scan and report with a qualified radiologist or clinician.",
                "Provide relevant clinical history, symptoms, prior scans, and laboratory results for professional review.",
            ],
            "lifestyle_precautions": [
                "Template text, no sources used: ask a qualified clinician before changing activity, diet, or lifestyle.",
            ],
            "dietary_suggestions": [
                "Template text, no sources used: ask a qualified clinician or dietitian for personalised nutritional advice.",
            ],
            "follow_up_recommendations": [
                "Template text, no sources used: arrange timely professional follow-up to interpret the imaging findings."
                if positive else
                "Template text, no sources used: follow clinician guidance for routine follow-up and seek care if symptoms develop.",
            ],
            "citations": [],
            "grounding_status": "template-text-no-sources",
            "disclaimer": DISCLAIMER,
            "provider": "offline-safe-fallback",
        }

    citations = [
        {
            "n": item["n"],
            "source_name": item["source_name"],
            "url": item["url"],
            "retrieved_date": item.get("retrieved_date", ""),
        }
        for item in supplied[:3]
    ]
    quoted = [f'"{_snippet(item["text"])}" [{item["n"]}]' for item in supplied[:3]]

    summary_quotes = "; ".join(quoted[:2])
    next_step_items = [
        "Discuss the complete scan and report with a qualified radiologist or clinician.",
        *(f"Referenced guidance [{item['n']}] ({item['source_name']}): \"{_snippet(item['text'], 160)}\"" for item in supplied[:2]),
    ]
    lifestyle_items = [
        f"Educational lifestyle/risk context [{item['n']}]: \"{_snippet(item['text'], 160)}\""
        for item in supplied[:2]
    ]
    followup_item = (
        f"From retrieved sources [{supplied[0]['n']}]: \"{_snippet(supplied[0]['text'], 160)}\""
    )

    return {
        "case_summary": (
            f"The screening pipeline reported {diagnosis} with {confidence:.1f}% model confidence. "
            f"Relevant educational excerpts from retrieved official sources note: {summary_quotes}"
        ),
        "risk_interpretation": (
            f"The configured confidence band is {risk}. Model confidence reflects imaging score thresholds, "
            "not a clinical diagnosis, and requires qualified medical evaluation."
        ),
        "next_steps": next_step_items,
        "lifestyle_precautions": lifestyle_items,
        "dietary_suggestions": [
            f"Ask a qualified clinician or dietitian about nutrition alongside retrieved guidance [{citations[0]['n']}]."
        ],
        "follow_up_recommendations": [followup_item],
        "citations": citations,
        "grounding_status": "grounded-fallback",
        "disclaimer": DISCLAIMER,
        "provider": "offline-safe-fallback",
    }


@lru_cache(maxsize=1)
def _get_gemini_client(api_key: str):
    from google import genai
    from google.genai import types

    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "15000"))
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


def _sanitize_gemini_output(raw: dict, supplied_chunks: list[dict]) -> dict:
    valid_citations = validate_citations(raw.get("citations"), supplied_chunks)
    valid_nums = {c["n"] for c in valid_citations}
    result = dict(raw)
    for key in (
        "case_summary",
        "risk_interpretation",
        "next_steps",
        "lifestyle_precautions",
        "dietary_suggestions",
        "follow_up_recommendations",
    ):
        if key in result:
            result[key] = _strip_invalid_inline_citations(result[key], valid_nums)
    result["citations"] = valid_citations
    result["disclaimer"] = DISCLAIMER
    result["provider"] = "gemini"
    result["grounding_status"] = "grounded-gemini" if valid_citations else "gemini-no-valid-citations"
    return result


def generate_guidance(case: dict, context: list[dict | str]) -> dict:
    _, supplied = format_numbered_context(context)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _fallback(case, context)
    try:
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        payload = json.dumps({"case": case, "context": context}, sort_keys=True, separators=(",", ":"))
        result = dict(_generate_guidance_cached(payload, model))
        return _sanitize_gemini_output(result, supplied)
    except Exception:
        return _fallback(case, context)


@lru_cache(maxsize=64)
def _generate_guidance_cached(payload: str, model: str) -> dict:
    from google.genai import types

    request_data = json.loads(payload)
    client = _get_gemini_client(os.getenv("GEMINI_API_KEY", ""))
    response = client.models.generate_content(
        model=model,
        contents=case_prompt(request_data["case"], request_data["context"]),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    result = json.loads(response.text)
    result["disclaimer"] = DISCLAIMER
    result["provider"] = "gemini"
    return result
