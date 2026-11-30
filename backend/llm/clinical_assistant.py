"""LLM adapter with a safe offline response when no provider is configured."""

import json
import os
from functools import lru_cache
from .prompts import SYSTEM_PROMPT, case_prompt

DISCLAIMER = "This is informational only and is not a medical diagnosis or treatment recommendation. Consult a qualified healthcare professional."


def _fallback(case: dict) -> dict:
    positive = "Present" in case.get("diagnosis", "")
    risk = case.get("risk_level", "Low")
    return {
        "case_summary": f"The screening pipeline reported {case.get('diagnosis', 'an indeterminate finding')} with {case.get('confidence', 0):.1f}% model confidence. This result requires professional review.",
        "risk_interpretation": f"The configured confidence band is {risk}. Model confidence is not the same as clinical risk and should not be interpreted as a diagnosis.",
        "next_steps": ["Discuss the complete scan and report with a qualified radiologist or clinician.", "Provide relevant history, symptoms, prior scans, and laboratory results to that clinician."],
        "lifestyle_precautions": ["Avoid tobacco and limit alcohol where medically appropriate.", "Seek personalised advice before changing activity or diet."],
        "dietary_suggestions": ["Maintain balanced nutrition and hydration if medically appropriate.", "Ask a qualified clinician or dietitian for advice if appetite, digestion, diabetes, or weight changes are present."],
        "follow_up_recommendations": ["Arrange timely professional follow-up, especially for a reported positive finding." if positive else "Follow the clinician's advice for routine follow-up and return if symptoms persist or worsen.", "Seek urgent care for severe pain, jaundice, persistent vomiting, bleeding, confusion, or rapid deterioration."],
        "disclaimer": DISCLAIMER,
        "provider": "offline-safe-fallback",
    }


@lru_cache(maxsize=1)
def _get_gemini_client(api_key: str):
    from google import genai
    from google.genai import types

    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "15000"))
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


def generate_guidance(case: dict, context: list[str]) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _fallback(case)
    try:
        from google.genai import types

        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        payload = json.dumps({"case": case, "context": context}, sort_keys=True, separators=(",", ":"))
        result = _generate_guidance_cached(payload, model)
        return dict(result)
    except Exception:
        return _fallback(case)


@lru_cache(maxsize=64)
def _generate_guidance_cached(payload: str, model: str) -> dict:
    from google.genai import types

    request = json.loads(payload)
    client = _get_gemini_client(os.getenv("GEMINI_API_KEY", ""))
    response = client.models.generate_content(
            model=model,
            contents=case_prompt(request["case"], "\n\n".join(request["context"])),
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
