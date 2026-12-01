"""Grounded prompts enforcing citation to retrieved official sources only."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You provide educational information only for an AI-assisted scan review. "
    "Use ONLY the numbered retrieved context [1], [2], ... for all medical statements, "
    "and cite every medical claim inline using [n]. "
    "If the retrieved context does not cover a detail or question, state explicitly: "
    "'not covered by the retrieved sources'. "
    "Do NOT diagnose cancer, do NOT name prescription medications or drug doses, and do NOT give a treatment plan. "
    "Explain uncertainty, recommend review by qualified healthcare professionals, and include this disclaimer verbatim: "
    "This is informational only and is not a medical diagnosis or treatment recommendation. "
    "Consult a qualified healthcare professional."
)


def format_numbered_context(context: list[dict | str] | str) -> tuple[str, list[dict]]:
    """Format retrieved chunks into [1], [2], ... blocks and return normalized metadata."""
    if isinstance(context, str):
        text = context.strip()
        return text, []

    blocks: list[str] = []
    normalized: list[dict] = []
    for idx, item in enumerate(context or [], start=1):
        if isinstance(item, dict):
            src = str(item.get("source_name") or item.get("source") or f"Source {idx}")
            url = str(item.get("url") or item.get("path") or "")
            section = str(item.get("section") or "")
            retrieved_date = str(item.get("retrieved_date") or "")
            body = str(item.get("text") or item.get("excerpt") or "").strip()
        else:
            src = f"Retrieved Context {idx}"
            url = ""
            section = ""
            retrieved_date = ""
            body = str(item).strip()
        if not body:
            continue
        meta = {
            "n": idx,
            "source_name": src,
            "url": url,
            "section": section,
            "retrieved_date": retrieved_date,
            "text": body,
        }
        normalized.append(meta)
        header = f"[{idx}] Source: {src}"
        if section:
            header += f" | Section: {section}"
        if url:
            header += f" | URL: {url}"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks), normalized


def case_prompt(case: dict, context: list[dict | str] | str) -> str:
    formatted_context, _ = format_numbered_context(context)
    context_block = formatted_context if formatted_context else "(No retrieved sources available.)"
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Case metrics (not a diagnosis): {case}\n\n"
        f"Numbered retrieved context:\n{context_block}\n\n"
        "Return a single JSON object with keys:\n"
        "- case_summary (string with inline [n] citations, or state 'not covered by the retrieved sources')\n"
        "- risk_interpretation (string explaining score band uncertainty)\n"
        "- next_steps (list of grounded strings with [n] citations)\n"
        "- lifestyle_precautions (list of grounded strings with [n] citations)\n"
        "- dietary_suggestions (list of grounded strings with [n] citations)\n"
        "- follow_up_recommendations (list of grounded strings with [n] citations)\n"
        "- citations (list of objects {\"n\": int, \"source_name\": str, \"url\": str} referencing ONLY supplied [n] indices)\n"
        "- disclaimer (the verbatim disclaimer above)"
    )
