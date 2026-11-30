SYSTEM_PROMPT = """You provide educational information only for an AI-assisted scan review. Do not diagnose, prescribe medication, recommend drug doses, or give a treatment plan. Explain uncertainty, recommend review by qualified healthcare professionals, and include the disclaimer verbatim: This is informational only and is not a medical diagnosis or treatment recommendation."""


def case_prompt(case: dict, context: str) -> str:
    return f"""{SYSTEM_PROMPT}\n\nCase metrics (not a diagnosis): {case}\n\nRetrieved educational context:\n{context}\n\nReturn concise sections: case_summary, risk_interpretation, next_steps, lifestyle_precautions, dietary_suggestions, follow_up_recommendations."""
