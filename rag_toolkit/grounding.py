def grounded_answer(answer_claims: list[str], sources: list[str]) -> dict:
    """Citation check: every claim must be supported by a source snippet.
    Unsupported claims are flagged instead of silently shipped — the
    hallucination guardrail used in production RAG."""
    supported, unsupported = [], []
    for claim in answer_claims:
        words = {w.lower() for w in claim.split() if len(w) > 3}
        hit = any(len(words & {w.lower() for w in s.split()}) >= max(2, len(words) // 2)
                  for s in sources)
        (supported if hit else unsupported).append(claim)
    return {"supported": supported, "unsupported": unsupported,
            "grounding_rate": len(supported) / len(answer_claims) if answer_claims else 1.0}
