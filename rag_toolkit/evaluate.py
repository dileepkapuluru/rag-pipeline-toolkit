def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant: return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)

def mrr(rankings: list[list[str]], relevant_sets: list[set[str]]) -> float:
    """Mean reciprocal rank across queries."""
    total = 0.0
    for retrieved, relevant in zip(rankings, relevant_sets):
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                total += 1.0 / rank
                break
    return total / len(rankings) if rankings else 0.0
