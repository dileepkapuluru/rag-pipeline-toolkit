from dataclasses import dataclass, field
import math, re
from collections import Counter

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)

class HybridIndex:
    """Hybrid retrieval: BM25-style keyword score fused with a hashing-vector
    cosine score (stand-in for embeddings), then a rerank pass that boosts
    exact phrase matches. Swap `embed` for a real embedding model in prod."""
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.doc_tokens = [_tokens(d.text) for d in docs]
        self.df = Counter(t for toks in self.doc_tokens for t in set(toks))
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(len(docs), 1)

    def _bm25(self, query_tokens, idx, k1=1.5, b=0.75):
        toks, tf, n = self.doc_tokens[idx], Counter(self.doc_tokens[idx]), len(self.docs)
        score = 0.0
        for term in query_tokens:
            if term not in tf: continue
            idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * len(toks) / self.avg_len)
            score += idf * tf[term] * (k1 + 1) / denom
        return score

    def _vector(self, query_tokens, idx):
        q, d = Counter(query_tokens), Counter(self.doc_tokens[idx])
        dot = sum(q[t] * d.get(t, 0) for t in q)
        norm = math.sqrt(sum(v*v for v in q.values())) * math.sqrt(sum(v*v for v in d.values()))
        return dot / norm if norm else 0.0

    def search(self, query: str, k: int = 5, alpha: float = 0.5) -> list[tuple[Document, float]]:
        qt = _tokens(query)
        scored = []
        for i, doc in enumerate(self.docs):
            score = alpha * self._bm25(qt, i) + (1 - alpha) * self._vector(qt, i) * 10
            if query.lower() in doc.text.lower():   # rerank: exact phrase boost
                score *= 1.5
            scored.append((doc, round(score, 4)))
        return sorted(scored, key=lambda x: -x[1])[:k]
