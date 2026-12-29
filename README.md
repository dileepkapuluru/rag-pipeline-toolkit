# RAG Pipeline Toolkit

A dependency-free reference implementation of the RAG pieces that decide
quality in production: **chunking, hybrid retrieval, reranking, grounding
checks, and retrieval evaluation**.

## Why
Most RAG demos stop at "embed and search". Production RAG fails on chunk
boundaries, keyword-vs-semantic mismatch, ungrounded answers, and no way to
measure retrieval quality. This toolkit implements each stage explicitly so
it can be tested, evaluated and swapped piece by piece.

## Features
- **Chunking** — sliding window with overlap, sentence-boundary aware
- **Hybrid retrieval** — BM25 keyword score fused with vector cosine
  (hashing-vector stand-in; swap in Bedrock/OpenAI embeddings in prod)
- **Reranking** — exact-phrase boost pass over fused scores
- **Grounding guardrail** — every answer claim must cite a supporting
  source snippet; unsupported claims are flagged, not shipped
- **Retrieval evaluation** — Recall@k and MRR for regression-testing
  chunking/embedding changes before they reach users

## Quick start
```bash
pip install -e .
python examples/demo.py
python -m pytest -q
```

```python
from rag_toolkit import HybridIndex, Document, recall_at_k

docs = [Document("1", "Kafka partitioning and consumer groups"),
        Document("2", "Redis caching strategies")]
results = HybridIndex(docs).search("kafka", k=1)
print(results[0][0].id)  # "1"
```

## Roadmap
- Pluggable embedding providers (Bedrock Titan, OpenAI) + vector store adapters
- Cross-encoder reranker interface
- Semantic chunking by embedding similarity
- Eval harness: golden Q/A set, Recall@k/MRR regression gates in CI

## Author
Kapuluru Dileep — SDE-3, Senior Java & Agentic AI Platform Engineer.
RAG, embeddings, reranking, vector DBs, LLM evals and guardrails in
production multi-agent platforms.
