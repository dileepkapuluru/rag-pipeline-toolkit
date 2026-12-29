"""RAG pipeline toolkit: chunking, hybrid retrieval, reranking, grounded
answering and retrieval evaluation — dependency-free reference implementation."""
from .chunking import chunk_text
from .retrieval import HybridIndex, Document
from .evaluate import recall_at_k, mrr
__all__ = ["chunk_text", "HybridIndex", "Document", "recall_at_k", "mrr"]
