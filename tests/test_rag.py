from rag_toolkit import chunk_text, HybridIndex, Document, recall_at_k, mrr
from rag_toolkit.grounding import grounded_answer

def test_chunking_overlap_and_bounds():
    text = ". ".join(f"Sentence number {i} about agents" for i in range(40)) + "."
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 3 and all(len(c) <= 220 for c in chunks)

def test_hybrid_search_ranks_relevant_first():
    docs = [Document("1", "Kafka partitioning and consumer groups"),
            Document("2", "Redis caching strategies for latency"),
            Document("3", "Kafka exactly-once delivery semantics")]
    results = HybridIndex(docs).search("kafka delivery", k=2)
    assert results[0][0].id == "3"

def test_retrieval_metrics():
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) == 0.5
    assert mrr([["a", "b"], ["c"]], [{"b"}, {"c"}]) == 0.75

def test_grounding_flags_unsupported():
    out = grounded_answer(["Kafka handles streaming events", "The moon is cheese"],
                          ["Kafka is a streaming platform for events"])
    assert out["grounding_rate"] == 0.5 and out["unsupported"] == ["The moon is cheese"]
