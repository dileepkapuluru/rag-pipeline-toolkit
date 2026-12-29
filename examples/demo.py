from rag_toolkit import chunk_text, HybridIndex, Document

text = open(__file__).read()
docs = [Document(str(i), c) for i, c in enumerate(chunk_text(text * 3, size=300, overlap=50))]
for doc, score in HybridIndex(docs).search("hybrid retrieval", k=3):
    print(score, doc.text[:80].replace("\n", " "))
