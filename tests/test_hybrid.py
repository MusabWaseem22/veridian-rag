from backend.app.retriever import HybridRetriever


class DummyStore:
    def __init__(self):
        self.docs = []

    def upsert(self, namespace, docs):
        self.docs.extend(docs)
        return len(docs)

    def query(self, namespace, question, top_k):
        return [
            {**d, "semantic_score": 0.9 if "hybrid" in d["content"].lower() else 0.4}
            for d in self.docs
        ][:top_k]


def test_hybrid_retriever_returns_ranked_chunks():
    retriever = HybridRetriever(DummyStore())
    docs = [
        {"chunk_id": "a", "source": "x", "content": "hybrid retrieval combines semantic and keyword"},
        {"chunk_id": "b", "source": "x", "content": "unrelated content"},
    ]
    retriever.index("default", docs)
    hits = retriever.retrieve("default", "hybrid retrieval", top_k=2)
    assert len(hits) == 2
    assert hits[0]["chunk_id"] == "a"
