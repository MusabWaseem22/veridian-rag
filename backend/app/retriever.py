from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.vector_store import VectorStoreAdapter


def tokenize(text: str) -> list[str]:
    return [t for t in text.lower().split() if t.strip()]


class HybridRetriever:
    def __init__(self, vector_store: VectorStoreAdapter):
        self.vector_store = vector_store
        self._namespace_docs: dict[str, list[dict]] = {}

    def index(self, namespace: str, docs: list[dict]) -> int:
        self._namespace_docs.setdefault(namespace, [])
        self._namespace_docs[namespace].extend(docs)
        return self.vector_store.upsert(namespace, docs)

    def retrieve(self, namespace: str, question: str, top_k: int = 5) -> list[dict]:
        semantic_hits = self.vector_store.query(namespace, question, top_k=top_k * 3)
        docs = self._namespace_docs.get(namespace, [])
        if not docs:
            return []

        corpus_tokens = [tokenize(d["content"]) for d in docs]
        bm25 = BM25Okapi(corpus_tokens)
        bm25_scores = bm25.get_scores(tokenize(question))
        bm25_map = {docs[i]["chunk_id"]: float(score) for i, score in enumerate(bm25_scores)}
        max_bm25 = max(bm25_scores) if len(bm25_scores) else 1.0
        if max_bm25 == 0:
            max_bm25 = 1.0

        ranked = []
        seen = set()
        for hit in semantic_hits:
            cid = hit["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            bm25_score = bm25_map.get(cid, 0.0)
            hybrid_score = 0.7 * hit["semantic_score"] + 0.3 * (bm25_score / max_bm25)
            ranked.append(
                {
                    "chunk_id": cid,
                    "source": hit["source"],
                    "content": hit["content"],
                    "semantic_score": float(hit["semantic_score"]),
                    "bm25_score": float(bm25_score),
                    "hybrid_score": float(hybrid_score),
                }
            )

        ranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return ranked[:top_k]
