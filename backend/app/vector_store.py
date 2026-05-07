from __future__ import annotations

import math
from typing import Any

import numpy as np
from langchain_openai import OpenAIEmbeddings

from app.config import settings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_np = np.array(a)
    b_np = np.array(b)
    denom = np.linalg.norm(a_np) * np.linalg.norm(b_np)
    if denom == 0:
        return 0.0
    return float(np.dot(a_np, b_np) / denom)


class LocalVectorStore:
    def __init__(self):
        self._docs: dict[str, list[dict[str, Any]]] = {}
        self._embeddings = (
            OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
            if settings.openai_api_key
            else None
        )

    @staticmethod
    def _fallback_embedding(text: str, size: int = 256) -> list[float]:
        vec = [0.0] * size
        for i, ch in enumerate(text):
            vec[i % size] += ord(ch) / 255.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def upsert(self, namespace: str, docs: list[dict[str, Any]]) -> int:
        contents = [d["content"] for d in docs]
        if self._embeddings:
            vectors = self._embeddings.embed_documents(contents) if contents else []
        else:
            vectors = [self._fallback_embedding(c) for c in contents]
        payload = []
        for doc, vector in zip(docs, vectors):
            payload.append({**doc, "embedding": vector})
        self._docs.setdefault(namespace, [])
        self._docs[namespace].extend(payload)
        return len(payload)

    def query(self, namespace: str, question: str, top_k: int) -> list[dict[str, Any]]:
        namespace_docs = self._docs.get(namespace, [])
        if not namespace_docs:
            return []
        q_emb = (
            self._embeddings.embed_query(question)
            if self._embeddings
            else self._fallback_embedding(question)
        )
        ranked = []
        for doc in namespace_docs:
            score = cosine_similarity(q_emb, doc["embedding"])
            ranked.append({**doc, "semantic_score": score})
        ranked.sort(key=lambda x: x["semantic_score"], reverse=True)
        return ranked[:top_k]


class VectorStoreAdapter:
    def __init__(self):
        # Industrial-ready extension point for Pinecone or Milvus.
        # For local/dev this uses in-memory semantic storage.
        self._store = LocalVectorStore()

    def upsert(self, namespace: str, docs: list[dict[str, Any]]) -> int:
        return self._store.upsert(namespace, docs)

    def query(self, namespace: str, question: str, top_k: int) -> list[dict[str, Any]]:
        return self._store.query(namespace, question, top_k)
