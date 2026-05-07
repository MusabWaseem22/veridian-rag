from __future__ import annotations

from fastapi import FastAPI

from app.cache import QueryCache
from app.llm import generate_answer
from app.models import IngestRequest, QueryRequest, QueryResponse, SourceChunk
from app.processor import split_documents
from app.retriever import HybridRetriever
from app.vector_store import VectorStoreAdapter

app = FastAPI(title="Veridian-RAG Backend", version="1.0.0")

vector_store = VectorStoreAdapter()
retriever = HybridRetriever(vector_store)
cache = QueryCache()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(payload: IngestRequest):
    chunks = split_documents(payload.file_paths)
    inserted = retriever.index(payload.namespace, chunks)
    return {"namespace": payload.namespace, "chunks_inserted": inserted}


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest):
    cache_key = f"{payload.namespace}:{payload.question}:{payload.top_k}"
    cached = cache.get(cache_key)
    if cached:
        return QueryResponse(**cached, cache_hit=True)

    results = retriever.retrieve(payload.namespace, payload.question, payload.top_k)
    answer = generate_answer(payload.question, results)
    response = {
        "answer": answer,
        "sources": [SourceChunk(**item).model_dump() for item in results],
        "cache_hit": False,
    }
    cache.set(cache_key, response)
    return QueryResponse(**response)
