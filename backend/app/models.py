from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    file_paths: list[str] = Field(min_length=1)
    namespace: str = "default"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    namespace: str = "default"
    top_k: int = 5


class SourceChunk(BaseModel):
    chunk_id: str
    source: str
    content: str
    semantic_score: float
    bm25_score: float
    hybrid_score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    cache_hit: bool
