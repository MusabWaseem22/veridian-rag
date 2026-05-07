# Veridian-RAG

Industrial-level document retrieval system with:

- Multi-stage ingestion pipeline (PDF/Markdown -> chunks)
- Hybrid retrieval (semantic + BM25 keyword)
- Redis query caching for lower latency and API cost
- FastAPI backend + Streamlit dashboard
- Traceability for every answer (source chunks + scores)

## Architecture

1. **Document Processor**
   - Reads `.pdf`, `.md`, `.txt`
   - Splits content with `RecursiveCharacterTextSplitter`
2. **Retrieval Service**
   - Semantic retrieval via vector store adapter (local now, Pinecone/Milvus extension point included)
   - BM25 retrieval with `rank-bm25`
   - Hybrid score = `0.7 * semantic + 0.3 * normalized_bm25`
3. **Cache Layer**
   - Redis `SETEX` query cache
   - Falls back to in-process cache if Redis unavailable
4. **Answering**
   - OpenAI or Ollama selectable via environment variables
   - Returns answer + full traceability chunks

## Tech Stack

- LangChain
- Pinecone/Milvus ready adapter
- Redis
- OpenAI/Ollama
- Streamlit
- FastAPI

## Run Locally

```bash
cd veridian-rag
cp .env.example .env
docker compose up --build
```

UI: `http://localhost:8501`  
API: `http://localhost:8000`

## Non-Docker Run

Backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## API

### `POST /ingest`

```json
{
  "file_paths": ["data/sample.md"],
  "namespace": "default"
}
```

### `POST /query`

```json
{
  "question": "What does Veridian-RAG do?",
  "namespace": "default",
  "top_k": 5
}
```

Response includes `sources` with:

- `chunk_id`
- `source`
- `content`
- `semantic_score`
- `bm25_score`
- `hybrid_score`

## Pinecone / Milvus Integration

`backend/app/vector_store.py` has a `VectorStoreAdapter` abstraction.
Replace `LocalVectorStore` internals with:

- Pinecone upsert/query logic, or
- Milvus collection insert/search logic

No API changes required in the rest of the system.
