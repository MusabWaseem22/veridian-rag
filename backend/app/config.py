import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    llm_provider = os.getenv("LLM_PROVIDER", "openai")
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1")
    vector_store = os.getenv("VECTOR_STORE", "local")
    pinecone_api_key = os.getenv("PINECONE_API_KEY", "")
    pinecone_index = os.getenv("PINECONE_INDEX", "")
    milvus_uri = os.getenv("MILVUS_URI", "")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    top_k = int(os.getenv("TOP_K", "5"))


settings = Settings()
