# Veridian-RAG

Veridian-RAG is an industrial retrieval platform that combines semantic vector search with BM25 keyword search.

It uses a Redis cache layer to store frequent query responses and reduce latency.

Each answer returns traceability metadata including the source file, chunk id, and retrieval scores.
