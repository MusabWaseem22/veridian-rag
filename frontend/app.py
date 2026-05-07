import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Veridian-RAG", layout="wide")
st.title("Veridian-RAG Dashboard")
st.caption("Industrial RAG: Hybrid Search + Cache + Traceability")

namespace = st.text_input("Namespace", value="default")

st.subheader("1) Ingest Documents")
paths = st.text_area("File paths (one per line)", value="data/sample.md")
if st.button("Ingest"):
    file_paths = [p.strip() for p in paths.splitlines() if p.strip()]
    resp = requests.post(
        f"{BACKEND_URL}/ingest", json={"file_paths": file_paths, "namespace": namespace}, timeout=120
    )
    st.json(resp.json())

st.subheader("2) Query")
question = st.text_input("Question", value="What is Veridian-RAG?")
top_k = st.slider("Top K", min_value=1, max_value=10, value=5)
if st.button("Ask"):
    resp = requests.post(
        f"{BACKEND_URL}/query",
        json={"question": question, "namespace": namespace, "top_k": top_k},
        timeout=120,
    )
    data = resp.json()
    st.markdown("### Answer")
    st.write(data.get("answer", "No answer"))
    st.write(f"Cache hit: `{data.get('cache_hit', False)}`")
    st.markdown("### Traceability (Source Chunks)")
    for i, src in enumerate(data.get("sources", []), start=1):
        with st.expander(f"{i}. {src.get('source')} | score={src.get('hybrid_score'):.3f}"):
            st.code(src.get("content", ""))
            st.write(
                {
                    "chunk_id": src.get("chunk_id"),
                    "semantic_score": src.get("semantic_score"),
                    "bm25_score": src.get("bm25_score"),
                    "hybrid_score": src.get("hybrid_score"),
                }
            )
