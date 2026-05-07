from __future__ import annotations

import httpx
from openai import OpenAI

from app.config import settings


def build_prompt(question: str, contexts: list[dict]) -> str:
    context_block = "\n\n".join(
        [f"[{i+1}] source={c['source']}\n{c['content']}" for i, c in enumerate(contexts)]
    )
    return (
        "You are Veridian-RAG assistant. Use only the provided context.\n"
        "If answer is not in context, say you don't have enough evidence.\n\n"
        f"Question: {question}\n\nContext:\n{context_block}"
    )


def generate_answer(question: str, contexts: list[dict]) -> str:
    prompt = build_prompt(question, contexts)
    if settings.llm_provider == "ollama":
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json().get("response", "No response")

    if not settings.openai_api_key:
        return "No OPENAI_API_KEY configured. Retrieved context is returned in sources."

    client = OpenAI(api_key=settings.openai_api_key)
    res = client.chat.completions.create(
        model=settings.openai_model,
        temperature=0.1,
        messages=[{"role": "user", "content": prompt}],
    )
    return res.choices[0].message.content or "No response"
