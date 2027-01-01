"""LLM answer generator supporting Gemini API (free tier) and Ollama (100% offline).

Using a thin wrapper here keeps the rest of our RAG pipeline provider-agnostic.
"""

from __future__ import annotations

import httpx

from rag_system.config import Settings
from rag_system.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_system.schemas import SearchResult

NOT_FOUND_MESSAGE = "I could not find this information in the provided documents."


def generate_answer(question: str, results: list[SearchResult], settings: Settings) -> str:
    """Generate a grounded answer from retrieved chunks using the configured free LLM."""
    if not results:
        return NOT_FOUND_MESSAGE

    user_prompt = build_user_prompt(question, results)

    if settings.llm_provider == "gemini":
        return _call_gemini(user_prompt, settings)
    if settings.llm_provider == "ollama":
        return _call_ollama(user_prompt, settings)

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")


def _call_gemini(user_prompt: str, settings: Settings) -> str:
    if not settings.gemini_api_key or settings.gemini_api_key.startswith("your_free_"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set.\n"
            "1. Get a free key at https://aistudio.google.com/\n"
            "2. Copy `.env.example` to `.env` and paste your key.\n"
            "   (Or set LLM_PROVIDER=ollama to run 100% offline without any key.)"
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=settings.temperature,
            ),
        )
    except Exception as exc:  # pragma: no cover - network/rate-limit handling
        msg = str(exc)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise RuntimeError(
                "Gemini free-tier rate limit hit (HTTP 429). "
                "Wait a few seconds and run the command again."
            ) from exc
        raise

    return (response.text or "").strip() or NOT_FOUND_MESSAGE


def _call_ollama(user_prompt: str, settings: Settings) -> str:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "options": {"temperature": settings.temperature},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = httpx.post(url, json=payload, timeout=120.0)
        resp.raise_for_status()
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {settings.ollama_base_url}. "
            "Make sure Ollama is running and you pulled the model, e.g.:\n"
            f"  ollama pull {settings.ollama_model}"
        ) from exc

    data = resp.json()
    return str(data.get("message", {}).get("content", "")).strip() or NOT_FOUND_MESSAGE
