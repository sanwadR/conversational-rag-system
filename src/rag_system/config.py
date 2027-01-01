"""Centralized configuration for Phase 1.

Keeping every model name, chunk size, and path here makes experiments easy:
you can edit `.env` (or pass CLI flags) without touching pipeline code.
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Which LLM provider generates the final answer
    llm_provider: Literal["gemini", "ollama"] = "gemini"

    # Gemini API Free Tier (https://aistudio.google.com/)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Ollama (100% local offline alternative)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Free local embedding model (runs on CPU, 384 dimensions)
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Local persistent ChromaDB folder
    chroma_dir: Path = Path("data/chroma_db")
    collection_name: str = "rag_phase1"

    # Chunking & retrieval defaults (great starting point for experiments)
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    temperature: float = 0.1


def get_settings() -> Settings:
    """Return settings loaded from environment variables and `.env`."""
    return Settings()
