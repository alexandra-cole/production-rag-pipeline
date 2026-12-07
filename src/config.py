"""Central configuration. Every tunable lives here and can be overridden by env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Values copied straight from .env.example are treated as "not configured".
_PLACEHOLDER_KEYS = {"", "your_openai_key", "your_tavily_key", "changeme"}


def _secret(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return None if value in _PLACEHOLDER_KEYS else value


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Paths
    docs_dir: Path
    chroma_dir: Path
    collection_name: str

    # Models
    embedding_model: str
    cross_encoder_model: str
    llm_model: str

    # Retrieval sizes
    k1: int  # Stage 1 bi-encoder candidate pool
    k2: int  # Stage 2 chunks passed to the generator
    rerank_display: int  # Stage 2 rows shown in the UI

    # Confidence gate (sigmoid-normalized cross-encoder score)
    confidence_threshold: float

    # Chunking
    chunk_size: int
    chunk_overlap: int

    # Timeouts / web
    llm_timeout_s: float
    web_timeout_s: float
    web_max_results: int

    # Secrets
    openai_api_key: str | None
    tavily_api_key: str | None


def load_settings() -> Settings:
    return Settings(
        docs_dir=Path(os.getenv("DOCS_DIR", PROJECT_ROOT / "docs")),
        chroma_dir=Path(os.getenv("CHROMA_DIR", PROJECT_ROOT / ".chroma")),
        collection_name=os.getenv("CHROMA_COLLECTION", "orbit_internal_docs"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        cross_encoder_model=os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        k1=_int("RAG_K1", 20),
        k2=_int("RAG_K2", 3),
        rerank_display=_int("RAG_RERANK_DISPLAY", 5),
        confidence_threshold=_float("CONFIDENCE_THRESHOLD", 0.55),
        chunk_size=_int("CHUNK_SIZE", 900),
        chunk_overlap=_int("CHUNK_OVERLAP", 150),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 10.0),
        web_timeout_s=_float("WEB_TIMEOUT_S", 8.0),
        web_max_results=_int("WEB_MAX_RESULTS", 3),
        openai_api_key=_secret("OPENAI_API_KEY"),
        tavily_api_key=_secret("TAVILY_API_KEY"),
    )
