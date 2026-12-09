"""Centralized configuration for the Business Compliance Assistant RAG system."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_relative: str) -> Path:
    raw = os.getenv(env_key, default_relative).strip()
    path = Path(raw)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    base_dir: Path
    data_dir: Path
    chroma_dir: Path
    manifest_path: Path
    chroma_collection: str

    ollama_base_url: str
    ollama_llm_model: str
    ollama_embed_model: str
    ollama_temperature: float

    chunk_size: int
    chunk_overlap: int
    min_chars_per_page: int
    retrieval_top_k: int
    log_level: str


def load_settings() -> Settings:
    """Build and return an immutable Settings instance."""
    chroma_dir = _resolve_path("CHROMA_DIR", "vectorstore")
    return Settings(
        base_dir=BASE_DIR,
        data_dir=_resolve_path("DATA_DIR", "data"),
        chroma_dir=chroma_dir,
        manifest_path=chroma_dir / "ingestion_manifest.json",
        chroma_collection=os.getenv("CHROMA_COLLECTION", "business_compliance_docs").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        ollama_llm_model=os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b").strip(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip(),
        ollama_temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        min_chars_per_page=int(os.getenv("MIN_CHARS_PER_PAGE", "50")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure root logging with a consistent timestamped format."""
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    return logging.getLogger("business_compliance_assistant")


# Canonical folder-to-document-type mapping
CATEGORY_FOLDERS = ("MCA", "UDYAM")

FOLDER_DOC_TYPE_MAP: dict[str, str] = {
    "acts": "Act",
    "rules": "Rules",
    "notifications": "Notification",
    "faqs": "FAQ",
    "guidelines": "Guidelines",
    "registration": "Registration",
    "compliance": "Compliance",
}
