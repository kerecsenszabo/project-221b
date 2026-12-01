"""Runtime configuration shared by local model and retrieval components."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no"}


@dataclass(frozen=True)
class Settings:
    root: Path = field(default_factory=lambda: PROJECT_ROOT)
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    generation_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "granite4.2:3b")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    )
    use_llm: bool = field(default_factory=lambda: _env_flag("USE_LLM", True))
    max_tool_steps: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_STEPS", "4"))
    )
    retrieval_top_k: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "5"))
    )

    @property
    def books_dir(self) -> Path:
        return self.root / "data" / "books"

    @property
    def corpus_manifest_path(self) -> Path:
        return self.root / "data" / "corpus.json"

    @property
    def index_path(self) -> Path:
        return self.root / "data" / "index" / "passages.sqlite3"

    @property
    def trace_path(self) -> Path:
        return self.root / "data" / "traces.sqlite3"


settings = Settings()
