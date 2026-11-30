"""Fixed catalogue definitions used by corpus ingestion and retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config import settings

ChapterStyle = Literal["chapter", "roman", "story", "whole"]
ContentType = Literal[
    "novel", "short_story_collection", "individual_story", "biography"
]


@dataclass(frozen=True)
class BookSpec:
    book_id: str
    gutenberg_id: int
    title: str
    author: str
    source_url: str
    fallback_url: str
    source_sha256: str
    chapter_style: ChapterStyle
    content_type: ContentType
    expected_section_count: int

    @property
    def citation_url(self) -> str:
        return f"https://www.gutenberg.org/ebooks/{self.gutenberg_id}"

    @property
    def raw_filename(self) -> str:
        return f"{self.book_id}.txt"


@dataclass(frozen=True)
class ChunkingSpec:
    max_chars: int
    overlap_chars: int


@dataclass(frozen=True)
class CorpusManifest:
    version: str
    books: tuple[BookSpec, ...]
    chunking: ChunkingSpec


def load_corpus(path: Path | None = None) -> CorpusManifest:
    """Load and validate the checked-in catalogue manifest."""
    manifest_path = path or settings.corpus_manifest_path
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    books = tuple(BookSpec(**item) for item in payload["books"])
    chunking = ChunkingSpec(**payload["chunking"])

    ids = [book.book_id for book in books]
    gutenberg_ids = [book.gutenberg_id for book in books]
    if len(set(ids)) != len(ids) or len(set(gutenberg_ids)) != len(gutenberg_ids):
        raise ValueError("Corpus manifest contains duplicate books")
    if chunking.max_chars < 200:
        raise ValueError("Chunk size must be at least 200 characters")
    if not 0 <= chunking.overlap_chars < chunking.max_chars // 2:
        raise ValueError("Chunk overlap must be less than half the chunk size")

    return CorpusManifest(version=payload["version"], books=books, chunking=chunking)
