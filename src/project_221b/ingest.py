"""Download, clean, chunk and index the fixed Gutenberg corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from .config import Settings, settings
from .corpus import BookSpec, ChunkingSpec, load_corpus
from .retrieval import embed_texts

SCHEMA_VERSION = 2
DEFAULT_BATCH_SIZE = 32
USER_AGENT = "project-221b-corpus-ingester/0.1"

START_MARKER = re.compile(
    r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*?\*\*\*[ \t]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
END_MARKER = re.compile(
    r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*?\*\*\*[ \t]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
LEGACY_END_MARKER = re.compile(
    r"^\s*End of (?:the )?Project Gutenberg(?:'s)?\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
LEGACY_PRODUCED_BY = re.compile(r"^Produced by:?\s+.+$", re.IGNORECASE | re.DOTALL)
CHAPTER_HEADING = re.compile(
    r"^(?P<series>CHAPTER|LETTER)\s+"
    r"(?P<number>[IVXLCDM]+|\d+)(?:[.:\]]*\s*(?P<title>.*))?$",
    re.IGNORECASE,
)
ROMAN_HEADING = re.compile(r"^(?P<number>[IVXLCDM]+)$")
PART_HEADING = re.compile(
    r"^PART\s+(?P<number>[IVXLCDM]+|\d+)(?:[.\s—:-]+(?P<title>.*))?$",
    re.IGNORECASE,
)
NUMBERED_STORY_HEADING = re.compile(
    r"^(?:ADVENTURE\s+)?(?:[IVXLCDM]+|\d+)\.\s*(?P<title>.+)$",
    re.IGNORECASE,
)
TITLED_STORY_HEADING = re.compile(
    r"^(?P<title>(?:THE\s+)?(?:ADVENTURE|PROBLEM|DISAPPEARANCE)\s+OF\b.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DownloadReceipt:
    path: Path
    download_url: str
    text_sha256: str
    reused: bool


@dataclass(frozen=True)
class Chapter:
    index: int
    title: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class BookIngestion:
    spec: BookSpec
    receipt: DownloadReceipt
    chapters: tuple[Chapter, ...]
    chunk_count: int


def canonical_text_sha256(raw: bytes) -> str:
    """Hash UTF-8 text with platform-independent line endings."""
    text = decode_text(raw)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_text(raw: bytes) -> str:
    """Decode a Gutenberg text file and normalize only newline variants."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Gutenberg source is not valid UTF-8") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extract_gutenberg_body(text: str) -> str:
    """Remove Gutenberg's legal/transcription wrapper from a source file."""
    start = START_MARKER.search(text)
    if start is None:
        raise ValueError("Missing Project Gutenberg START marker")
    end = END_MARKER.search(text, start.end())
    if end is None:
        raise ValueError("Missing Project Gutenberg END marker")
    return text[start.end() : end.start()]


def _join_wrapped_lines(lines: Sequence[str]) -> str:
    joined = ""
    for line in lines:
        word = line.strip()
        if not word:
            continue
        if not joined:
            joined = word
        elif joined.endswith("-") and re.match(r"^[a-z]", word):
            joined = joined[:-1] + word
        else:
            joined += " " + word
    return re.sub(r"[ \t]+", " ", joined).strip()


def clean_gutenberg_text(raw: bytes) -> tuple[str, tuple[str, ...]]:
    """Return normalized prose and its paragraph blocks."""
    body = extract_gutenberg_body(decode_text(raw))
    legacy_end = LEGACY_END_MARKER.search(body)
    if legacy_end is not None:
        body = body[: legacy_end.start()]
    body = body.replace("\u00a0", " ").replace("\u200b", "").replace("\f", "\n")
    raw_blocks = re.split(r"\n[ \t]*\n", body)
    paragraphs = tuple(
        paragraph
        for block in raw_blocks
        if (paragraph := _join_wrapped_lines(block.splitlines()))
        and LEGACY_PRODUCED_BY.fullmatch(paragraph) is None
        and not re.fullmatch(r"\[Illustration(?::.*)?\]", paragraph, re.IGNORECASE)
    )
    if len(paragraphs) < 10:
        raise ValueError("Cleaned book has too few paragraphs")
    return "\n\n".join(paragraphs) + "\n", paragraphs


def _heading_match(paragraph: str, style: str) -> tuple[str, str, str | None] | None:
    if style == "roman":
        match = ROMAN_HEADING.fullmatch(paragraph.strip())
        if match is None:
            return None
        return ("chapter", match.group("number").upper(), None)

    if style == "story":
        value = paragraph.strip()
        if len(value) > 140:
            return None
        match = NUMBERED_STORY_HEADING.fullmatch(value)
        if match is None:
            match = TITLED_STORY_HEADING.fullmatch(value)
        if match is None:
            return None
        title = re.sub(r"\s+", " ", match.group("title")).strip()
        story_key = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        return ("story", story_key, title)

    match = CHAPTER_HEADING.fullmatch(paragraph.strip())
    if match is None:
        return None
    title = match.group("title")
    return (
        match.group("series").lower(),
        match.group("number").upper(),
        title.strip() if title else None,
    )


def _chapter_title(
    series: str, number: str, inline_title: str | None, next_paragraph: str | None
) -> str:
    if series == "story" and inline_title:
        return inline_title
    label = f"{series.title()} {number}"
    title = inline_title
    if not title and next_paragraph and _looks_like_chapter_title(next_paragraph):
        title = next_paragraph
    return f"{label} — {title}" if title else label


def _looks_like_chapter_title(paragraph: str) -> bool:
    value = paragraph.strip()
    if not value or len(value) > 120:
        return False
    if value.lower().startswith("[illustration"):
        return False
    if value.isupper():
        return True
    if value.startswith("_") and value.endswith("_") and len(value) <= 100:
        return True
    if len(value) > 100 or re.search(r"[.!?][\"']?$", value):
        return False

    words = re.findall(r"[A-Za-z]+", value)
    if len(words) == 1:
        return words[0][0].isupper() and len(words[0]) > 2
    if len(words) < 2:
        return False
    minor_words = {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
    title_words = sum(
        word[0].isupper() or word.lower() in minor_words for word in words
    )
    return title_words / len(words) >= 0.7


def find_chapters(paragraphs: Sequence[str], style: str) -> tuple[Chapter, ...]:
    """Find chapter headings, ignoring repeated table-of-contents entries."""
    candidates: dict[tuple[str, str, str], tuple[int, str | None]] = {}
    part_starts: list[int] = []
    current_part = "part-0"
    for paragraph_index, paragraph in enumerate(paragraphs):
        part_match = PART_HEADING.fullmatch(paragraph.strip())
        if part_match is not None:
            current_part = f"part-{part_match.group('number').upper()}"
            part_starts.append(paragraph_index)
        heading = _heading_match(paragraph, style)
        if heading is None:
            continue
        series, number, inline_title = heading
        key = (current_part, series, number)
        # Gutenberg texts may repeat the heading in a TOC. The later occurrence
        # starts the actual chapter for the six catalogue formats.
        candidates[key] = (paragraph_index, inline_title)

    ordered = sorted(candidates.items(), key=lambda item: item[1][0])
    if not ordered:
        raise ValueError("No chapter headings found")

    chapters: list[Chapter] = []
    for chapter_index, ((_, series, number), (start, inline_title)) in enumerate(
        ordered
    ):
        end = (
            ordered[chapter_index + 1][1][0]
            if chapter_index + 1 < len(ordered)
            else len(paragraphs)
        )
        following_part = next((position for position in part_starts if position > start), None)
        if following_part is not None and following_part < end:
            end = following_part
        next_paragraph = paragraphs[start + 1] if start + 1 < end else None
        title = _chapter_title(series, number, inline_title, next_paragraph)
        content_start = start + 1
        if (
            not inline_title
            and next_paragraph
            and _looks_like_chapter_title(next_paragraph)
        ):
            content_start += 1
        content = tuple(paragraphs[content_start:end])
        if content:
            chapters.append(Chapter(chapter_index + 1, title, content))

    if not chapters:
        raise ValueError("Chapter headings contained no text")
    return tuple(chapters)


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        sentence_breaks = [
            match.end() for match in re.finditer(r"[.!?][\"']?\s", window)
        ]
        if sentence_breaks and sentence_breaks[-1] > max_chars // 2:
            cut = sentence_breaks[-1]
        else:
            space = window.rfind(" ")
            cut = space if space > max_chars // 2 else max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


def _overlap_suffix(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    suffix = text[-overlap_chars:]
    first_space = suffix.find(" ")
    if first_space >= 0:
        suffix = suffix[first_space + 1 :]
    return suffix.strip()


def chunk_chapter(chapter: Chapter, chunking: ChunkingSpec) -> list[str]:
    """Build bounded, overlapping chunks without crossing a chapter boundary."""
    units: list[str] = []
    for paragraph in chapter.paragraphs:
        units.extend(_split_long_paragraph(paragraph, chunking.max_chars))

    chunks: list[str] = []
    buffer = ""
    for unit in units:
        separator = "\n\n" if buffer else ""
        candidate = buffer + separator + unit
        if len(candidate) <= chunking.max_chars:
            buffer = candidate
            continue

        if buffer:
            chunks.append(buffer)
            suffix = _overlap_suffix(buffer, chunking.overlap_chars)
            buffer = f"{suffix}\n\n{unit}" if suffix else unit
        else:
            buffer = unit

        if len(buffer) > chunking.max_chars:
            chunks.extend(_split_long_paragraph(buffer, chunking.max_chars)[:-1])
            buffer = _split_long_paragraph(buffer, chunking.max_chars)[-1]

    if buffer:
        chunks.append(buffer)
    return chunks


def _read_source(path: Path, spec: BookSpec) -> DownloadReceipt | None:
    if not path.exists():
        return None
    raw = path.read_bytes()
    digest = canonical_text_sha256(raw)
    if digest != spec.source_sha256:
        return None
    return DownloadReceipt(
        path=path, download_url=spec.source_url, text_sha256=digest, reused=True
    )


def _download_to_path(
    client: httpx.Client, url: str, destination: Path, expected_sha256: str
) -> None:
    """Stream a source with bounded resume attempts for slow Gutenberg mirrors."""
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    errors: list[str] = []

    for attempt in range(1, 4):
        existing_size = temporary.stat().st_size if temporary.exists() else 0
        headers = {"Range": f"bytes={existing_size}-"} if existing_size else {}
        try:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code == 416 and existing_size:
                    raw = temporary.read_bytes()
                    if canonical_text_sha256(raw) == expected_sha256:
                        return
                response.raise_for_status()
                mode = "ab" if existing_size and response.status_code == 206 else "wb"
                with temporary.open(mode) as output:
                    for block in response.iter_bytes():
                        output.write(block)

            raw = temporary.read_bytes()
            digest = canonical_text_sha256(raw)
            if digest != expected_sha256:
                temporary.unlink(missing_ok=True)
                raise ValueError(
                    f"checksum mismatch: expected {expected_sha256}, got {digest}"
                )
            temporary.replace(destination)
            return
        except (httpx.HTTPError, ValueError, OSError) as exc:
            errors.append(f"attempt {attempt}: {exc}")

    detail = "; ".join(errors)
    raise RuntimeError(f"{url}: {detail}")


def download_book(
    spec: BookSpec, books_dir: Path, force: bool = False
) -> DownloadReceipt:
    """Download one fixed source, falling back to the official mirror."""
    path = books_dir / spec.raw_filename
    if not force:
        cached = _read_source(path, spec)
        if cached is not None:
            return cached

    errors: list[str] = []
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(120, connect=20),
        headers=headers,
    ) as client:
        for url in (spec.source_url, spec.fallback_url):
            try:
                books_dir.mkdir(parents=True, exist_ok=True)
                _download_to_path(client, url, path, spec.source_sha256)
                return DownloadReceipt(
                    path=path,
                    download_url=url,
                    text_sha256=spec.source_sha256,
                    reused=False,
                )
            except RuntimeError as exc:
                errors.append(f"{url}: {exc}")

    raise RuntimeError(
        f"Could not download {spec.title!r} from a pinned source:\n" + "\n".join(errors)
    )


def prepare_book(
    spec: BookSpec,
    receipt: DownloadReceipt,
    clean_dir: Path,
    chunking: ChunkingSpec,
) -> BookIngestion:
    """Clean and chunk one downloaded book."""
    raw = receipt.path.read_bytes()
    cleaned, paragraphs = clean_gutenberg_text(raw)
    if spec.chapter_style == "whole":
        chapters = (Chapter(1, spec.title, paragraphs),)
    else:
        chapters = find_chapters(paragraphs, spec.chapter_style)
    chunk_count = sum(len(chunk_chapter(chapter, chunking)) for chapter in chapters)
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / spec.raw_filename).write_text(cleaned, encoding="utf-8")
    return BookIngestion(spec, receipt, chapters, chunk_count)


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA user_version = 2;
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;

        CREATE TABLE index_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE books (
            book_id TEXT PRIMARY KEY,
            gutenberg_id INTEGER NOT NULL UNIQUE,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            content_type TEXT NOT NULL,
            source_url TEXT NOT NULL,
            download_url TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            local_path TEXT NOT NULL,
            chapter_count INTEGER NOT NULL,
            passage_count INTEGER NOT NULL
        );
        CREATE TABLE chapters (
            book_id TEXT NOT NULL REFERENCES books(book_id),
            chapter_index INTEGER NOT NULL,
            title TEXT NOT NULL,
            passage_count INTEGER NOT NULL,
            PRIMARY KEY (book_id, chapter_index)
        );
        CREATE TABLE passages (
            passage_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL REFERENCES books(book_id),
            chapter_index INTEGER NOT NULL,
            chapter TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            embedding_model TEXT NOT NULL,
            UNIQUE (book_id, chapter_index, ordinal),
            FOREIGN KEY (book_id, chapter_index)
                REFERENCES chapters(book_id, chapter_index)
        );
        CREATE INDEX passages_by_book_chapter
            ON passages(book_id, chapter_index, ordinal);
        """
    )


def _batched(items: Sequence[object], size: int) -> Iterable[Sequence[object]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_index(
    books: Sequence[BookIngestion],
    index_path: Path,
    corpus_version: str,
    chunking: ChunkingSpec,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Embed every passage and atomically replace the SQLite index."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = index_path.with_suffix(index_path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    started = time.perf_counter()

    connection = sqlite3.connect(temporary)
    try:
        _create_schema(connection)
        total_chunks = 0
        embedding_dimension: int | None = None
        for ingestion in books:
            spec = ingestion.spec
            chapter_chunks = [
                (chapter, chunk_chapter(chapter, chunking))
                for chapter in ingestion.chapters
            ]
            passage_count = sum(len(chunks) for _, chunks in chapter_chunks)
            connection.execute(
                "INSERT INTO books VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    spec.book_id,
                    spec.gutenberg_id,
                    spec.title,
                    spec.author,
                    spec.content_type,
                    spec.citation_url,
                    ingestion.receipt.download_url,
                    ingestion.receipt.text_sha256,
                    str(ingestion.receipt.path),
                    len(ingestion.chapters),
                    passage_count,
                ),
            )
            for chapter, chunks in chapter_chunks:
                connection.execute(
                    "INSERT INTO chapters VALUES (?, ?, ?, ?)",
                    (spec.book_id, chapter.index, chapter.title, len(chunks)),
                )

            pending: list[tuple[str, str, int, str, str, int]] = []
            for chapter, chunks in chapter_chunks:
                for ordinal, text in enumerate(chunks, start=1):
                    passage_id = f"{spec.book_id}:{chapter.index:03d}:{ordinal:04d}"
                    pending.append(
                        (
                            passage_id,
                            spec.book_id,
                            chapter.index,
                            chapter.title,
                            text,
                            ordinal,
                        )
                    )

            for passage_batch in _batched(pending, batch_size):
                embedding_inputs = [
                    f"{spec.title}\n{row[3]}\n{row[4]}" for row in passage_batch
                ]
                vectors = embed_texts(embedding_inputs)
                for row, vector in zip(passage_batch, vectors, strict=True):
                    dimension = len(vector)
                    if embedding_dimension is None:
                        embedding_dimension = dimension
                    elif dimension != embedding_dimension:
                        raise RuntimeError(
                            "Embedding dimensions changed during indexing"
                        )
                    connection.execute(
                        "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            row[0],
                            row[1],
                            row[2],
                            row[3],
                            row[5],
                            row[4],
                            np.asarray(vector, dtype=np.float32).tobytes(),
                            dimension,
                            settings.embedding_model,
                        ),
                    )
            total_chunks += passage_count
            print(
                f"indexed {spec.title}: {len(ingestion.chapters)} chapters, "
                f"{passage_count} passages"
            )

        elapsed = time.perf_counter() - started
        metadata = {
            "schema_version": str(SCHEMA_VERSION),
            "corpus_version": corpus_version,
            "embedding_model": settings.embedding_model,
            "embedding_dimension": str(embedding_dimension or 0),
            "max_chars": str(chunking.max_chars),
            "overlap_chars": str(chunking.overlap_chars),
            "book_count": str(len(books)),
            "passage_count": str(total_chunks),
            "indexed_at": datetime.now(UTC).isoformat(),
            "build_seconds": f"{elapsed:.3f}",
        }
        connection.executemany(
            "INSERT INTO index_metadata VALUES (?, ?)", metadata.items()
        )
        connection.commit()
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    else:
        connection.close()

    temporary.replace(index_path)
    return metadata


def run_ingestion(
    *,
    force_download: bool = False,
    skip_download: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    runtime: Settings = settings,
) -> dict[str, object]:
    """Run the complete catalogue ingestion pipeline."""
    manifest = load_corpus(runtime.corpus_manifest_path)
    clean_dir = runtime.books_dir / "clean"
    receipts: list[DownloadReceipt] = []
    for spec in manifest.books:
        if skip_download:
            receipt = _read_source(runtime.books_dir / spec.raw_filename, spec)
            if receipt is None:
                raise FileNotFoundError(
                    f"{spec.raw_filename} is missing or has the wrong checksum"
                )
            receipts.append(receipt)
        else:
            receipt = download_book(spec, runtime.books_dir, force=force_download)
            action = "reused" if receipt.reused else "downloaded"
            print(f"{action} {spec.title} ({receipt.path.name})")
            receipts.append(receipt)

    prepared = [
        prepare_book(spec, receipt, clean_dir, manifest.chunking)
        for spec, receipt in zip(manifest.books, receipts, strict=True)
    ]
    for ingestion in prepared:
        print(
            f"cleaned {ingestion.spec.title}: {len(ingestion.chapters)} chapters, "
            f"{ingestion.chunk_count} chunks"
        )

    metadata = build_index(
        prepared,
        runtime.index_path,
        manifest.version,
        manifest.chunking,
        batch_size=max(1, batch_size),
    )
    snapshot = {
        "corpus_version": manifest.version,
        "chunking": {
            "max_chars": manifest.chunking.max_chars,
            "overlap_chars": manifest.chunking.overlap_chars,
        },
        "books": [
            {
                "book_id": ingestion.spec.book_id,
                "title": ingestion.spec.title,
                "author": ingestion.spec.author,
                "source_sha256": ingestion.receipt.text_sha256,
                "download_url": ingestion.receipt.download_url,
                "chapters": len(ingestion.chapters),
                "passages": ingestion.chunk_count,
            }
            for ingestion in prepared
        ],
        **metadata,
    }
    runtime.books_dir.mkdir(parents=True, exist_ok=True)
    (runtime.books_dir / "manifest.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"built {runtime.index_path} with {metadata['passage_count']} passages "
        f"in {metadata['build_seconds']}s"
    )
    return snapshot


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-download", action="store_true", help="redownload cached source files"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="build from existing checksum-verified source files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="number of passages sent to Ollama per embedding request",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_ingestion(
        force_download=args.force_download,
        skip_download=args.skip_download,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
