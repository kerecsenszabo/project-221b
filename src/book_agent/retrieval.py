"""Local dense passage retrieval and its diagnostic command."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np

from .config import settings
from .models import PassageEvidence
from .ollama import KEEP_ALIVE_SECONDS

REQUIRED_TABLES = {"index_metadata", "books", "passages"}
REQUIRED_COLUMNS = {
    "books": {"book_id", "title", "source_url"},
    "passages": {
        "passage_id",
        "book_id",
        "chapter",
        "text",
        "embedding",
        "embedding_dimension",
        "embedding_model",
    },
}


class RetrievalIndexError(RuntimeError):
    """Raised when the local passage index cannot be served safely."""


def normalize(vector: Sequence[float]) -> np.ndarray:
    """Return a float32 unit vector suitable for cosine similarity."""
    values = np.array(vector, dtype=np.float32, copy=True)
    values /= max(float(np.linalg.norm(values)), 1e-12)
    return values


def embed_texts(texts: Sequence[str]) -> list[np.ndarray]:
    """Embed one or more texts through the configured local model."""
    if not texts:
        return []
    response = httpx.post(
        f"{settings.ollama_base_url}/api/embed",
        json={
            "model": settings.embedding_model,
            "input": list(texts),
            "keep_alive": KEEP_ALIVE_SECONDS,
        },
        timeout=120,
    )
    response.raise_for_status()
    embeddings = response.json().get("embeddings", [])
    if len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected number of embeddings")
    return [normalize(vector) for vector in embeddings]


def embed_query(question: str) -> np.ndarray:
    """Embed one retrieval query."""
    vectors = embed_texts([question])
    if not vectors:
        raise ValueError("A retrieval query cannot be empty")
    return vectors[0]


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Calculate cosine similarity for two normalized vectors."""
    return float(np.dot(left, right))


def _filter_values(
    values: Sequence[str] | str | None, label: str
) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = (values,)
    cleaned = tuple(str(value).strip() for value in values if str(value).strip())
    if len(cleaned) != len(values):
        raise ValueError(f"{label} filters cannot be empty")
    return cleaned


def _read_only_connection(index_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database without permitting writes."""
    path = index_path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Retrieval index does not exist: {path}")
    if not path.is_file():
        raise RetrievalIndexError(f"Retrieval index is not a file: {path}")
    try:
        with path.open("rb"):
            pass
    except OSError as exc:
        raise RetrievalIndexError(f"Retrieval index is not readable: {path}") from exc

    uri = f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.Error as exc:
        raise RetrievalIndexError(
            f"Retrieval index is not a readable SQLite database: {path}"
        ) from exc
    return connection


def _validate_index(connection: sqlite3.Connection, index_path: Path) -> None:
    tables = {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    missing_tables = sorted(REQUIRED_TABLES - tables)
    if missing_tables:
        raise RetrievalIndexError(
            f"Retrieval index {index_path} is missing tables: "
            + ", ".join(missing_tables)
        )

    for table, required in REQUIRED_COLUMNS.items():
        columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({quote(table)})")
        }
        missing_columns = sorted(required - columns)
        if missing_columns:
            raise RetrievalIndexError(
                f"Retrieval index {index_path} table {table!r} is missing columns: "
                + ", ".join(missing_columns)
            )


def _matching_book_ids(
    connection: sqlite3.Connection,
    book_ids: Sequence[str] | str | None,
    work_titles: Sequence[str] | str | None,
) -> list[str] | None:
    """Resolve exact, case-insensitive title filters into book IDs."""
    ids = _filter_values(book_ids, "book_ids")
    titles = _filter_values(work_titles, "work_titles")
    if not ids and not titles:
        return None

    rows = list(connection.execute("SELECT book_id, title FROM books"))
    requested_ids = {value.casefold() for value in ids}
    requested_titles = {value.casefold() for value in titles}
    matches = [
        str(row["book_id"])
        for row in rows
        if (not requested_ids or str(row["book_id"]).casefold() in requested_ids)
        and (not requested_titles or str(row["title"]).casefold() in requested_titles)
    ]
    return sorted(matches)


def retrieve_passages(
    question: str,
    *,
    top_k: int | None = None,
    book_ids: Sequence[str] | str | None = None,
    work_titles: Sequence[str] | str | None = None,
    index_path: Path | str | None = None,
) -> list[PassageEvidence]:
    """Return the top dense passages for a question.

    Book IDs and work titles are exact, case-insensitive filters. When both are
    supplied, a work must match at least one value in each filter collection.
    Ties are ordered by passage ID to keep results stable across runs.
    """
    query = question.strip()
    if not query:
        raise ValueError("A retrieval question cannot be empty")

    limit = settings.retrieval_top_k if top_k is None else top_k
    if limit < 1:
        raise ValueError("top_k must be at least 1")

    path = Path(index_path) if index_path is not None else settings.index_path
    connection = _read_only_connection(path)
    try:
        _validate_index(connection, path)
        selected_books = _matching_book_ids(connection, book_ids, work_titles)
        if selected_books == []:
            return []

        parameters: tuple[str, ...] = ()
        book_clause = ""
        if selected_books is not None:
            placeholders = ", ".join("?" for _ in selected_books)
            book_clause = f"WHERE p.book_id IN ({placeholders})"
            parameters = tuple(selected_books)

        rows = list(
            connection.execute(
                f"""
                SELECT
                    p.passage_id,
                    p.book_id,
                    p.chapter,
                    p.text,
                    p.embedding,
                    p.embedding_dimension,
                    p.embedding_model,
                    b.title,
                    b.source_url
                FROM passages AS p
                JOIN books AS b ON b.book_id = p.book_id
                {book_clause}
                ORDER BY p.passage_id
                """,
                parameters,
            )
        )
    except sqlite3.Error as exc:
        raise RetrievalIndexError(f"Could not read retrieval index {path}") from exc
    finally:
        connection.close()

    if not rows:
        return []

    query_vector = embed_query(query)
    vectors: list[np.ndarray] = []
    models = {str(row["embedding_model"]) for row in rows}
    if models != {settings.embedding_model}:
        found = ", ".join(sorted(models))
        raise RetrievalIndexError(
            "Retrieval index embedding model is incompatible: "
            f"expected {settings.embedding_model!r}, found {found!r}"
        )

    for row in rows:
        dimension = int(row["embedding_dimension"])
        if dimension != query_vector.size:
            raise RetrievalIndexError(
                "Retrieval index embedding dimension is incompatible: "
                f"expected {query_vector.size}, found {dimension}"
            )
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        if vector.size != dimension:
            raise RetrievalIndexError(
                f"Stored vector {row['passage_id']} has an invalid dimension"
            )
        vectors.append(normalize(vector))

    matrix = np.vstack(vectors)
    scores = matrix @ normalize(query_vector)
    # Passage ID is the deterministic secondary key for equal scores.
    ranked_indices = sorted(
        range(len(rows)),
        key=lambda index: (-float(scores[index]), str(rows[index]["passage_id"])),
    )[:limit]
    return [
        PassageEvidence(
            passage_id=str(rows[index]["passage_id"]),
            book_id=str(rows[index]["book_id"]),
            title=str(rows[index]["title"]),
            chapter=str(rows[index]["chapter"]),
            text=str(rows[index]["text"]),
            source_url=str(rows[index]["source_url"]),
            score=float(scores[index]),
        )
        for index in ranked_indices
    ]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+", help="question to embed and retrieve")
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=settings.retrieval_top_k,
        help=f"number of passages to return (default: {settings.retrieval_top_k})",
    )
    parser.add_argument(
        "--book-id",
        action="append",
        dest="book_ids",
        help="restrict retrieval to an exact book ID; may be repeated",
    )
    parser.add_argument(
        "--title",
        action="append",
        dest="work_titles",
        help="restrict retrieval to an exact work title; may be repeated",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=settings.index_path,
        help=f"SQLite passage index (default: {settings.index_path})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        results = retrieve_passages(
            " ".join(args.question),
            top_k=args.top_k,
            book_ids=args.book_ids,
            work_titles=args.work_titles,
            index_path=args.index,
        )
    except (httpx.HTTPError, RetrievalIndexError, ValueError) as exc:
        raise SystemExit(f"retrieval failed: {exc}") from exc

    if not results:
        print("No matching passages.")
        return
    for rank, evidence in enumerate(results, start=1):
        print(
            f"{rank}. score={evidence.score:.6f} id={evidence.passage_id}\n"
            f"   {evidence.title} / {evidence.chapter}\n"
            f"   {evidence.source_url}\n"
            f"   {evidence.text}"
        )


if __name__ == "__main__":
    main()
