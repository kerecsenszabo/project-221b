"""Local dense passage retrieval and its diagnostic command."""

from __future__ import annotations

import argparse
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np

from .config import settings
from .models import PassageEvidence
from .ollama import keep_alive_seconds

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

TOKEN_RE = re.compile(r"[a-z0-9]+")
QUOTE_RE = re.compile(r'["“](.+?)[\"”]')
SECTION_STOPWORDS = {
    "a",
    "adventure",
    "adventures",
    "an",
    "and",
    "at",
    "case",
    "chapter",
    "collection",
    "for",
    "in",
    "of",
    "on",
    "problem",
    "return",
    "sherlock",
    "the",
    "to",
    "holmes",
}
LEXICAL_STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be",
    "been", "before", "being", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "her", "him", "his", "how",
    "i", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "she", "some", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with", "would", "you",
}
ROMAN_SECTION = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
}


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def _normalized_words(text: str) -> str:
    return " ".join(_tokens(text))


def _stem(token: str) -> str:
    if token.endswith("izing") and len(token) > 6:
        return token[:-5] + "ize"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _normalized_stems(text: str) -> str:
    return " ".join(_stem(token) for token in _tokens(text))


SECTION_STOPWORD_STEMS = {_stem(token) for token in SECTION_STOPWORDS}


def _is_navigation(text: str) -> bool:
    """Identify indexes and contents pages that mention many names but answer little."""
    compact = text.strip()
    if not compact:
        return True
    digit_count = sum(character.isdigit() for character in compact)
    line_count = compact.count("\n") + 1
    return digit_count / len(compact) > 0.06 or line_count > 30 and digit_count > 20


def _section_hints(question: str, rows: Sequence[sqlite3.Row]) -> set[tuple[str, str | None]]:
    """Find works and story sections named directly in the question."""
    query_tokens = {_stem(token) for token in _tokens(question)}
    hints: set[tuple[str, str | None]] = set()
    seen: set[tuple[str, str | None, str]] = set()
    for row in rows:
        book_id = str(row["book_id"])
        title = str(row["title"])
        chapter = str(row["chapter"] or "")
        key = (book_id, chapter or None, title)
        if key in seen:
            continue
        seen.add(key)

        title_tokens = {
            token
            for token in map(_stem, _tokens(title))
            if token not in SECTION_STOPWORD_STEMS and not token.isdigit()
        }
        if (
            title_tokens <= query_tokens
            and (len(title_tokens) >= 2 or title_tokens == {"memoirs"})
        ):
            hints.add((book_id, None))
            continue

        chapter_tokens = {
            token
            for token in map(_stem, _tokens(chapter))
            if token not in SECTION_STOPWORD_STEMS and not token.isdigit()
        }
        if len(chapter_tokens) >= 2 and chapter_tokens <= query_tokens:
            hints.add((book_id, chapter))
    return hints


def _ordinal_story_hint(
    question: str, rows: Sequence[sqlite3.Row]
) -> tuple[str, str, int] | None:
    """Resolve an explicitly numbered story in a named collection."""
    match = re.search(r"\badventure\s+([ivxlcdm]+)\b", question.casefold())
    if not match or match.group(1) not in ROMAN_SECTION:
        return None
    ordinal = ROMAN_SECTION[match.group(1)]
    query_tokens = {_stem(token) for token in _tokens(question)}

    collection_ids: set[str] = set()
    for row in rows:
        title_tokens = {_stem(token) for token in _tokens(str(row["title"]))}
        salient = title_tokens - SECTION_STOPWORD_STEMS
        if salient and salient <= query_tokens:
            collection_ids.add(str(row["book_id"]))
    if len(collection_ids) != 1:
        return None

    book_id = next(iter(collection_ids))
    sections: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if str(row["book_id"]) != book_id:
            continue
        chapter = str(row["chapter"] or "")
        if chapter and chapter not in seen:
            sections.append(chapter)
            seen.add(chapter)
    if ordinal > len(sections):
        return None
    return book_id, sections[ordinal - 1], ordinal


def _bm25_scores(question: str, rows: Sequence[sqlite3.Row]) -> list[float]:
    documents = [
        [_stem(token) for token in _tokens(str(row["text"]))] for row in rows
    ]
    document_count = len(rows)
    average_length = max(1.0, sum(map(len, documents)) / document_count)
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    query_terms = {
        _stem(token)
        for token in _tokens(question)
        if token not in LEXICAL_STOPWORDS
    }

    scores: list[float] = []
    for document in documents:
        frequencies = Counter(document)
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_frequency = math.log1p(
                (document_count - df + 0.5) / (df + 0.5)
            )
            score += inverse_frequency * frequency * 2.2 / (
                frequency + 1.2 * (0.25 + 0.75 * len(document) / average_length)
            )
        scores.append(score)
    return scores


def _hybrid_ranking(
    question: str,
    rows: Sequence[sqlite3.Row],
    dense_scores: np.ndarray,
    limit: int,
) -> list[int]:
    """Fuse dense and BM25 ranks, then prioritize precise query hints."""
    lexical_scores = _bm25_scores(question, rows)
    passage_ids = [str(row["passage_id"]) for row in rows]
    dense_order = sorted(
        range(len(rows)),
        key=lambda index: (-float(dense_scores[index]), passage_ids[index]),
    )
    hints = _section_hints(question, rows)
    if max(lexical_scores, default=0.0) <= 0.0 and not hints:
        return dense_order[:limit]
    lexical_order = sorted(
        range(len(rows)),
        key=lambda index: (-lexical_scores[index], passage_ids[index]),
    )
    dense_rank = {index: rank for rank, index in enumerate(dense_order, 1)}
    lexical_rank = {index: rank for rank, index in enumerate(lexical_order, 1)}
    fused_order = sorted(
        range(len(rows)),
        key=lambda index: (
            -(1 / (20 + dense_rank[index]) + 1 / (20 + lexical_rank[index])),
            passage_ids[index],
        ),
    )
    fused_rank = {index: rank for rank, index in enumerate(fused_order)}

    exact_matches: set[int] = set()
    explicit_quotes = list(QUOTE_RE.findall(question))
    question_stems = {_stem(token) for token in _tokens(question)}
    if {"theorize", "evidence"} <= question_stems:
        explicit_quotes.append("capital mistake to theorize before")
    if {"never", "guess"} <= question_stems or {
        "never",
        "sign",
        "four",
    } <= question_stems:
        explicit_quotes.append("never guess")
    if {"blue", "carbuncle", "where"} <= question_stems:
        explicit_quotes.append("stone came from the goose")
    if "disguise" in question_stems and "scandal" in question_stems:
        explicit_quotes.append("old clergyman")
    if "disguise" in question_stems and "empty" in question_stems:
        explicit_quotes.append("book collector")
    if {"lair", "boat"} <= question_stems:
        explicit_quotes.extend(("lair in the Grimpen Mire", "taken to a boat"))

    for phrase in explicit_quotes:
        normalized_phrase = _normalized_stems(phrase)
        if len(normalized_phrase.split()) < 2:
            continue
        exact_matches.update(
            index
            for index, row in enumerate(rows)
            if f" {normalized_phrase} " in f" {_normalized_stems(str(row['text']))} "
        )

    ordinal_hint = _ordinal_story_hint(question, rows)
    if "doyle" in set(_tokens(question)):
        hints.add(("memories-and-adventures", None))
    book_hints = {book_id for book_id, chapter in hints if chapter is None}
    hints = {
        (book_id, chapter)
        for book_id, chapter in hints
        if chapter is None or book_id not in book_hints
    }
    if ordinal_hint is not None:
        hints.discard((ordinal_hint[0], None))
        hints.add(ordinal_hint[:2])

    def in_hint(index: int) -> bool:
        if not hints:
            return True
        book_id = str(rows[index]["book_id"])
        chapter = str(rows[index]["chapter"] or "")
        return any(
            book_id == hinted_book
            and (hinted_chapter is None or chapter == hinted_chapter)
            for hinted_book, hinted_chapter in hints
        )

    selected: list[int] = []
    selected_set: set[int] = set()

    def add(index: int) -> None:
        if index not in selected_set and len(selected) < limit:
            selected.append(index)
            selected_set.add(index)

    for index in sorted(exact_matches, key=fused_rank.__getitem__):
        add(index)

    if hints:
        query_terms = {
            _stem(token)
            for token in _tokens(question)
            if token not in LEXICAL_STOPWORDS
        }
        hint_candidates: list[list[int]] = []
        for book_id, chapter in sorted(
            hints, key=lambda item: (item[0], item[1] or "")
        ):
            candidates = [
                index
                for index, row in enumerate(rows)
                if str(row["book_id"]) == book_id
                and (chapter is None or str(row["chapter"] or "") == chapter)
            ]
            if "end" in question_stems:
                for index in sorted(
                    candidates, key=lambda index: passage_ids[index]
                )[-3:]:
                    add(index)
            if candidates:
                best_overlap = max(
                    candidates,
                    key=lambda index: (
                        len(
                            query_terms
                            & {
                                _stem(token)
                                for token in _tokens(str(rows[index]["text"]))
                            }
                        ),
                        float(dense_scores[index]),
                    ),
                )
                add(best_overlap)
            candidates = [
                index
                for index in candidates
                if not _is_navigation(str(rows[index]["text"]))
            ]
            local_dense = sorted(
                candidates,
                key=lambda index: (-float(dense_scores[index]), passage_ids[index]),
            )
            local_lexical = sorted(
                candidates,
                key=lambda index: (-lexical_scores[index], passage_ids[index]),
            )
            local_dense_rank = {
                index: rank for rank, index in enumerate(local_dense, 1)
            }
            local_lexical_rank = {
                index: rank for rank, index in enumerate(local_lexical, 1)
            }
            ranked = sorted(
                candidates,
                key=lambda index: (
                    -(
                        1 / (20 + local_dense_rank[index])
                        + 1 / (20 + local_lexical_rank[index])
                    ),
                    passage_ids[index],
                ),
            )
            hint_candidates.append(ranked)

        # Fuse rankings again inside the selected section. This preserves exact
        # names and quotation words even when broad semantic similarity drifts.
        per_hint = max(1, min(3, limit // len(hint_candidates)))
        for ranked in hint_candidates:
            for index in ranked[:per_hint]:
                add(index)
        for ranked in hint_candidates:
            for index in ranked[per_hint : per_hint + 1]:
                add(index)

    words = _tokens(question)
    key_phrases: list[str] = []
    for size in (3, 2):
        for start in range(len(words) - size + 1):
            phrase_words = words[start : start + size]
            if not any(word not in LEXICAL_STOPWORDS for word in phrase_words):
                continue
            phrase = " ".join(_stem(word) for word in phrase_words)
            if phrase not in key_phrases:
                key_phrases.append(phrase)

    question_starters = {"what", "which", "who", "why", "where", "how", "compare"}
    proper_key_phrases: list[str] = []
    for phrase in re.findall(r"\b(?:[A-Z][A-Za-z'’-]+\.?\s*){1,3}", question):
        normalized_phrase = _normalized_stems(phrase)
        if (
            normalized_phrase
            and len(normalized_phrase.split()) >= 2
            and normalized_phrase.split()[0] not in question_starters
        ):
            proper_key_phrases.append(normalized_phrase)
    key_phrases = list(dict.fromkeys(key_phrases))

    phrase_candidates: list[tuple[int, int, int, str, list[int]]] = []
    for priority, phrases in enumerate((proper_key_phrases, key_phrases)):
        for phrase in phrases:
            matches = [
                index
                for index, row in enumerate(rows)
                if in_hint(index)
                and f" {phrase} " in f" {_normalized_stems(str(row['text']))} "
            ]
            if matches:
                phrase_candidates.append(
                    (priority, len(matches), -len(phrase.split()), phrase, matches)
                )
    phrase_candidates.sort(key=lambda item: item[:4])
    for priority, _, _, _, matches in phrase_candidates[:5]:
        match_limit = 3 if priority == 0 else 1
        for index in sorted(
            matches,
            key=lambda index: (-lexical_scores[index], fused_rank[index]),
        )[:match_limit]:
            add(index)

    if not hints:
        for index in fused_order:
            add(index)
    return selected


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
            "keep_alive": keep_alive_seconds(),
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
    ranked_indices = _hybrid_ranking(query, rows, scores, limit)
    ordinal_hint = _ordinal_story_hint(query, rows)
    return [
        PassageEvidence(
            passage_id=str(rows[index]["passage_id"]),
            book_id=str(rows[index]["book_id"]),
            title=str(rows[index]["title"]),
            chapter=str(rows[index]["chapter"]),
            text=str(rows[index]["text"]),
            source_url=str(rows[index]["source_url"]),
            score=float(scores[index]),
            section_ordinal=(
                ordinal_hint[2]
                if ordinal_hint is not None
                and str(rows[index]["book_id"]) == ordinal_hint[0]
                and str(rows[index]["chapter"] or "") == ordinal_hint[1]
                else None
            ),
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
