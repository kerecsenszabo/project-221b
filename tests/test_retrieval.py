import sqlite3
from pathlib import Path

import numpy as np
import pytest

from project_221b import retrieval


def _vector(*values: float) -> bytes:
    return np.asarray(values, dtype=np.float32).tobytes()


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    path = tmp_path / "passages.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE index_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE books (
            book_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            source_url TEXT NOT NULL
        );
        CREATE TABLE passages (
            passage_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            chapter TEXT NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            embedding_model TEXT NOT NULL
        );
        """
    )
    connection.executemany(
        "INSERT INTO books VALUES (?, ?, ?)",
        (
            ("memoir", "Memories and Adventures", "https://example.test/memoir"),
            ("fiction", "A Study in Scarlet", "https://example.test/fiction"),
        ),
    )
    connection.executemany(
        "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            (
                "fiction:001:0001",
                "fiction",
                "Chapter 1",
                "A tied fictional passage.",
                _vector(0.9, 0.1),
                2,
                "nomic-embed-text",
            ),
            (
                "fiction:001:0002",
                "fiction",
                "Chapter 1",
                "A lower-scoring fictional passage.",
                _vector(0.8, 0.2),
                2,
                "nomic-embed-text",
            ),
            (
                "memoir:001:0001",
                "memoir",
                "Memories and Adventures",
                "A tied autobiographical passage.",
                _vector(0.9, 0.1),
                2,
                "nomic-embed-text",
            ),
        ),
    )
    connection.commit()
    connection.close()
    return path


@pytest.fixture(autouse=True)
def query_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval, "embed_query", lambda _: np.array([1.0, 0.0]))


def test_retrieval_is_ranked_and_ties_are_stable(index_path: Path) -> None:
    results = retrieval.retrieve_passages(
        "Who appears in the story?", top_k=3, index_path=index_path
    )

    assert [result.passage_id for result in results] == [
        "fiction:001:0001",
        "memoir:001:0001",
        "fiction:001:0002",
    ]
    assert results[0].score > results[2].score
    assert results[0].source_url == "https://example.test/fiction"


def test_book_id_and_title_filters_work(index_path: Path) -> None:
    by_id = retrieval.retrieve_passages(
        "autobiography", book_ids="memoir", index_path=index_path
    )
    by_title = retrieval.retrieve_passages(
        "fiction", work_titles="a study in scarlet", index_path=index_path
    )

    assert [result.book_id for result in by_id] == ["memoir"]
    assert {result.book_id for result in by_title} == {"fiction"}


def test_exact_phrase_promotes_matching_passage(index_path: Path) -> None:
    results = retrieval.retrieve_passages(
        'Find “A lower-scoring fictional passage”.',
        top_k=1,
        index_path=index_path,
    )

    assert [result.passage_id for result in results] == ["fiction:001:0002"]


def test_named_work_hint_limits_results(index_path: Path) -> None:
    results = retrieval.retrieve_passages(
        "Who appears in A Study in Scarlet?",
        top_k=3,
        index_path=index_path,
    )

    assert {result.book_id for result in results} == {"fiction"}


def test_missing_index_fails_before_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_embedding(_: str) -> np.ndarray:
        raise AssertionError("embedding should not run for a missing index")

    monkeypatch.setattr(retrieval, "embed_query", unexpected_embedding)

    with pytest.raises(FileNotFoundError):
        retrieval.retrieve_passages("question", index_path=tmp_path / "missing.db")
