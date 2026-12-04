import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from project_221b import tracing
from project_221b.models import PassageEvidence
from project_221b.pipeline import INSUFFICIENT_ANSWER, answer_question


def _passage(index: int, *, book_id: str = "study-in-scarlet") -> PassageEvidence:
    return PassageEvidence(
        passage_id=f"{book_id}:001:{index:04d}",
        book_id=book_id,
        title=(
            "Memories and Adventures"
            if book_id == "memories-and-adventures"
            else "A Study in Scarlet"
        ),
        chapter="Chapter I",
        text=f"Supporting passage {index}.",
        source_url=f"https://example.test/{book_id}",
        score=1.0 - index / 10,
    )


def _generated(
    answer: str,
    passage_ids: list[str],
    *,
    insufficient: bool = False,
    missing_information: str = "",
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "passage_ids": passage_ids,
            "insufficient_evidence": insufficient,
            "missing_information": missing_information,
        }
    )


def test_successful_answer_returns_only_cited_evidence_and_records_trace() -> None:
    passages = [_passage(index) for index in range(1, 6)]
    traces: list[dict[str, object]] = []
    retrieval_top_k: list[int] = []

    def retrieve(_: str, *, top_k: int) -> list[PassageEvidence]:
        retrieval_top_k.append(top_k)
        return passages

    response = answer_question(
        "Who narrates the story?",
        retrieve=retrieve,
        generate=lambda *_: _generated(
            "Dr. Watson narrates the passage.", [passages[1].passage_id, passages[0].passage_id]
        ),
        trace_writer=traces.append,
    )

    assert retrieval_top_k == [5]
    assert response.status == "answered"
    assert [item.passage_id for item in response.evidence] == [
        passages[1].passage_id,
        passages[0].passage_id,
    ]
    assert response.trace.retrieved_passages == [item.passage_id for item in passages]
    assert response.trace.cited_passages == [item.passage_id for item in response.evidence]
    assert response.trace.verification == "passed"
    assert response.trace.llm_used is True
    assert response.trace.fallback_used is False
    assert traces[0]["question"] == "Who narrates the story?"


def test_missing_citations_trigger_controlled_refusal() -> None:
    passages = [_passage(1)]

    response = answer_question(
        "Who narrates the story?",
        retrieve=lambda *_args, **_kwargs: passages,
        generate=lambda *_: _generated("An uncited answer.", []),
        trace_writer=lambda _: None,
    )

    assert response.status == "insufficient_evidence"
    assert response.answer == INSUFFICIENT_ANSWER
    assert response.evidence == []
    assert response.trace.verification == "failed"
    assert response.trace.fallback_used is False
    assert "must cite" in response.limitations[0]


def test_invented_citation_id_triggers_controlled_refusal() -> None:
    passages = [_passage(1), _passage(2)]

    response = answer_question(
        "Who narrates the story?",
        retrieve=lambda *_args, **_kwargs: passages,
        generate=lambda *_: _generated("A fabricated citation.", ["made-up:999:0001"]),
        trace_writer=lambda _: None,
    )

    assert response.status == "insufficient_evidence"
    assert response.evidence == []
    assert response.trace.cited_passages == []
    assert response.trace.verification == "failed"
    assert "not retrieved" in response.limitations[0]


def test_empty_retrieval_refuses_without_calling_generation() -> None:
    generation_called = False

    def generate(*_args: object, **_kwargs: object) -> str:
        nonlocal generation_called
        generation_called = True
        return _generated("This should not run.", [])

    response = answer_question(
        "What happened in an unindexed story?",
        retrieve=lambda *_args, **_kwargs: [],
        generate=generate,
        trace_writer=lambda _: None,
    )

    assert generation_called is False
    assert response.status == "insufficient_evidence"
    assert response.trace.retrieved_passages == []
    assert response.trace.llm_used is False
    assert response.trace.verification == "skipped"
    assert "no passages" in response.limitations[0]


def test_malformed_json_triggers_controlled_refusal() -> None:
    response = answer_question(
        "Who narrates the story?",
        retrieve=lambda *_args, **_kwargs: [_passage(1)],
        generate=lambda *_: "This is not JSON.",
        trace_writer=lambda _: None,
    )

    assert response.status == "insufficient_evidence"
    assert response.trace.verification == "failed"
    assert "not valid answer JSON" in response.limitations[0]


def test_invalid_question_is_refused_before_retrieval() -> None:
    retrieval_called = False

    def retrieve(*_args: object, **_kwargs: object) -> list[PassageEvidence]:
        nonlocal retrieval_called
        retrieval_called = True
        return []

    response = answer_question(
        "  ",
        retrieve=retrieve,
        generate=lambda *_: _generated("This should not run.", []),
        trace_writer=lambda _: None,
    )

    assert retrieval_called is False
    assert response.status == "insufficient_evidence"
    assert response.trace.verification == "skipped"


def test_trace_store_records_required_operational_columns(
    tmp_path: Path, monkeypatch
) -> None:
    trace_path = tmp_path / "traces.sqlite3"
    monkeypatch.setattr(tracing, "settings", SimpleNamespace(trace_path=trace_path))
    payload = {
        "request_id": "request-1",
        "conversation_id": "demo",
        "question": "Who is Sherlock Holmes?",
        "status": "answered",
        "answer": "A consulting detective.",
        "trace": {
            "model": "granite4.2:3b",
            "embedding_model": "nomic-embed-text",
            "retrieved_passages": ["study-in-scarlet:001:0001"],
            "cited_passages": ["study-in-scarlet:001:0001"],
            "fallback_used": False,
            "verification": "passed",
            "latency_ms": 42,
        },
    }

    tracing.record_trace(payload)

    connection = sqlite3.connect(trace_path)
    connection.row_factory = sqlite3.Row
    row = connection.execute("SELECT * FROM agent_traces").fetchone()
    connection.close()
    assert row["model"] == "granite4.2:3b"
    assert row["embedding_model"] == "nomic-embed-text"
    assert json.loads(row["retrieved_passage_ids"]) == [
        "study-in-scarlet:001:0001"
    ]
    assert json.loads(row["cited_passage_ids"]) == ["study-in-scarlet:001:0001"]
    assert row["fallback_used"] == 0
    assert row["latency_ms"] == 42
