from pathlib import Path

import pytest

from project_221b.config import settings
from project_221b.evaluation import (
    BenchmarkCase,
    BenchmarkEvidence,
    BenchmarkValidationError,
    evaluate_case,
    load_benchmark,
    validate_benchmark,
)
from project_221b.models import AskResponse, PassageEvidence, Trace


def _passage() -> PassageEvidence:
    return PassageEvidence(
        passage_id="study-in-scarlet:001:0005",
        book_id="study-in-scarlet",
        title="A Study in Scarlet",
        chapter="Chapter I",
        text="I was duly attached as Assistant Surgeon in the army.",
        source_url="https://example.test/study-in-scarlet",
    )


def _response(*, status: str = "answered") -> AskResponse:
    passage = _passage()
    return AskResponse(
        request_id="request-1",
        status=status,
        answer="Watson was an army assistant surgeon.",
        evidence=[passage] if status == "answered" else [],
        limitations=[],
        trace=Trace(
            request_id="request-1",
            model="granite4.2:3b",
            embedding_model="nomic-embed-text",
            llm_used=True,
            fallback_used=status != "answered",
            retrieval_method="dense_cosine_similarity_top_5",
            retrieved_passages=[passage.passage_id],
            cited_passages=[passage.passage_id] if status == "answered" else [],
            verification="passed" if status == "answered" else "failed",
            max_tool_steps=4,
            latency_ms=100,
        ),
    )


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        id="case-1",
        category="case_plot_clue",
        question="How did Watson enter army service?",
        expected_status="answerable",
        expected_claims=["Watson was attached as an army Assistant Surgeon."],
        gold_evidence=[
            BenchmarkEvidence(
                work_id="study-in-scarlet",
                location="Part I, Chapter I",
                quote="I was duly attached as Assistant Surgeon",
            )
        ],
        rationale="The passage states his appointment directly.",
    )


def test_repository_benchmark_passes_source_validation() -> None:
    root = Path(__file__).resolve().parents[1]
    benchmark = load_benchmark(root / "evals" / "benchmark.json")

    validate_benchmark(
        benchmark,
        manifest_path=settings.corpus_manifest_path,
        books_dir=settings.books_dir,
    )


def test_benchmark_validation_rejects_a_non_exact_quote() -> None:
    root = Path(__file__).resolve().parents[1]
    benchmark = load_benchmark(root / "evals" / "benchmark.json")
    benchmark.cases[0].gold_evidence[0].quote = "This quotation is not in the source."

    with pytest.raises(BenchmarkValidationError, match="not exact"):
        validate_benchmark(
            benchmark,
            manifest_path=settings.corpus_manifest_path,
            books_dir=settings.books_dir,
        )


def test_evaluate_case_reports_cited_gold_evidence() -> None:
    passage = _passage()

    result = evaluate_case(_case(), _response(), {passage.passage_id: passage})

    assert result["status_match"] is True
    assert result["retrieval_gold_match"] is True
    assert result["citation_gold_match"] is True
    assert result["failure_type"] == "none"
