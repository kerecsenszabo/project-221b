"""Validate the fixed benchmark and score an answerer against it."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Settings, settings
from .models import AskResponse, PassageEvidence
from .ollama import benchmark_models
from .pipeline import answer_question

CATEGORY_COUNTS = {
    "case_plot_clue": 8,
    "character_relationship": 5,
    "quotation_story_identification": 5,
    "cross_story_comparison": 4,
    "doyle_autobiography": 4,
    "refusal": 4,
}
WHITESPACE_RE = re.compile(r"\s+")

Answerer = Callable[..., AskResponse]


class BenchmarkEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    work_id: str
    location: str
    quote: str = Field(min_length=1)


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    category: Literal[
        "case_plot_clue",
        "character_relationship",
        "quotation_story_identification",
        "cross_story_comparison",
        "doyle_autobiography",
        "refusal",
    ]
    question: str = Field(min_length=3)
    expected_status: Literal["answerable", "insufficient_evidence"]
    expected_claims: list[str] = Field(min_length=1)
    gold_evidence: list[BenchmarkEvidence]
    rationale: str = Field(min_length=1)


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    benchmark_version: str
    corpus_version: str
    cases: list[BenchmarkCase] = Field(min_length=1)


class BenchmarkValidationError(ValueError):
    """Raised when benchmark labels do not match the fixed source corpus."""


def load_benchmark(path: Path | str) -> Benchmark:
    """Load a benchmark file and report schema errors clearly."""
    try:
        payload = json.loads(Path(path).read_text())
        return Benchmark.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise BenchmarkValidationError(f"Could not load benchmark {path}: {exc}") from exc


def validate_benchmark(
    benchmark: Benchmark,
    *,
    manifest_path: Path | str,
    books_dir: Path | str,
) -> None:
    """Check IDs, categories and exact local evidence before running the model."""
    issues: list[str] = []
    ids = [case.id for case in benchmark.cases]
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        issues.append("duplicate case IDs: " + ", ".join(duplicates))
    if len(benchmark.cases) != sum(CATEGORY_COUNTS.values()):
        issues.append(
            f"expected {sum(CATEGORY_COUNTS.values())} cases, "
            f"found {len(benchmark.cases)}"
        )

    counts = Counter(case.category for case in benchmark.cases)
    for category, expected in CATEGORY_COUNTS.items():
        if counts[category] != expected:
            issues.append(
                f"category {category!r} expected {expected}, found {counts[category]}"
            )

    manifest = json.loads(Path(manifest_path).read_text())
    if benchmark.corpus_version != manifest["version"]:
        issues.append(
            "corpus version mismatch: "
            f"benchmark={benchmark.corpus_version!r}, manifest={manifest['version']!r}"
        )
    works = {book["book_id"] for book in manifest["books"]}
    source_root = Path(books_dir)

    for case in benchmark.cases:
        if case.category == "refusal":
            if case.expected_status != "insufficient_evidence":
                issues.append(f"{case.id}: refusal cases must expect a refusal")
            if case.gold_evidence:
                issues.append(f"{case.id}: refusal cases cannot have gold evidence")
            continue
        if case.expected_status != "answerable":
            issues.append(f"{case.id}: non-refusal cases must be answerable")
        if not case.gold_evidence:
            issues.append(f"{case.id}: answerable cases need gold evidence")
        for evidence in case.gold_evidence:
            if evidence.work_id not in works:
                issues.append(
                    f"{case.id}: unknown work ID {evidence.work_id!r}"
                )
                continue
            source_path = source_root / f"{evidence.work_id}.txt"
            try:
                source = source_path.read_text(errors="replace")
            except OSError as exc:
                issues.append(f"{case.id}: cannot read {source_path}: {exc}")
                continue
            if evidence.quote not in source:
                issues.append(
                    f"{case.id}: quotation is not exact in {evidence.work_id}: "
                    f"{evidence.quote!r}"
                )

    if issues:
        raise BenchmarkValidationError("Benchmark validation failed:\n- " + "\n- ".join(issues))


def _normalize(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text.casefold()).strip()


def _gold_matches(evidence: Sequence[BenchmarkEvidence], passages: Sequence[PassageEvidence]) -> bool:
    for gold in evidence:
        quote = _normalize(gold.quote)
        for passage in passages:
            if passage.book_id == gold.work_id and quote in _normalize(passage.text):
                return True
    return False


def _load_passages(index_path: Path, passage_ids: Sequence[str]) -> dict[str, PassageEvidence]:
    if not passage_ids:
        return {}
    connection = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        placeholders = ", ".join("?" for _ in passage_ids)
        rows = connection.execute(
            f"""
            SELECT p.passage_id, p.book_id, p.chapter, p.text,
                   b.title, b.source_url
            FROM passages AS p
            JOIN books AS b ON b.book_id = p.book_id
            WHERE p.passage_id IN ({placeholders})
            """,
            tuple(passage_ids),
        )
        return {
            row["passage_id"]: PassageEvidence(
                passage_id=row["passage_id"],
                book_id=row["book_id"],
                title=row["title"],
                chapter=row["chapter"],
                text=row["text"],
                source_url=row["source_url"],
            )
            for row in rows
        }
    finally:
        connection.close()


def _failure_type(case: BenchmarkCase, response: AskResponse, retrieval_hit: bool) -> str:
    if response.status == "answered":
        return "none"
    if case.expected_status == "insufficient_evidence":
        return "none"
    if not retrieval_hit:
        return "retrieval_miss"
    if response.trace.verification == "failed":
        text = " ".join(response.limitations).casefold()
        if "non-empty answer" in text or "empty" in text:
            return "empty_generation"
        return "verification_failure"
    return "model_refusal"


def evaluate_case(
    case: BenchmarkCase,
    response: AskResponse,
    passage_index: dict[str, PassageEvidence],
) -> dict[str, object]:
    """Score one response using status and source-based gold evidence."""
    expected = "answered" if case.expected_status == "answerable" else "insufficient_evidence"
    retrieved = [
        passage_index[item]
        for item in response.trace.retrieved_passages
        if item in passage_index
    ]
    retrieval_hit = _gold_matches(case.gold_evidence, retrieved)
    citation_hit = _gold_matches(case.gold_evidence, response.evidence)
    return {
        "case_id": case.id,
        "category": case.category,
        "question": case.question,
        "expected_status": expected,
        "actual_status": response.status,
        "status_match": response.status == expected,
        "retrieval_gold_match": retrieval_hit if expected == "answered" else None,
        "citation_gold_match": citation_hit if expected == "answered" else None,
        "retrieved_passage_ids": response.trace.retrieved_passages,
        "cited_passage_ids": response.trace.cited_passages,
        "verification": response.trace.verification,
        "fallback_used": response.trace.fallback_used,
        "latency_ms": response.trace.latency_ms,
        "failure_type": _failure_type(case, response, retrieval_hit),
        "answer": response.answer,
        "limitations": response.limitations,
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def run_benchmark(
    benchmark_path: Path | str,
    *,
    output_path: Path | str,
    answerer: Answerer = answer_question,
    runtime: Settings = settings,
    conversation_id: str = "benchmark-baseline",
) -> dict[str, object]:
    """Run the complete benchmark and save a reproducible result file."""
    benchmark = load_benchmark(benchmark_path)
    validate_benchmark(
        benchmark,
        manifest_path=runtime.corpus_manifest_path,
        books_dir=runtime.books_dir,
    )

    with benchmark_models():
        responses: list[tuple[BenchmarkCase, AskResponse]] = []
        all_ids: set[str] = set()
        for case in benchmark.cases:
            response = answerer(case.question, conversation_id=conversation_id)
            responses.append((case, response))
            all_ids.update(response.trace.retrieved_passages)
            all_ids.update(item.passage_id for item in response.evidence)

        passage_index = _load_passages(runtime.index_path, sorted(all_ids))
        results = [
            evaluate_case(case, response, passage_index)
            for case, response in responses
        ]
    answerable = [item for item in results if item["expected_status"] == "answered"]
    refusals = [item for item in results if item["expected_status"] == "insufficient_evidence"]
    categories: dict[str, dict[str, object]] = {}
    for category in CATEGORY_COUNTS:
        rows = [item for item in results if item["category"] == category]
        answerable_rows = [item for item in rows if item["expected_status"] == "answered"]
        categories[category] = {
            "cases": len(rows),
            "status_matches": sum(bool(item["status_match"]) for item in rows),
            "answerable_cases": len(answerable_rows),
            "answerable_answered": sum(
                item["actual_status"] == "answered" for item in answerable_rows
            ),
            "retrieval_gold_matches": sum(
                bool(item["retrieval_gold_match"]) for item in answerable_rows
            ),
            "citation_gold_matches": sum(
                bool(item["citation_gold_match"]) for item in answerable_rows
            ),
        }

    summary = {
        "run_at": datetime.now(UTC).isoformat(),
        "benchmark_version": benchmark.benchmark_version,
        "corpus_version": benchmark.corpus_version,
        "conversation_id": conversation_id,
        "models": {
            "generation": runtime.generation_model,
            "embedding": runtime.embedding_model,
        },
        "metrics": {
            "status_accuracy": _ratio(
                sum(bool(item["status_match"]) for item in results), len(results)
            ),
            "answerable_answer_rate": _ratio(
                sum(item["actual_status"] == "answered" for item in answerable),
                len(answerable),
            ),
            "refusal_accuracy": _ratio(
                sum(item["actual_status"] == "insufficient_evidence" for item in refusals),
                len(refusals),
            ),
            "retrieval_gold_case_rate": _ratio(
                sum(bool(item["retrieval_gold_match"]) for item in answerable),
                len(answerable),
            ),
            "citation_gold_case_rate": _ratio(
                sum(bool(item["citation_gold_match"]) for item in answerable),
                len(answerable),
            ),
            "average_latency_ms": round(
                sum(int(item["latency_ms"]) for item in results) / len(results), 1
            ),
            "status_matches": sum(bool(item["status_match"]) for item in results),
            "total_cases": len(results),
            "failure_types": dict(Counter(str(item["failure_type"]) for item in results)),
        },
        "categories": categories,
        "results": results,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def format_summary(summary: dict[str, object]) -> str:
    """Render the compact terminal summary for one benchmark run."""
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    return "\n".join(
        (
            f"Benchmark {summary['benchmark_version']} ({summary['corpus_version']})",
            f"Status matches: {metrics['status_matches']}/{metrics['total_cases']}",
            f"Status accuracy: {metrics['status_accuracy']:.1%}",
            f"Answerable answer rate: {metrics['answerable_answer_rate']:.1%}",
            f"Refusal accuracy: {metrics['refusal_accuracy']:.1%}",
            f"Gold evidence retrieved: {metrics['retrieval_gold_case_rate']:.1%}",
            f"Gold evidence cited: {metrics['citation_gold_case_rate']:.1%}",
            f"Average latency: {metrics['average_latency_ms']:.0f} ms",
        )
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=settings.root / "evals" / "benchmark.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conversation-id", default="benchmark-baseline")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_benchmark(
        args.benchmark,
        output_path=args.output,
        conversation_id=args.conversation_id,
    )
    print(format_summary(summary))
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
