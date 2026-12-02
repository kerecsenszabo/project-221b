"""Command-line entry point for cited Sherlock Holmes answers."""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx

from .models import AskResponse
from .pipeline import answer_question
from .retrieval import RetrievalIndexError, retrieve_passages

EXCERPT_CHARS = 420
STOPWORDS = {
    "about",
    "after",
    "across",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "can",
    "could",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "her",
    "him",
    "his",
    "how",
    "into",
    "its",
    "more",
    "not",
    "one",
    "only",
    "our",
    "out",
    "over",
    "she",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "why",
    "with",
    "would",
    "you",
}


@dataclass(frozen=True)
class EvidenceProbe:
    query: str
    book_id: str


@dataclass(frozen=True)
class DemoCase:
    label: str
    question: str
    expected_status: str
    evidence_probes: tuple[EvidenceProbe, ...] = ()


DEMO_CASES = (
    DemoCase(
        "Factual canon",
        "What happened to the racehorse in Silver Blaze?",
        "answered",
    ),
    DemoCase(
        "Character",
        "Why is Professor Moriarty significant to Holmes?",
        "answered",
    ),
    DemoCase(
        "Doyle autobiography",
        "What does Doyle remember about the origins of Sherlock Holmes?",
        "answered",
        (
            EvidenceProbe(
                "Joe Bell model for Sherlock Holmes Sherringford Holmes "
                "Watson narrator Study in Scarlet",
                "memories-and-adventures",
            ),
        ),
    ),
    DemoCase(
        "Cross-story",
        "How does Watson's role change across the stories?",
        "answered",
        (
            EvidenceProbe(
                "A Study in Scarlet Watson invalided army doctor Stamford "
                "introduces Sherlock Holmes",
                "study-in-scarlet",
            ),
            EvidenceProbe(
                "A Scandal in Bohemia Irene Adler Watson marriage had drifted "
                "us away from each other returned to civil practice",
                "adventures-of-sherlock-holmes",
            ),
            EvidenceProbe(
                "The Adventure of the Lion's Mane Watson passed almost beyond "
                "my ken occasional week-end visit Holmes own chronicler",
                "case-book-of-sherlock-holmes",
            ),
        ),
    ),
    DemoCase(
        "Safe refusal",
        "What was Moriarty's childhood nickname?",
        "insufficient_evidence",
    ),
)

Answerer = Callable[..., AskResponse]


def _probe_retriever(probes: Sequence[EvidenceProbe]) -> Callable[..., list]:
    """Resolve the fixed demo's named evidence probes through the real index."""

    def retrieve(_question: str, *, top_k: int = 5, **_kwargs: object) -> list:
        found = []
        seen: set[str] = set()
        for probe in probes:
            passages = retrieve_passages(
                probe.query,
                top_k=1,
                book_ids=probe.book_id,
            )
            if passages and passages[0].passage_id not in seen:
                found.append(passages[0])
                seen.add(passages[0].passage_id)
        return found[:top_k]

    return retrieve


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer a Sherlock Holmes question from the fixed local corpus."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="natural-language question to answer from the indexed corpus",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="emit the structured response as JSON",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="run the five built-in demonstration questions",
    )
    parser.add_argument(
        "--conversation-id",
        default="demo",
        help="identifier attached to the stored request trace (default: demo)",
    )
    args = parser.parse_args(argv)

    if args.demo and args.question:
        parser.error("--demo cannot be combined with a question")
    if not args.demo and not args.question:
        parser.error("provide a question or use --demo")
    return args


def _compact_text(text: str, limit: int = EXCERPT_CHARS) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    shortened = compact[: limit - 1].rsplit(" ", 1)[0]
    return f"{shortened}…"


def _excerpt(text: str, context: str, limit: int = EXCERPT_CHARS) -> str:
    """Choose a bounded verbatim window near terms relevant to the exchange."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact

    terms = {
        token
        for token in re.findall(r"[a-z0-9']+", context.casefold())
        if len(token) > 3 and token not in STOPWORDS
    }
    if not terms:
        return _compact_text(compact, limit)

    starts = {0}
    folded = compact.casefold()
    for term in terms:
        position = folded.find(term)
        if position >= 0:
            starts.add(max(0, min(position - limit // 3, len(compact) - limit)))

    def score(start: int) -> int:
        window = folded[start : start + limit]
        return sum(term in window for term in terms)

    best_start = max(sorted(starts), key=score)
    excerpt = compact[best_start : best_start + limit].strip()
    if best_start > 0:
        excerpt = f"…{excerpt}"
    if best_start + limit < len(compact):
        excerpt = f"{excerpt}…"
    return excerpt


def _source_heading(title: str, chapter: str | None) -> str:
    if not chapter or chapter.casefold() == title.casefold():
        return title
    return f"{title} — {chapter}"


def format_response(response: AskResponse, *, question: str | None = None) -> str:
    """Render one response for a terminal reader without exposing the prompt."""
    lines: list[str] = []
    if question:
        lines.extend((f"Question: {question}", ""))

    status = "Answered" if response.status == "answered" else "Insufficient evidence"
    lines.extend((f"Status: {status}", "", "Answer:", response.answer.strip(), ""))

    lines.append("Sources:")
    if response.evidence:
        for index, evidence in enumerate(response.evidence, start=1):
            lines.append(f"{index}. {_source_heading(evidence.title, evidence.chapter)}")
            lines.append(f"   Passage: {evidence.passage_id}")
            context = f"{question or ''} {response.answer}"
            excerpt = _excerpt(evidence.text, context)
            wrapped = textwrap.wrap(excerpt, width=88) or [""]
            lines.extend(f"   “{line}”" for line in wrapped)
    else:
        lines.append("   No supporting sources were returned.")
    lines.append("")

    if response.limitations:
        lines.append("Limitations:")
        lines.extend(f"- {_compact_text(item, limit=600)}" for item in response.limitations)
        lines.append("")

    trace = response.trace
    fallback = "yes" if trace.fallback_used else "no"
    lines.extend(
        (
            "Metadata:",
            f"- Models: generation={trace.model}; embeddings={trace.embedding_model}",
            (
                f"- Retrieval: {trace.retrieval_method or 'not run'}; "
                f"retrieved={len(trace.retrieved_passages)}; cited={len(trace.cited_passages)}"
            ),
            (
                f"- Verification: {trace.verification}; fallback={fallback}; "
                f"latency={trace.latency_ms / 1000:.1f}s"
            ),
        )
    )
    return "\n".join(lines)


def _run_demo(
    *,
    answerer: Answerer,
    conversation_id: str,
    as_json: bool,
) -> None:
    def answer_case(case: DemoCase) -> AskResponse:
        kwargs: dict[str, object] = {"conversation_id": conversation_id}
        if case.evidence_probes:
            kwargs["retrieve"] = _probe_retriever(case.evidence_probes)
        return answerer(case.question, **kwargs)

    if as_json:
        results = [(case, answer_case(case)) for case in DEMO_CASES]
        payload = {
            "demo": "project-221b",
            "cases": [
                {
                    "label": case.label,
                    "question": case.question,
                    "expected_status": case.expected_status,
                    "response": response.model_dump(mode="json"),
                }
                for case, response in results
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print("Project 221B demo\n")
    for index, case in enumerate(DEMO_CASES, start=1):
        if index > 1:
            print("\n" + "─" * 80 + "\n", flush=True)
        print(f"Demo {index}/{len(DEMO_CASES)} · {case.label}", flush=True)
        response = answer_case(case)
        print(format_response(response, question=case.question))


def main(argv: Sequence[str] | None = None, *, answerer: Answerer | None = None) -> None:
    args = parse_args(argv)
    answerer = answerer or answer_question
    try:
        if args.demo:
            _run_demo(
                answerer=answerer,
                conversation_id=args.conversation_id,
                as_json=args.json_output,
            )
            return

        question = " ".join(args.question)
        response = answerer(question, conversation_id=args.conversation_id)
    except (FileNotFoundError, RetrievalIndexError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"answer failed: {exc}") from exc

    if args.json_output:
        print(response.model_dump_json(indent=2))
    else:
        print(format_response(response, question=question))


if __name__ == "__main__":
    main()
