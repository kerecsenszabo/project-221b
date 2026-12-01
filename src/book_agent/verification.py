"""Deterministic validation of generated answers and their citations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from .models import GeneratedAnswer, PassageEvidence

MAX_CITATIONS = 3


class VerificationError(ValueError):
    """Raised when a generated answer violates the citation contract."""


@dataclass(frozen=True)
class VerifiedAnswer:
    """A parsed answer with application-resolved supporting evidence."""

    answer: str
    evidence: tuple[PassageEvidence, ...]
    insufficient_evidence: bool
    missing_information: str


def _parse_generated_answer(raw_output: str) -> GeneratedAnswer:
    try:
        return GeneratedAnswer.model_validate_json(raw_output)
    except (ValidationError, ValueError) as exc:
        raise VerificationError("The model response is not valid answer JSON") from exc


def verify_answer(
    raw_output: str, retrieved_passages: Sequence[PassageEvidence]
) -> VerifiedAnswer:
    """Parse and validate one generated answer against the retrieved evidence."""
    generated = _parse_generated_answer(raw_output)
    by_id = {passage.passage_id: passage for passage in retrieved_passages}

    if len(generated.passage_ids) != len(set(generated.passage_ids)):
        raise VerificationError("The model response contains duplicate passage IDs")

    unknown_ids = [item for item in generated.passage_ids if item not in by_id]
    if unknown_ids:
        raise VerificationError(
            "The model response cites passage IDs that were not retrieved: "
            + ", ".join(unknown_ids)
        )

    if generated.insufficient_evidence:
        if generated.passage_ids:
            raise VerificationError(
                "An insufficient-evidence response cannot cite supporting passages"
            )
        return VerifiedAnswer(
            answer=generated.answer,
            evidence=(),
            insufficient_evidence=True,
            missing_information=generated.missing_information,
        )

    if not generated.answer:
        raise VerificationError("An answered response must contain a non-empty answer")
    if not generated.passage_ids:
        raise VerificationError("An answered response must cite at least one passage")
    if len(generated.passage_ids) > MAX_CITATIONS:
        raise VerificationError(
            f"An answered response may cite at most {MAX_CITATIONS} passages"
        )

    return VerifiedAnswer(
        answer=generated.answer,
        evidence=tuple(by_id[item] for item in generated.passage_ids),
        insufficient_evidence=False,
        missing_information=generated.missing_information,
    )
