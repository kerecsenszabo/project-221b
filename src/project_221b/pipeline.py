"""Single-pass retrieval, generation, verification and trace orchestration."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from .config import Settings, settings
from .generation import GenerationError, generate_answer
from .models import AskRequest, AskResponse, PassageEvidence, Trace
from .retrieval import retrieve_passages
from .tracing import record_trace
from .verification import VerificationError, VerifiedAnswer, verify_answer

RETRIEVAL_LIMIT = 5
RETRIEVAL_METHOD = "dense_bm25_rrf_with_exact_hints"
INSUFFICIENT_ANSWER = (
    "I could not find enough verified evidence in the corpus to answer that "
    "question."
)

Retriever = Callable[..., list[PassageEvidence]]
Generator = Callable[[str, Sequence[PassageEvidence]], str]
TraceWriter = Callable[[dict[str, Any]], None]


def _elapsed_ms(started: float) -> int:
    return max(0, round((time.perf_counter() - started) * 1000))


def _generate_and_verify(
    question: str,
    passages: Sequence[PassageEvidence],
    generate: Generator,
) -> tuple[VerifiedAnswer | None, GenerationError | VerificationError | None]:
    try:
        raw_answer = generate(question, passages)
        return verify_answer(raw_answer, passages), None
    except (GenerationError, VerificationError) as exc:
        return None, exc


def _refusal(
    *,
    request_id: str,
    answer: str,
    limitation: str,
    runtime: Settings,
    retrieved_ids: Sequence[str] = (),
    llm_used: bool = False,
    fallback_used: bool = False,
    verification: str = "skipped",
    model: str | None = None,
    latency_ms: int,
) -> AskResponse:
    trace = Trace(
        request_id=request_id,
        model=model or runtime.generation_model,
        embedding_model=runtime.embedding_model,
        llm_used=llm_used,
        fallback_used=fallback_used,
        retrieval_method=RETRIEVAL_METHOD,
        retrieved_passages=list(retrieved_ids),
        cited_passages=[],
        verification=verification,
        max_tool_steps=runtime.max_tool_steps,
        latency_ms=latency_ms,
    )
    return AskResponse(
        request_id=request_id,
        status="insufficient_evidence",
        answer=answer,
        evidence=[],
        limitations=[limitation],
        trace=trace,
    )


def _persist_trace(
    response: AskResponse,
    *,
    question: str,
    conversation_id: str,
    trace_writer: TraceWriter,
) -> None:
    payload = response.model_dump(mode="json")
    payload["question"] = question
    payload["conversation_id"] = conversation_id
    trace_writer(payload)


def answer_question(
    question: str,
    conversation_id: str = "demo",
    *,
    retrieve: Retriever | None = None,
    generate: Generator | None = None,
    trace_writer: TraceWriter | None = None,
    runtime: Settings | None = None,
) -> AskResponse:
    """Answer one question through the complete cited-answer pipeline."""
    started = time.perf_counter()
    request_id = uuid4().hex
    runtime = runtime or settings
    retrieve = retrieve or retrieve_passages
    generate = generate or generate_answer
    trace_writer = trace_writer or record_trace

    try:
        request = AskRequest(question=question, conversation_id=conversation_id)
    except ValidationError:
        response = _refusal(
            request_id=request_id,
            answer=INSUFFICIENT_ANSWER,
            limitation="The question must contain between 3 and 2000 characters.",
            runtime=runtime,
            latency_ms=_elapsed_ms(started),
        )
        _persist_trace(
            response,
            question=str(question),
            conversation_id=str(conversation_id),
            trace_writer=trace_writer,
        )
        return response

    retrieved = list(retrieve(request.question, top_k=RETRIEVAL_LIMIT))
    retrieved_ids = [passage.passage_id for passage in retrieved]

    if not retrieved:
        response = _refusal(
            request_id=request_id,
            answer=INSUFFICIENT_ANSWER,
            limitation="Retrieval returned no passages from the fixed corpus.",
            runtime=runtime,
            latency_ms=_elapsed_ms(started),
        )
        _persist_trace(
            response,
            question=request.question,
            conversation_id=request.conversation_id,
            trace_writer=trace_writer,
        )
        return response

    if not runtime.use_llm:
        response = _refusal(
            request_id=request_id,
            answer=INSUFFICIENT_ANSWER,
            limitation=(
                "Language generation is disabled, and no approved fallback answer "
                "path is available."
            ),
            runtime=runtime,
            retrieved_ids=retrieved_ids,
            latency_ms=_elapsed_ms(started),
        )
        _persist_trace(
            response,
            question=request.question,
            conversation_id=request.conversation_id,
            trace_writer=trace_writer,
        )
        return response

    verified, generation_error = _generate_and_verify(
        request.question, retrieved, generate
    )

    if generation_error is not None:
        is_verification_error = isinstance(generation_error, VerificationError)
        response = _refusal(
            request_id=request_id,
            answer=INSUFFICIENT_ANSWER,
            limitation=(
                f"Answer verification failed: {generation_error}. "
                "The generated response was rejected."
                if is_verification_error
                else f"Generation failed: {generation_error}"
            ),
            runtime=runtime,
            retrieved_ids=retrieved_ids,
            llm_used=True,
            verification="failed" if is_verification_error else "skipped",
            latency_ms=_elapsed_ms(started),
        )
        _persist_trace(
            response,
            question=request.question,
            conversation_id=request.conversation_id,
            trace_writer=trace_writer,
        )
        return response

    assert verified is not None

    cited_ids = [passage.passage_id for passage in verified.evidence]
    if verified.insufficient_evidence:
        limitation = verified.missing_information or (
            "The supplied passages do not support a reliable answer."
        )
        response = _refusal(
            request_id=request_id,
            answer=verified.answer or INSUFFICIENT_ANSWER,
            limitation=limitation,
            runtime=runtime,
            retrieved_ids=retrieved_ids,
            llm_used=True,
            verification="passed",
            latency_ms=_elapsed_ms(started),
        )
        _persist_trace(
            response,
            question=request.question,
            conversation_id=request.conversation_id,
            trace_writer=trace_writer,
        )
        return response

    limitations: list[str] = []
    if verified.missing_information:
        limitations.append(verified.missing_information)
    source_types = {
        "biography" if passage.book_id == "memories-and-adventures" else "fiction"
        for passage in verified.evidence
    }
    if source_types == {"biography", "fiction"}:
        limitations.append(
            "The evidence includes both Sherlock Holmes fiction and Doyle's "
            "autobiography; the two source types are kept distinct."
        )

    trace = Trace(
        request_id=request_id,
        model=runtime.generation_model,
        embedding_model=runtime.embedding_model,
        llm_used=True,
        fallback_used=False,
        retrieval_method=RETRIEVAL_METHOD,
        retrieved_passages=retrieved_ids,
        cited_passages=cited_ids,
        verification="passed",
        max_tool_steps=runtime.max_tool_steps,
        latency_ms=_elapsed_ms(started),
    )
    response = AskResponse(
        request_id=request_id,
        status="answered",
        answer=verified.answer,
        evidence=list(verified.evidence),
        limitations=limitations,
        trace=trace,
    )
    _persist_trace(
        response,
        question=request.question,
        conversation_id=request.conversation_id,
        trace_writer=trace_writer,
    )
    return response
