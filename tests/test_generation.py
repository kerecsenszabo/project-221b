import json
from types import SimpleNamespace

import httpx
import pytest

from project_221b import generation
from project_221b.generation import (
    GenerationError,
    _answer_candidates,
    _candidate_retry_needed,
    build_generation_prompt,
    generate_answer,
)
from project_221b.models import PassageEvidence
from project_221b.ollama import benchmark_models


def _passage() -> PassageEvidence:
    return PassageEvidence(
        passage_id="study-in-scarlet:001:0001",
        book_id="study-in-scarlet",
        title="A Study in Scarlet",
        chapter="Chapter I",
        text="Dr. Watson narrates the story.",
        source_url="https://example.test/study-in-scarlet",
    )


def _response(payload: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: payload,
    )


def test_generation_uses_five_minute_default_keep_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def post(url: str, **kwargs: object) -> SimpleNamespace:
        calls.append({"url": url, **kwargs})
        return _response({"response": "{\"answer\": \"Watson narrates.\"}"})

    monkeypatch.setattr(generation.httpx, "post", post)
    result = generate_answer("Who narrates?", [_passage()], model="test-model")

    assert result == "{\"answer\": \"Watson narrates.\"}"
    assert len(calls) == 1
    generation_request = calls[0]["json"]
    assert isinstance(generation_request, dict)
    assert generation_request["model"] == "test-model"
    assert generation_request["format"] == "json"
    assert generation_request["think"] is False
    assert generation_request["keep_alive"] == 300


def test_benchmark_scope_keeps_generation_model_until_scope_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def post(url: str, **kwargs: object) -> SimpleNamespace:
        calls.append({"url": url, **kwargs})
        request = kwargs["json"]
        assert isinstance(request, dict)
        if request["prompt"]:
            return _response({"response": "{\"answer\": \"Watson narrates.\"}"})
        return _response({})

    monkeypatch.setattr(generation.httpx, "post", post)
    monkeypatch.setattr(
        "project_221b.ollama.settings",
        SimpleNamespace(
            ollama_base_url="http://ollama.test",
            embedding_model="test-embed",
            generation_model="test-model",
        ),
    )

    with benchmark_models():
        generate_answer("Who narrates?", [_passage()], model="test-model")
        assert len(calls) == 1
        request = calls[0]["json"]
        assert isinstance(request, dict)
        assert request["keep_alive"] == 300

    unload_requests = [call["json"] for call in calls[1:]]
    assert all(isinstance(request, dict) for request in unload_requests)
    assert [request["model"] for request in unload_requests] == [
        "test-embed",
        "test-model",
    ]


def test_generation_failure_does_not_issue_extra_unload_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def post(url: str, **kwargs: object) -> SimpleNamespace:
        request = kwargs["json"]
        assert isinstance(request, dict)
        calls.append({"url": url, **kwargs})
        raise httpx.ConnectError("Ollama is unavailable")

    monkeypatch.setattr(generation.httpx, "post", post)

    with pytest.raises(GenerationError, match="Ollama is unavailable"):
        generate_answer("Who narrates?", [_passage()], model="test-model")

    assert len(calls) == 1
    request = calls[0]["json"]
    assert isinstance(request, dict)
    assert request["keep_alive"] == 300


def test_direct_answer_candidates_extract_corpus_values() -> None:
    passage = _passage().model_copy(
        update={
            "chapter": "The Yellow Face",
            "section_ordinal": 2,
            "text": (
                "At this moment I could hear Mrs. Hudson, our landlady. "
                "The label showed the initials K. K. K."
            ),
        }
    )

    ordinal = _answer_candidates(
        "Which story is listed as Adventure II?", passage
    )
    role = _answer_candidates("What does Watson call Mrs. Hudson?", passage)
    initials = _answer_candidates("Which initials appeared?", passage)

    assert "Adventure II: The Yellow Face" in ordinal
    assert "our landlady" in role
    assert "K. K. K." in initials


def test_generation_prompt_deduplicates_identical_direct_candidates() -> None:
    first = _passage().model_copy(
        update={
            "passage_id": "sign-of-the-four:008:0001",
            "book_id": "sign-of-the-four",
            "title": "The Sign of the Four",
            "text": 'Holmes said, "They have taken to a boat here."',
        }
    )
    second = first.model_copy(update={"passage_id": "sign-of-the-four:008:0002"})

    prompt = build_generation_prompt("Where did they take a boat?", [first, second])
    _, context_text = prompt.split("\n\n", 1)
    context = json.loads(context_text)

    assert context["direct_answer_candidates"] == [
        {
            "passage_id": first.passage_id,
            "value": "They have taken to a boat here.",
        }
    ]


def test_candidate_retry_triggers_when_answer_omits_candidate() -> None:
    raw = '{"answer":"Found in the street.","passage_ids":["p1"],"insufficient_evidence":false,"missing_information":""}'

    assert _candidate_retry_needed(raw, [("p1", "the stone came from the goose")])
