from types import SimpleNamespace

import httpx
import pytest

from project_221b import generation
from project_221b.generation import GenerationError, generate_answer
from project_221b.models import PassageEvidence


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


def test_generation_releases_model_after_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def post(url: str, **kwargs: object) -> SimpleNamespace:
        calls.append({"url": url, **kwargs})
        return _response({"response": "{\"answer\": \"Watson narrates.\"}"})

    monkeypatch.setattr(generation.httpx, "post", post)

    result = generate_answer("Who narrates?", [_passage()], model="test-model")

    assert result == "{\"answer\": \"Watson narrates.\"}"
    assert len(calls) == 2
    generation_request = calls[0]["json"]
    assert isinstance(generation_request, dict)
    assert generation_request["model"] == "test-model"
    assert generation_request["format"] == "json"
    assert generation_request["think"] is False
    assert generation_request["keep_alive"] == 0
    unload_request = calls[1]["json"]
    assert isinstance(unload_request, dict)
    assert unload_request == {
        "model": "test-model",
        "prompt": "",
        "stream": False,
        "keep_alive": 0,
    }


def test_generation_releases_model_when_request_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def post(url: str, **kwargs: object) -> SimpleNamespace:
        request = kwargs["json"]
        assert isinstance(request, dict)
        if request["prompt"]:
            raise httpx.ConnectError("Ollama is unavailable")
        calls.append({"url": url, **kwargs})
        return _response({})

    monkeypatch.setattr(generation.httpx, "post", post)

    with pytest.raises(GenerationError, match="Ollama is unavailable"):
        generate_answer("Who narrates?", [_passage()], model="test-model")

    assert len(calls) == 1
    unload_request = calls[0]["json"]
    assert isinstance(unload_request, dict)
    assert unload_request["model"] == "test-model"
    assert unload_request["prompt"] == ""
