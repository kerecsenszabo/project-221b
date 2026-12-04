import json

import pytest

from project_221b import __main__ as cli
from project_221b.models import AskResponse, PassageEvidence, Trace


def _make_response(
    *,
    status: str = "answered",
    evidence: list[PassageEvidence] | None = None,
    limitations: list[str] | None = None,
) -> AskResponse:
    evidence = evidence or []
    return AskResponse(
        request_id="request-1",
        status=status,
        answer=(
            "Sherlock Holmes investigated the case."
            if status == "answered"
            else "I could not find enough verified evidence in the corpus."
        ),
        evidence=evidence,
        limitations=limitations or [],
        trace=Trace(
            request_id="request-1",
            model="granite4.2:3b",
            embedding_model="nomic-embed-text",
            llm_used=True,
            fallback_used=status != "answered",
            retrieval_method="dense_bm25_rrf_with_exact_hints",
            retrieved_passages=["memoirs-of-sherlock-holmes:001:0011"],
            cited_passages=[item.passage_id for item in evidence],
            verification="passed" if status == "answered" else "failed",
            max_tool_steps=4,
            latency_ms=1234,
        ),
    )


def test_human_output_shows_answer_sources_limitations_and_metadata() -> None:
    evidence = PassageEvidence(
        passage_id="memoirs-of-sherlock-holmes:001:0011",
        book_id="memoirs-of-sherlock-holmes",
        title="The Memoirs of Sherlock Holmes",
        chapter="Silver Blaze",
        text="The horse was missing from the stable and no news had come of him.",
        score=0.88,
    )
    response = _make_response(
        evidence=[evidence],
        limitations=["The passage describes the discovery, not the full explanation."],
    )

    output = cli.format_response(response, question="What happened to Silver Blaze?")

    assert "Question: What happened to Silver Blaze?" in output
    assert "Status: Answered" in output
    assert "Sherlock Holmes investigated the case." in output
    assert "Sources:" in output
    assert "The Memoirs of Sherlock Holmes — Silver Blaze" in output
    assert evidence.passage_id in output
    assert "The horse was missing" in output
    assert "Limitations:" in output
    assert "Models: generation=granite4.2:3b; embeddings=nomic-embed-text" in output
    assert "retrieved=1; cited=1" in output
    assert "latency=1.2s" in output
    assert "SYSTEM_PROMPT" not in output


def test_excerpt_moves_to_the_relevant_part_of_a_long_passage() -> None:
    passage = (
        "overlap text unrelated to the question. " * 15
        + "Doyle thought of his old teacher Joe Bell and first named the detective "
        "Sherringford Holmes before settling on Sherlock Holmes. "
        + "publisher correspondence follows. " * 15
    )

    excerpt = cli._excerpt(
        passage,
        "What does Doyle remember about the origins of Sherlock Holmes?",
    )

    assert len(excerpt) <= cli.EXCERPT_CHARS + 2
    assert "Joe Bell" in excerpt
    assert "Sherlock Holmes" in excerpt


def test_json_mode_emits_only_structured_response(
    capsys: pytest.CaptureFixture[str],
) -> None:
    response = _make_response()

    cli.main(
        ["--json", "Who solved the case?"],
        answerer=lambda *_args, **_kwargs: response,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "answered"
    assert payload["trace"]["model"] == "granite4.2:3b"


def test_demo_human_output_runs_all_five_cases(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_probe_retriever", lambda _probes: lambda *_a, **_k: [])

    def fake_answerer(question: str, **_kwargs: object) -> AskResponse:
        refusal = question == "What was Moriarty's childhood nickname?"
        return _make_response(status="insufficient_evidence" if refusal else "answered")

    cli.main(["--demo"], answerer=fake_answerer)

    output = capsys.readouterr().out
    assert "Project 221B demo" in output
    for index, case in enumerate(cli.DEMO_CASES, start=1):
        assert f"Demo {index}/5 · {case.label}" in output
        assert case.question in output
    assert output.count("Status: Answered") == 4
    assert output.count("Status: Insufficient evidence") == 1


def test_demo_json_includes_all_cases(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_probe_retriever", lambda _probes: lambda *_a, **_k: [])

    cli.main(
        ["--demo", "--json"],
        answerer=lambda *_args, **_kwargs: _make_response(),
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["demo"] == "project-221b"
    assert len(payload["cases"]) == 5
    assert [case["question"] for case in payload["cases"]] == [
        case.question for case in cli.DEMO_CASES
    ]


def test_demo_cannot_be_combined_with_a_question() -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["--demo", "Who is Holmes?"])
