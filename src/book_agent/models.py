"""Shared request, evidence and response contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: str = Field(default="demo", max_length=200)


class PassageEvidence(BaseModel):
    passage_id: str
    book_id: str
    title: str
    chapter: str | None = None
    text: str
    source_url: str | None = None
    score: float | None = None


class Trace(BaseModel):
    request_id: str
    model: str
    embedding_model: str
    llm_used: bool
    fallback_used: bool
    retrieval_method: str | None = None
    tool_calls: int = 0
    retrieved_passages: list[str] = Field(default_factory=list)
    max_tool_steps: int
    latency_ms: int


class AskResponse(BaseModel):
    request_id: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    evidence: list[PassageEvidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    trace: Trace
