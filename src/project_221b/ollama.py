"""Small helpers for calls to a local Ollama instance."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from .config import settings

KEEP_ALIVE_SECONDS = 300
BENCHMARK_KEEP_ALIVE_SECONDS = KEEP_ALIVE_SECONDS
_keep_alive_override: ContextVar[int | None] = ContextVar(
    "ollama_keep_alive_override", default=None
)


def keep_alive_seconds() -> int:
    """Return the active keep-alive policy for inference requests."""
    override = _keep_alive_override.get()
    return KEEP_ALIVE_SECONDS if override is None else override


def unload_model(model: str) -> None:
    """Best-effort unload so a completed request does not pin model memory."""
    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={
                "model": model,
                "prompt": "",
                "stream": False,
                "keep_alive": KEEP_ALIVE_SECONDS,
            },
            timeout=5,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        pass


@contextmanager
def benchmark_models() -> Iterator[None]:
    """Keep models warm during a benchmark, then unload them on exit."""
    token = _keep_alive_override.set(BENCHMARK_KEEP_ALIVE_SECONDS)
    try:
        yield
    finally:
        _keep_alive_override.reset(token)
        for model in dict.fromkeys((settings.embedding_model, settings.generation_model)):
            unload_model(model)
