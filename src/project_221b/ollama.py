"""Small helpers for calls to a local Ollama instance."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import httpx

from .config import settings

KEEP_ALIVE_SECONDS = 0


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


def unload_models() -> None:
    """Unload models used by one agent execution."""
    for model in dict.fromkeys((settings.embedding_model, settings.generation_model)):
        unload_model(model)


@contextmanager
def contained_models() -> Iterator[None]:
    """Release Ollama model memory after an agent execution."""
    try:
        yield
    finally:
        unload_models()
