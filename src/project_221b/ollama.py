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


@contextmanager
def temporary_model(model: str) -> Iterator[None]:
    """Release an Ollama model as soon as one inference call completes."""
    try:
        yield
    finally:
        unload_model(model)
