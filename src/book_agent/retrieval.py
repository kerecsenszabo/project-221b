"""Domain-neutral embedding helpers for local passage retrieval."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
import numpy as np

from .config import settings
from .ollama import KEEP_ALIVE_SECONDS


def normalize(vector: Sequence[float]) -> np.ndarray:
    """Return a float32 unit vector suitable for cosine similarity."""
    values = np.asarray(vector, dtype=np.float32)
    values /= max(float(np.linalg.norm(values)), 1e-12)
    return values


def embed_texts(texts: Sequence[str]) -> list[np.ndarray]:
    """Embed one or more texts through the configured local model."""
    if not texts:
        return []
    response = httpx.post(
        f"{settings.ollama_base_url}/api/embed",
        json={
            "model": settings.embedding_model,
            "input": list(texts),
            "keep_alive": KEEP_ALIVE_SECONDS,
        },
        timeout=120,
    )
    response.raise_for_status()
    embeddings = response.json().get("embeddings", [])
    if len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected number of embeddings")
    return [normalize(vector) for vector in embeddings]


def embed_query(question: str) -> np.ndarray:
    """Embed one retrieval query."""
    vectors = embed_texts([question])
    if not vectors:
        raise ValueError("A retrieval query cannot be empty")
    return vectors[0]


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Calculate cosine similarity for two normalized vectors."""
    return float(np.dot(left, right))
