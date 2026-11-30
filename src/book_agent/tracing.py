"""Persist compact agent executions in SQLite."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from .config import settings


def record_trace(payload: dict[str, Any]) -> None:
    """Store one request and its complete serialized response."""
    settings.trace_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.trace_path)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_traces (
                request_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                answer TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT OR REPLACE INTO agent_traces VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                payload["request_id"],
                datetime.now(UTC).isoformat(),
                payload["conversation_id"],
                payload["question"],
                payload["status"],
                payload["answer"],
                json.dumps(payload, default=str),
            ),
        )
        connection.commit()
    finally:
        connection.close()
