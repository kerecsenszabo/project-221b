"""Persist compact agent executions in SQLite."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from .config import settings

_TRACE_COLUMNS = {
    "model": "TEXT NOT NULL DEFAULT ''",
    "embedding_model": "TEXT NOT NULL DEFAULT ''",
    "retrieved_passage_ids": "TEXT NOT NULL DEFAULT '[]'",
    "cited_passage_ids": "TEXT NOT NULL DEFAULT '[]'",
    "fallback_used": "INTEGER NOT NULL DEFAULT 0",
    "verification_outcome": "TEXT NOT NULL DEFAULT 'skipped'",
    "latency_ms": "INTEGER NOT NULL DEFAULT 0",
}


def record_trace(payload: dict[str, Any]) -> None:
    """Store one request and the operational fields needed to inspect it."""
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
                payload_json TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                embedding_model TEXT NOT NULL DEFAULT '',
                retrieved_passage_ids TEXT NOT NULL DEFAULT '[]',
                cited_passage_ids TEXT NOT NULL DEFAULT '[]',
                fallback_used INTEGER NOT NULL DEFAULT 0,
                verification_outcome TEXT NOT NULL DEFAULT 'skipped',
                latency_ms INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        existing_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(agent_traces)")
        }
        for column, declaration in _TRACE_COLUMNS.items():
            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE agent_traces ADD COLUMN {column} {declaration}"
                )

        trace = payload.get("trace", {})
        connection.execute(
            """
            INSERT OR REPLACE INTO agent_traces (
                request_id,
                created_at,
                conversation_id,
                question,
                status,
                answer,
                payload_json,
                model,
                embedding_model,
                retrieved_passage_ids,
                cited_passage_ids,
                fallback_used,
                verification_outcome,
                latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["request_id"],
                datetime.now(UTC).isoformat(),
                payload["conversation_id"],
                payload["question"],
                payload["status"],
                payload["answer"],
                json.dumps(payload, default=str),
                trace.get("model", ""),
                trace.get("embedding_model", ""),
                json.dumps(trace.get("retrieved_passages", [])),
                json.dumps(trace.get("cited_passages", [])),
                int(bool(trace.get("fallback_used", False))),
                trace.get("verification", "skipped"),
                int(trace.get("latency_ms", 0)),
            ),
        )
        connection.commit()
    finally:
        connection.close()
