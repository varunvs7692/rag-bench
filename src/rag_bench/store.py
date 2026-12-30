"""SQLite persistence for ingested documents, chunks, and RAG query audit logs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_bench.models import Chunk, Document, QueryResponse


class RagSqliteStore:
    """Durable SQLite store for corpus chunks and RAG telemetry logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    faithfulness_score REAL NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    latency_ms REAL NOT NULL
                );
                """
            )

    def save_corpus(self, docs: list[Document], chunks: list[Chunk]) -> None:
        """Persist documents and generated chunks."""
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "INSERT OR REPLACE INTO documents (doc_id, title, source, payload_json) "
                "VALUES (?, ?, ?, ?)",
                [(d.doc_id, d.title, d.source, d.model_dump_json()) for d in docs],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, payload_json) VALUES (?, ?, ?)",
                [(c.chunk_id, c.doc_id, c.model_dump_json()) for c in chunks],
            )

    def load_documents(self) -> list[Document]:
        """Load persisted documents ordered by ID."""
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT payload_json FROM documents ORDER BY doc_id ASC"
            ).fetchall()
        return [Document.model_validate_json(r["payload_json"]) for r in rows]

    def load_chunks(self) -> list[Chunk]:
        """Load persisted chunks ordered by ID."""
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT payload_json FROM chunks ORDER BY chunk_id ASC"
            ).fetchall()
        return [Chunk.model_validate_json(r["payload_json"]) for r in rows]

    def log_query(self, resp: QueryResponse) -> None:
        """Record query execution telemetry."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO query_logs (created_at, query, strategy, abstained, "
                "faithfulness_score, cache_hit, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(UTC).isoformat(),
                    resp.query,
                    resp.strategy,
                    1 if resp.abstained else 0,
                    resp.faithfulness_score,
                    1 if resp.cache_hit else 0,
                    resp.latency_ms,
                ),
            )

    def list_query_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent query audit logs."""
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT created_at, query, strategy, abstained, faithfulness_score, "
                "cache_hit, latency_ms FROM query_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(json.dumps(dict(r))) for r in rows]
