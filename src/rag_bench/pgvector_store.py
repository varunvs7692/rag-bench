"""PostgreSQL + pgvector HNSW vector store adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_bench.models import Chunk, RetrievedChunk


class PgVectorStore:
    """Production Postgres + pgvector HNSW vector store using psycopg."""

    def __init__(self, dsn: str, embedding_dim: int = 384) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim

    def _connect(self) -> Any:
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        """Enable pgvector extension and create HNSW cosine similarity index."""
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_estimate INT NOT NULL,
                    embedding vector({self.embedding_dim}) NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_rag_chunks_hnsw
                ON rag_chunks USING hnsw (embedding vector_cosine_ops);
                """
            )
            conn.commit()

    def upsert_chunks(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> int:
        """Insert or update chunk text alongside dense vector embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        with self._connect() as conn:
            for ch, vec in zip(chunks, embeddings, strict=True):
                conn.execute(
                    """
                    INSERT INTO rag_chunks (
                        chunk_id, doc_id, title, heading_path, text, token_estimate, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        heading_path = EXCLUDED.heading_path,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.title,
                        ch.heading_path,
                        ch.text,
                        ch.token_estimate,
                        vec.tolist(),
                    ),
                )
            conn.commit()
        return len(chunks)

    def similarity_search(self, query_vec: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
        """Run exact HNSW cosine distance search (`<=>`) in PostgreSQL."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, title, heading_path, text, token_estimate,
                       1 - (embedding <=> %s::vector) AS cosine_sim
                FROM rag_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec.tolist(), query_vec.tolist(), top_k),
            ).fetchall()

        results: list[RetrievedChunk] = []
        for row in rows:
            ch = Chunk(
                chunk_id=row[0],
                doc_id=row[1],
                title=row[2],
                heading_path=row[3],
                text=row[4],
                token_estimate=int(row[5]),
            )
            sim = float(row[6])
            results.append(RetrievedChunk(chunk=ch, score=round(sim, 5), dense_score=round(sim, 4)))
        return results
