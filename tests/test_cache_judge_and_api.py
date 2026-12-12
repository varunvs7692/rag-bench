"""Tests for semantic vector cache, faithfulness judge, abstention, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rag_bench.api import create_app
from rag_bench.cache import SemanticCache
from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_sample_corpus
from rag_bench.generator import GroundedRagPipeline
from rag_bench.ingest import ingest_path
from rag_bench.judge import verify_groundedness
from rag_bench.models import ChunkingStrategy, Citation, QueryResponse, RagSettings
from rag_bench.retrieval import HybridRagIndex
from rag_bench.store import RagSqliteStore


@pytest.mark.asyncio
async def test_semantic_cache_hits_on_paraphrase_and_abstain_on_oob() -> None:
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    index = HybridRagIndex(chunks)
    cache = SemanticCache(embedder=index.embedder, threshold=0.80, ttl_sec=60.0)
    pipeline = GroundedRagPipeline(index=index, cache=cache)

    r1 = await pipeline.answer("How do I index a skewed Postgres jobs table?")
    assert r1.abstained is False
    assert r1.cache_hit is False
    assert r1.faithfulness_score >= 0.8

    r2 = await pipeline.answer("How to index a skewed Postgres jobs table?")
    assert r2.cache_hit is True
    assert r2.cache_similarity >= 0.80
    assert cache.stats()["hits"] == 1

    oob = await pipeline.answer("Which Bluetooth LE GATT UUID resets an espresso boiler?")
    assert oob.abstained is True
    assert oob.citations == []


def test_faithfulness_judge_flags_hallucinated_claims() -> None:
    docs = get_sample_corpus()[:1]
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    index = HybridRagIndex(chunks)
    retrieved = index.retrieve("partial index postgres jobs", top_k=2)

    hallucinated = (
        "Use a partial index on jobs(created_at) WHERE status = 'pending'. "
        f"[{retrieved[0].chunk.chunk_id}] "
        "PostgreSQL automatically compiles queries into WebAssembly quantum kernels."
    )
    cits = [
        Citation(
            chunk_id=retrieved[0].chunk.chunk_id,
            doc_id=retrieved[0].chunk.doc_id,
            heading_path=retrieved[0].chunk.heading_path,
            score=retrieved[0].score,
            excerpt=retrieved[0].chunk.text[:80],
        )
    ]
    report = verify_groundedness(hallucinated, retrieved, cits)
    assert report.faithfulness_score < 1.0
    assert len(report.unsupported_claims) == 1


@pytest.mark.asyncio
async def test_rag_fastapi_gateway_and_sqlite_persistence(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "custom_runbook.md").write_text(
        "# Custom Runbook\n\n## Canary Rollback\nRollback canary if p99 exceeds 450ms.\n",
        encoding="utf-8",
    )
    ingested = ingest_path(docs_dir)
    assert len(ingested) == 1

    db_file = tmp_path / "rag.db"
    store = RagSqliteStore(db_file)
    chunks = chunk_documents(ingested, ChunkingStrategy.MARKDOWN)
    store.save_corpus(ingested, chunks)
    assert len(store.load_documents()) == 1
    assert len(store.load_chunks()) == len(chunks)

    app = create_app(RagSettings(db_path=str(db_file), allowed_ingest_root=str(tmp_path)))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["docs"] == 15

        ing = await client.post("/api/ingest", json={"path": str(docs_dir)})
        assert ing.status_code == 200
        assert ing.json()["ingested_docs"] == 1

        q = await client.post(
            "/api/query",
            json={"query": "When should we rollback canary deployments?"},
        )
        assert q.status_code == 200
        body = QueryResponse.model_validate(q.json())
        assert body.abstained is False
        assert body.citations

        logs = await client.get("/api/logs")
        assert logs.status_code == 200
        assert len(logs.json()) >= 1

        bench = await client.post("/api/benchmark")
        assert bench.status_code == 200
        assert len(bench.json()["arms"]) == 7
