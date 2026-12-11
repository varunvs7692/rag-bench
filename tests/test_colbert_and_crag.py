"""Tests for ColBERT Late-Interaction MaxSim and Corrective RAG (CRAG) pipeline."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rag_bench.api import create_app
from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_sample_corpus
from rag_bench.crag import CorrectiveRagAgent, decompose_query
from rag_bench.generator import GroundedRagPipeline
from rag_bench.models import ChunkingStrategy, RagSettings, RetrievalStrategy
from rag_bench.retrieval import HybridRagIndex


def test_colbert_maxsim_ranks_relevant_chunk_first() -> None:
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    index = HybridRagIndex(chunks)
    hits = index.retrieve(
        "How does PagedAttention allocate non-contiguous KV cache pages?",
        strategy=RetrievalStrategy.COLBERT_MAXSIM,
        top_k=3,
    )
    assert hits[0].chunk.doc_id == "doc_11_vllm_serving"


@pytest.mark.asyncio
async def test_crag_decomposes_multihop_and_flags_oob() -> None:
    q = (
        "How should an async FastAPI gateway prevent per-request client exhaustion "
        "and how do Redis Lua sliding windows return 429 headers?"
    )
    sub = decompose_query(q)
    assert len(sub) == 2

    docs = get_sample_corpus()
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    index = HybridRagIndex(chunks)
    agent = CorrectiveRagAgent(index=index, pipeline=GroundedRagPipeline(index=index))

    trace = await agent.run(q, top_k=5)
    assert len(trace.sub_queries) == 2
    assert trace.graded_correct_ids
    assert trace.needs_web_fallback is False

    oob_trace = await agent.run("What GATT UUID resets an espresso machine boiler?")
    assert oob_trace.needs_web_fallback is True
    assert oob_trace.response.abstained is True


@pytest.mark.asyncio
async def test_crag_fastapi_endpoint(tmp_path: Path) -> None:
    app = create_app(RagSettings(db_path=str(tmp_path / "crag.db")))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/crag",
            json={"query": "How do OpenTelemetry traces and HITL guardrails secure coding agents?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["needs_web_fallback"] is False
        assert data["response"]["citations"]
