"""Tests for Contextual Retrieval + HyDE, Local HF Synthesis, SSE Stream, and BeIR/SciFact."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_bench.api import create_app
from rag_bench.beir_scifact import load_beir_scifact, run_scifact_benchmark
from rag_bench.contextual import build_contextual_chunks
from rag_bench.corpus import get_sample_corpus
from rag_bench.generator import GroundedRagPipeline
from rag_bench.models import ChunkingStrategy, RagSettings, RetrievalStrategy
from rag_bench.neural_models import HuggingFaceBiEncoder
from rag_bench.retrieval import HybridRagIndex


@pytest.mark.slow
def test_contextual_hyde_and_local_smollm_generation_with_semantic_judge() -> None:
    docs = get_sample_corpus()[:6]
    chunks = build_contextual_chunks(docs, strategy=ChunkingStrategy.MARKDOWN)
    assert all(ch.text.startswith("[Context | Title:") for ch in chunks)

    idx = HybridRagIndex(chunks, embedder=HuggingFaceBiEncoder())
    hits = idx.retrieve(
        "How does PostgreSQL partial indexing shrink hot index size?",
        strategy=RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER,
        top_k=3,
    )
    assert hits and hits[0].chunk.doc_id == "doc_01_pg_index"

    pipe = GroundedRagPipeline(index=idx, settings=RagSettings())
    import asyncio

    resp = asyncio.run(
        pipe.answer(
            "How does PostgreSQL partial indexing shrink index size?",
            strategy=RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER,
            use_cache=False,
            use_local_llm=True,
            semantic_judge=True,
        )
    )
    assert not resp.abstained
    assert len(resp.citations) >= 1
    assert "[" in resp.answer
    assert resp.faithfulness_score >= 0.4


def test_rag_sse_stream_endpoint_works(tmp_path: Path) -> None:
    client = TestClient(create_app(RagSettings(db_path=str(tmp_path / "rag.db"))))
    with client.stream(
        "POST",
        "/api/query/stream",
        json={
            "query": "What is CooperativeStickyAssignor in Kafka?",
            "strategy": "hybrid_rrf_rerank",
            "use_cache": False,
        },
    ) as res:
        body = "".join(chunk for chunk in res.iter_text())
        assert res.status_code == 200
        assert "cache_check" in body
        assert "faithfulness_judge" in body
        assert "complete" in body


@pytest.mark.slow
def test_beir_scifact_real_dataset_eval() -> None:
    docs, queries = load_beir_scifact(corpus_limit=120, query_limit=8)
    assert len(docs) == 120
    assert len(queries) == 8
    arms = run_scifact_benchmark(corpus_limit=120, query_limit=8, use_neural_rerank=True)
    assert len(arms) == 5
    colbert_arm = next(a for a in arms if "ColBERT" in a.arm_name)
    assert colbert_arm.ndcg_at_10 >= 0.65
    neural_arm = next(a for a in arms if "BGE + MS-MARCO" in a.arm_name)
    assert neural_arm.ndcg_at_10 >= 0.70
    assert neural_arm.recall_at_10 >= 0.75
