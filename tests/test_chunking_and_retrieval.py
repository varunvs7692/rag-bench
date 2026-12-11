"""Tests for chunking strategies, hybrid RRF + MMR retrieval, and benchmark metrics."""

from __future__ import annotations

import pytest

from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_sample_corpus
from rag_bench.evals import run_rag_benchmark
from rag_bench.graph_rag import KnowledgeGraphIndex
from rag_bench.models import ChunkingStrategy, RetrievalStrategy
from rag_bench.retrieval import HybridRagIndex


def test_chunking_strategies_preserve_structure_and_bounds() -> None:
    docs = get_sample_corpus()[:3]
    fixed = chunk_documents(docs, ChunkingStrategy.FIXED)
    markdown = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    semantic = chunk_documents(docs, ChunkingStrategy.SEMANTIC)

    assert len(fixed) >= 3
    assert len(markdown) >= 6
    assert len(semantic) >= 3
    assert any(">" in c.heading_path for c in markdown)


def test_hybrid_rerank_retrieves_exact_technical_docs() -> None:
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    index = HybridRagIndex(chunks)

    hits = index.retrieve(
        "ERR_CONNECTION_REFUSED BM25 Reciprocal Rank Fusion",
        strategy=RetrievalStrategy.HYBRID_RRF_RERANK,
        top_k=3,
    )
    assert hits[0].chunk.doc_id == "doc_14_hybrid_search"


@pytest.mark.asyncio
async def test_rag_benchmark_measures_recall_and_abstention() -> None:
    summaries = await run_rag_benchmark()
    assert len(summaries) == 7
    graph_arm = next(s for s in summaries if s.arm_name == "Markdown + GraphRAG Hybrid + MMR")
    assert graph_arm.recall_at_5 >= 0.85
    assert graph_arm.abstention_accuracy >= 0.85
    assert graph_arm.mean_faithfulness >= 0.85


def test_knowledge_graph_pagerank_surfaces_multihop_docs() -> None:
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, ChunkingStrategy.MARKDOWN)
    kg = KnowledgeGraphIndex(chunks)
    scores = kg.score_chunks("OpenTelemetry tracing prompt injection HITL Docker sandbox")
    ranked_chunks = sorted(chunks, key=lambda c: -scores[c.chunk_id])
    top_docs = {c.doc_id for c in ranked_chunks[:4]}
    assert "doc_12_otel_tracing" in top_docs
    assert "doc_15_prompt_security" in top_docs
