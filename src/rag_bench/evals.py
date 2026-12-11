"""IR & end-to-end RAG evaluation harness computing Recall@K, MRR, nDCG, and Faithfulness."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_eval_queries, get_sample_corpus
from rag_bench.generator import GroundedRagPipeline
from rag_bench.models import (
    BenchmarkArmSummary,
    ChunkingStrategy,
    Document,
    EvalQuery,
    RagSettings,
    RetrievalStrategy,
)
from rag_bench.retrieval import HybridRagIndex


@dataclass(frozen=True)
class RagBenchmarkArm:
    """Configuration arm compared in the RAG ablation suite."""

    name: str
    chunking: ChunkingStrategy
    retrieval: RetrievalStrategy


DEFAULT_RAG_ARMS: tuple[RagBenchmarkArm, ...] = (
    RagBenchmarkArm("Fixed + BM25", ChunkingStrategy.FIXED, RetrievalStrategy.BM25),
    RagBenchmarkArm("Fixed + Dense", ChunkingStrategy.FIXED, RetrievalStrategy.DENSE),
    RagBenchmarkArm(
        "Markdown + Hybrid RRF",
        ChunkingStrategy.MARKDOWN,
        RetrievalStrategy.HYBRID_RRF,
    ),
    RagBenchmarkArm(
        "Markdown + Hybrid RRF + MMR Rerank",
        ChunkingStrategy.MARKDOWN,
        RetrievalStrategy.HYBRID_RRF_RERANK,
    ),
    RagBenchmarkArm(
        "Markdown + GraphRAG Hybrid + MMR",
        ChunkingStrategy.MARKDOWN,
        RetrievalStrategy.GRAPH_HYBRID_RRF,
    ),
    RagBenchmarkArm(
        "Markdown + ColBERT MaxSim",
        ChunkingStrategy.MARKDOWN,
        RetrievalStrategy.COLBERT_MAXSIM,
    ),
    RagBenchmarkArm(
        "Semantic + Hybrid RRF + MMR Rerank",
        ChunkingStrategy.SEMANTIC,
        RetrievalStrategy.HYBRID_RRF_RERANK,
    ),
)


def _unique_doc_order(doc_ids: list[str]) -> list[str]:
    seen: list[str] = []
    for did in doc_ids:
        if did not in seen:
            seen.append(did)
    return seen


def _recall_at_k(ranked_docs: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    hits = len(set(ranked_docs[:k]) & relevant)
    return hits / len(relevant)


def _mrr_at_k(ranked_docs: list[str], relevant: set[str], k: int) -> float:
    for rank, did in enumerate(ranked_docs[:k], start=1):
        if did in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(ranked_docs: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    dcg = 0.0
    for rank, did in enumerate(ranked_docs[:k], start=1):
        if did in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


async def evaluate_rag_arm(
    arm: RagBenchmarkArm,
    docs: list[Document],
    queries: list[EvalQuery],
    settings: RagSettings | None = None,
) -> BenchmarkArmSummary:
    """Evaluate a chunking + retrieval configuration across all IR and RAG metrics."""
    chunks = chunk_documents(docs, strategy=arm.chunking)
    index = HybridRagIndex(chunks)
    pipeline = GroundedRagPipeline(index=index, settings=settings or RagSettings())

    r1_list: list[float] = []
    r3_list: list[float] = []
    r5_list: list[float] = []
    mrr_list: list[float] = []
    ndcg_list: list[float] = []
    faith_list: list[float] = []
    abstention_ok: list[float] = []
    latencies: list[float] = []

    for q in queries:
        retrieved = index.retrieve(query=q.query, strategy=arm.retrieval, top_k=10)
        ranked_docs = _unique_doc_order([r.chunk.doc_id for r in retrieved])
        rel = set(q.relevant_doc_ids)

        if q.answerable:
            r1_list.append(_recall_at_k(ranked_docs, rel, 1))
            r3_list.append(_recall_at_k(ranked_docs, rel, 3))
            r5_list.append(_recall_at_k(ranked_docs, rel, 5))
            mrr_list.append(_mrr_at_k(ranked_docs, rel, 5))
            ndcg_list.append(_ndcg_at_k(ranked_docs, rel, 5))

        resp = await pipeline.answer(
            query=q.query, strategy=arm.retrieval, top_k=5, use_cache=False
        )
        latencies.append(resp.latency_ms)
        faith_list.append(resp.faithfulness_score)
        if not q.answerable:
            abstention_ok.append(1.0 if resp.abstained else 0.0)
        else:
            abstention_ok.append(1.0 if not resp.abstained else 0.0)

    return BenchmarkArmSummary(
        arm_name=arm.name,
        chunking=arm.chunking,
        retrieval=arm.retrieval,
        total_queries=len(queries),
        recall_at_1=round(sum(r1_list) / max(1, len(r1_list)), 4),
        recall_at_3=round(sum(r3_list) / max(1, len(r3_list)), 4),
        recall_at_5=round(sum(r5_list) / max(1, len(r5_list)), 4),
        mrr_at_5=round(sum(mrr_list) / max(1, len(mrr_list)), 4),
        ndcg_at_5=round(sum(ndcg_list) / max(1, len(ndcg_list)), 4),
        mean_faithfulness=round(sum(faith_list) / max(1, len(faith_list)), 4),
        abstention_accuracy=round(sum(abstention_ok) / max(1, len(abstention_ok)), 4),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
    )


async def run_rag_benchmark(
    arms: tuple[RagBenchmarkArm, ...] = DEFAULT_RAG_ARMS,
    docs: list[Document] | None = None,
    queries: list[EvalQuery] | None = None,
    settings: RagSettings | None = None,
) -> list[BenchmarkArmSummary]:
    """Run all RAG ablation arms and return comparative metrics."""
    corpus = docs or get_sample_corpus()
    eval_queries = queries or get_eval_queries()
    summaries: list[BenchmarkArmSummary] = []
    for arm in arms:
        summaries.append(await evaluate_rag_arm(arm, corpus, eval_queries, settings=settings))
    return summaries


def render_rag_benchmark_markdown(summaries: list[BenchmarkArmSummary]) -> str:
    """Format RAG benchmark summaries into a Markdown comparison table."""
    lines = [
        "# RAG Retrieval & Groundedness Benchmark",
        "",
        "| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | "
        "Faithfulness | Abstention | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.arm_name} | {s.recall_at_1:.3f} | {s.recall_at_3:.3f} | "
            f"{s.recall_at_5:.3f} | {s.mrr_at_5:.3f} | {s.ndcg_at_5:.3f} | "
            f"{s.mean_faithfulness:.3f} | {s.abstention_accuracy:.3f} | "
            f"{s.p50_latency_ms:.2f} | {s.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines) + "\n"
