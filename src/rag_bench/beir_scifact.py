"""Public academic BeIR/SciFact IR benchmark loader and multi-arm evaluator."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from rag_bench.contextual import build_contextual_chunks
from rag_bench.models import Chunk, ChunkingStrategy, Document, EvalQuery, RetrievalStrategy
from rag_bench.neural_models import HuggingFaceBiEncoder
from rag_bench.retrieval import HybridRagIndex

SCIFACT_BASE = "https://huggingface.co/datasets/mteb/scifact/resolve/main"


@dataclass(frozen=True)
class SciFactArmMetrics:
    """Standard academic IR metrics on BeIR/SciFact test split."""

    arm_name: str
    corpus_docs: int
    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    p50_latency_ms: float
    p95_latency_ms: float


def _download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def _parse_beir_qrels(qrels_path: Path) -> dict[str, list[str]]:
    qrels: dict[str, list[str]] = {}
    for idx, line in enumerate(qrels_path.read_text(encoding="utf-8").splitlines()):
        if idx == 0 and line.startswith("query-id"):
            continue
        parts = line.strip().split("\t")
        if len(parts) >= 3 and float(parts[2]) > 0:
            qid, cid = str(parts[0]), str(parts[1])
            qrels.setdefault(qid, [])
            if cid not in qrels[qid]:
                qrels[qid].append(cid)
    return qrels


def _parse_beir_queries(
    queries_path: Path,
    qrels: dict[str, list[str]],
    *,
    category: str,
    query_limit: int,
) -> tuple[list[EvalQuery], set[str]]:
    queries_map: dict[str, str] = {}
    for raw in queries_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        qid = str(row["_id"])
        if qid in qrels:
            queries_map[qid] = str(row["text"])

    items = list(queries_map.items())
    if query_limit > 0:
        items = items[:query_limit]

    eval_queries: list[EvalQuery] = []
    required_gold_ids: set[str] = set()
    for qid, text in items:
        rel = qrels[qid]
        required_gold_ids.update(rel)
        eval_queries.append(
            EvalQuery(
                query_id=qid,
                query=text,
                relevant_doc_ids=rel,
                answerable=True,
                category=category,
            )
        )
    return eval_queries, required_gold_ids


def _parse_beir_corpus(
    corpus_path: Path,
    *,
    title_prefix: str,
    source: str,
    required_gold_ids: set[str],
    corpus_limit: int,
) -> list[Document]:
    gold_docs: list[Document] = []
    distractor_docs: list[Document] = []
    for raw in corpus_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        cid = str(row["_id"])
        title = str(row.get("title", "")).strip() or f"{title_prefix}#{cid}"
        text = str(row.get("text", "")).strip()
        doc = Document(
            doc_id=cid,
            title=title,
            content=f"# {title}\n\n{text}",
            source=source,
        )
        if cid in required_gold_ids:
            gold_docs.append(doc)
        elif corpus_limit <= 0 or len(distractor_docs) < corpus_limit:
            distractor_docs.append(doc)

    if corpus_limit <= 0:
        return gold_docs + distractor_docs
    cap = max(0, corpus_limit - len(gold_docs))
    return gold_docs + distractor_docs[:cap]


def load_beir_scifact(
    cache_dir: Path | None = None,
    corpus_limit: int = 400,
    query_limit: int = 30,
) -> tuple[list[Document], list[EvalQuery]]:
    """Fetch & parse real BeIR/SciFact corpus, queries, and test qrels from HuggingFace."""
    root = cache_dir or (Path.home() / ".cache" / "rag-bench" / "scifact")
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels_test.tsv"

    _download_if_missing(f"{SCIFACT_BASE}/corpus.jsonl", corpus_path)
    _download_if_missing(f"{SCIFACT_BASE}/queries.jsonl", queries_path)
    _download_if_missing(f"{SCIFACT_BASE}/qrels/test.tsv", qrels_path)

    qrels = _parse_beir_qrels(qrels_path)
    eval_queries, required_gold_ids = _parse_beir_queries(
        queries_path, qrels, category="scifact", query_limit=query_limit
    )
    docs = _parse_beir_corpus(
        corpus_path,
        title_prefix="SciFact",
        source="beir/scifact",
        required_gold_ids=required_gold_ids,
        corpus_limit=corpus_limit,
    )
    return docs, eval_queries


def _ndcg_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(rank + 1) for rank, did in enumerate(ranked[:k], 1) if did in rel)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def run_scifact_benchmark(
    corpus_limit: int = 350,
    query_limit: int = 30,
    use_neural_rerank: bool = True,
) -> list[SciFactArmMetrics]:
    """Evaluate BM25, Contextual RRF, ColBERT MaxSim, and BGE+CrossEncoder on BeIR/SciFact."""
    docs, queries = load_beir_scifact(corpus_limit=corpus_limit, query_limit=query_limit)
    ctx_chunks: list[Chunk] = build_contextual_chunks(docs, strategy=ChunkingStrategy.MARKDOWN)

    local_idx = HybridRagIndex(ctx_chunks)
    arms: list[tuple[str, HybridRagIndex, RetrievalStrategy]] = [
        ("Contextual BM25", local_idx, RetrievalStrategy.BM25),
        ("Contextual Hybrid RRF", local_idx, RetrievalStrategy.HYBRID_RRF),
    ]
    if use_neural_rerank:
        bge_idx = HybridRagIndex(ctx_chunks, embedder=HuggingFaceBiEncoder())
        arms.append(
            ("Neural ColBERT MaxSim (BGE Tokens)", bge_idx, RetrievalStrategy.NEURAL_COLBERT_MAXSIM)
        )
        arms.append(
            ("Contextual BGE + MS-MARCO Fusion", bge_idx, RetrievalStrategy.NEURAL_BGE_CROSSENCODER)
        )
        arms.append(
            (
                "Contextual HyDE + MS-MARCO Fusion",
                bge_idx,
                RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER,
            )
        )
    else:
        arms.append(("Contextual ColBERT Subword", local_idx, RetrievalStrategy.COLBERT_MAXSIM))

    results: list[SciFactArmMetrics] = []
    for arm_name, idx, strat in arms:
        r1s: list[float] = []
        r3s: list[float] = []
        r10s: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        lats: list[float] = []

        for q in queries:
            t0 = time.perf_counter()
            hits = idx.retrieve(q.query, strategy=strat, top_k=10)
            lats.append((time.perf_counter() - t0) * 1000.0)

            ranked: list[str] = []
            for h in hits:
                if h.chunk.doc_id not in ranked:
                    ranked.append(h.chunk.doc_id)
            rel = set(q.relevant_doc_ids)

            r1s.append(len(set(ranked[:1]) & rel) / max(1, len(rel)))
            r3s.append(len(set(ranked[:3]) & rel) / max(1, len(rel)))
            r10s.append(len(set(ranked[:10]) & rel) / max(1, len(rel)))
            mrrs.append(
                next((1.0 / rank for rank, did in enumerate(ranked[:10], 1) if did in rel), 0.0)
            )
            ndcgs.append(_ndcg_at_k(ranked, rel, 10))

        results.append(
            SciFactArmMetrics(
                arm_name=arm_name,
                corpus_docs=len(docs),
                num_queries=len(queries),
                recall_at_1=round(float(np.mean(r1s)), 4),
                recall_at_3=round(float(np.mean(r3s)), 4),
                recall_at_10=round(float(np.mean(r10s)), 4),
                mrr_at_10=round(float(np.mean(mrrs)), 4),
                ndcg_at_10=round(float(np.mean(ndcgs)), 4),
                p50_latency_ms=round(float(np.percentile(lats, 50)), 2),
                p95_latency_ms=round(float(np.percentile(lats, 95)), 2),
            )
        )
    return results
