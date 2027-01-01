"""Contrastive training schemas and leak-free BM25 hard-negative triple mining."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from rag_bench.beir_multi import MultiBeirArmSummary, PairedBootstrapResult
from rag_bench.contextual import build_contextual_chunks
from rag_bench.models import ChunkingStrategy, Document, EvalQuery, RetrievalStrategy
from rag_bench.retrieval import HybridRagIndex


@dataclass(frozen=True)
class HardNegativeTriple:
    """Contrastive training triple mined strictly from non-test queries."""

    query_id: str
    query: str
    positive_text: str
    hard_negative_text: str


class ContrastiveFinetuneReport(BaseModel):
    """Held-out evaluation comparing zero-shot vs contrastive fine-tuned BGE embeddings."""

    base_model: str
    output_dir: str
    negative_mode: Literal["hard_bm25", "random_inbatch"] = "hard_bm25"
    train_triples: int
    epochs: int
    trainable_params: int
    total_params: int
    initial_infonce_loss: float
    final_infonce_loss: float
    train_sec: float
    eval_corpus_docs: int
    eval_queries: int
    before_recall_at_1: float
    before_recall_at_10: float
    before_mrr_at_10: float
    before_ndcg_at_10: float
    after_recall_at_1: float
    after_recall_at_10: float
    after_mrr_at_10: float
    after_ndcg_at_10: float
    ndcg_delta: float
    mrr_delta: float
    bootstrap_ci_95_low: float = 0.0
    bootstrap_ci_95_high: float = 0.0
    bootstrap_p_value: float = 1.0
    significant_p05: bool = False


class ContrastiveAblationReport(BaseModel):
    """Controlled 3-arm study (Zero-Shot vs Random Neg vs BM25 Hard-Neg) + Bootstrap CIs."""

    scifact_docs: int
    scifact_queries: int
    nfcorpus_docs: int
    nfcorpus_queries: int
    train_triples: int
    epochs: int
    zero_shot_scifact: MultiBeirArmSummary
    random_neg_scifact: MultiBeirArmSummary
    hard_neg_scifact: MultiBeirArmSummary
    zero_shot_nfcorpus: MultiBeirArmSummary
    random_neg_nfcorpus: MultiBeirArmSummary
    hard_neg_nfcorpus: MultiBeirArmSummary
    hard_vs_zeroshot_scifact: PairedBootstrapResult
    hard_vs_random_scifact: PairedBootstrapResult
    random_vs_zeroshot_scifact: PairedBootstrapResult
    hard_vs_zeroshot_nfcorpus: PairedBootstrapResult
    hard_vs_random_nfcorpus: PairedBootstrapResult
    notes: list[str] = Field(default_factory=list)


def _select_negative_doc(
    query: str,
    rel_ids: set[str],
    corpus_docs: list[Document],
    docs_by_id: dict[str, Document],
    bm25_idx: HybridRagIndex | None,
    rng: random.Random,
) -> Document | None:
    if bm25_idx is not None:
        hits = bm25_idx.retrieve(query, strategy=RetrievalStrategy.BM25, top_k=15)
        for hit in hits:
            if hit.chunk.doc_id not in rel_ids and hit.chunk.doc_id in docs_by_id:
                return docs_by_id[hit.chunk.doc_id]
    else:
        candidates = [d for d in corpus_docs if d.doc_id not in rel_ids]
        if candidates:
            return rng.choice(candidates)
    return next((d for d in corpus_docs if d.doc_id not in rel_ids), None)


def mine_bm25_hard_negatives(
    train_queries: list[EvalQuery],
    corpus_docs: list[Document],
    exclude_query_ids: set[str] | None = None,
    max_triples: int = 160,
    negative_mode: Literal["hard_bm25", "random_inbatch"] = "hard_bm25",
    seed: int = 42,
) -> list[HardNegativeTriple]:
    """Mine hardest BM25 or matched random corpus distractors (zero test leakage)."""
    docs_by_id = {d.doc_id: d for d in corpus_docs}
    bm25_idx: HybridRagIndex | None = None
    if negative_mode == "hard_bm25":
        chunks = build_contextual_chunks(corpus_docs, strategy=ChunkingStrategy.MARKDOWN)
        bm25_idx = HybridRagIndex(chunks)

    rng = random.Random(seed)
    triples: list[HardNegativeTriple] = []
    blocked = exclude_query_ids or set()
    for q in train_queries:
        if q.query_id in blocked:
            raise ValueError(f"Leakage detected: train query {q.query_id} in test query IDs")
        rel_ids = set(q.relevant_doc_ids)
        gold_doc = next((docs_by_id[did] for did in q.relevant_doc_ids if did in docs_by_id), None)
        if gold_doc is None:
            continue

        hard_neg_doc = _select_negative_doc(
            q.query, rel_ids, corpus_docs, docs_by_id, bm25_idx, rng
        )
        if hard_neg_doc is None:
            continue

        triples.append(
            HardNegativeTriple(
                query_id=q.query_id,
                query=q.query,
                positive_text=f"{gold_doc.title}\n{gold_doc.content[:900]}",
                hard_negative_text=f"{hard_neg_doc.title}\n{hard_neg_doc.content[:900]}",
            )
        )
        if len(triples) >= max_triples:
            break
    return triples


__all__ = [
    "ContrastiveAblationReport",
    "ContrastiveFinetuneReport",
    "HardNegativeTriple",
    "_select_negative_doc",
    "mine_bm25_hard_negatives",
]
