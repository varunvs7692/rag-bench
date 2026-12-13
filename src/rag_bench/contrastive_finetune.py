"""BM25 hard-negative InfoNCE contrastive fine-tuning of BGE on disjoint train/test splits."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

from rag_bench.beir_multi import evaluate_index_on_queries, load_beir_dataset
from rag_bench.contextual import build_contextual_chunks
from rag_bench.models import Chunk, ChunkingStrategy, Document, EvalQuery, RetrievalStrategy
from rag_bench.neural_models import HuggingFaceBiEncoder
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


def mine_bm25_hard_negatives(
    train_queries: list[EvalQuery],
    corpus_docs: list[Document],
    exclude_query_ids: set[str] | None = None,
    max_triples: int = 160,
) -> list[HardNegativeTriple]:
    """Mine hardest lexical BM25 distractors for each train query (zero test leakage)."""
    docs_by_id = {d.doc_id: d for d in corpus_docs}
    chunks = build_contextual_chunks(corpus_docs, strategy=ChunkingStrategy.MARKDOWN)
    bm25_idx = HybridRagIndex(chunks)

    triples: list[HardNegativeTriple] = []
    blocked = exclude_query_ids or set()
    for q in train_queries:
        if q.query_id in blocked:
            raise ValueError(f"Leakage detected: train query {q.query_id} in test query IDs")
        rel_ids = set(q.relevant_doc_ids)
        gold_doc = next((docs_by_id[did] for did in q.relevant_doc_ids if did in docs_by_id), None)
        if gold_doc is None:
            continue

        hits = bm25_idx.retrieve(q.query, strategy=RetrievalStrategy.BM25, top_k=15)
        hard_neg_doc: Document | None = None
        for hit in hits:
            if hit.chunk.doc_id not in rel_ids and hit.chunk.doc_id in docs_by_id:
                hard_neg_doc = docs_by_id[hit.chunk.doc_id]
                break
        if hard_neg_doc is None:
            hard_neg_doc = next((d for d in corpus_docs if d.doc_id not in rel_ids), None)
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


def _encode_cls_normalized(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 128,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    out = model(**encoded).last_hidden_state[:, 0, :]
    return F.normalize(out, p=2, dim=-1)


def finetune_bge_contrastive(
    model_name: str = "BAAI/bge-small-en-v1.5",
    output_dir: Path | str | None = None,
    max_train_triples: int = 128,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 3e-5,
    temperature: float = 0.05,
    eval_corpus_limit: int = 800,
    eval_query_limit: int = 80,
    seed: int = 42,
) -> ContrastiveFinetuneReport:
    """Fine-tune BGE-small via BM25 hard-negative InfoNCE & evaluate held-out SciFact test."""
    torch.manual_seed(seed)
    save_dir = Path(
        output_dir or (Path.home() / ".cache" / "rag-bench" / "bge-scifact-contrastive")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load disjoint SciFact train and test splits (assert strict query separation)
    full_corpus, train_queries = load_beir_dataset(
        dataset_name="scifact",
        split="train",
        corpus_limit=0,
        query_limit=max_train_triples * 2,
    )
    eval_docs, test_queries = load_beir_dataset(
        dataset_name="scifact",
        split="test",
        corpus_limit=eval_corpus_limit,
        query_limit=eval_query_limit,
    )
    test_qids = {q.query_id for q in test_queries}
    clean_train = [q for q in train_queries if q.query_id not in test_qids]

    triples = mine_bm25_hard_negatives(
        train_queries=clean_train,
        corpus_docs=full_corpus,
        exclude_query_ids=test_qids,
        max_triples=max_train_triples,
    )
    if not triples:
        raise RuntimeError("No valid training triples mined from SciFact train split.")

    # 2. Evaluate zero-shot BGE baseline BEFORE fine-tuning
    eval_chunks: list[Chunk] = build_contextual_chunks(
        eval_docs, strategy=ChunkingStrategy.MARKDOWN
    )
    base_bi = HuggingFaceBiEncoder(model_name=model_name, batch_size=24)
    before_idx = HybridRagIndex(eval_chunks, embedder=base_bi)
    before_metrics = evaluate_index_on_queries(
        dataset="scifact",
        split="test",
        arm_name="BGE Zero-Shot",
        idx=before_idx,
        queries=test_queries,
        strategy=RetrievalStrategy.DENSE,
        corpus_docs=len(eval_docs),
    )

    # 3. Train top transformer blocks + pooler with InfoNCE + BM25 hard negatives
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    total_params = sum(p.numel() for p in model.parameters())
    for name, param in model.named_parameters():
        # Unfreeze top 2 BERT layers + pooler to preserve general semantics & fit CPU budget
        is_top = (
            "encoder.layer.4." in name
            or "encoder.layer.5." in name
            or "pooler." in name
        )
        param.requires_grad = is_top

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    query_prefix = "Represent this sentence for searching relevant passages: "
    losses: list[float] = []
    t0 = time.perf_counter()
    model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(len(triples)).tolist()
        for start in range(0, len(perm), batch_size):
            batch_idx = perm[start : start + batch_size]
            if len(batch_idx) < 2:
                continue
            q_texts = [f"{query_prefix}{triples[i].query}" for i in batch_idx]
            pos_texts = [triples[i].positive_text for i in batch_idx]
            neg_texts = [triples[i].hard_negative_text for i in batch_idx]

            q_emb = _encode_cls_normalized(model, tokenizer, q_texts, max_length=96)
            pos_emb = _encode_cls_normalized(model, tokenizer, pos_texts, max_length=160)
            neg_emb = _encode_cls_normalized(model, tokenizer, neg_texts, max_length=160)

            keys = torch.cat([pos_emb, neg_emb], dim=0)  # [2B, H]
            logits = torch.matmul(q_emb, keys.T) / temperature  # [B, 2B]
            targets = torch.arange(len(batch_idx), dtype=torch.long)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

    train_sec = round(time.perf_counter() - t0, 2)
    model.eval()
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # 4. Evaluate fine-tuned encoder on held-out SciFact test split
    ft_bi = HuggingFaceBiEncoder(model_name=str(save_dir), batch_size=24, use_query_prefix=True)
    after_idx = HybridRagIndex(eval_chunks, embedder=ft_bi)
    after_metrics = evaluate_index_on_queries(
        dataset="scifact",
        split="test",
        arm_name="BGE Contrastive Fine-Tuned",
        idx=after_idx,
        queries=test_queries,
        strategy=RetrievalStrategy.DENSE,
        corpus_docs=len(eval_docs),
    )

    return ContrastiveFinetuneReport(
        base_model=model_name,
        output_dir=str(save_dir),
        train_triples=len(triples),
        epochs=epochs,
        trainable_params=trainable_params,
        total_params=total_params,
        initial_infonce_loss=round(losses[0], 4),
        final_infonce_loss=round(losses[-1], 4),
        train_sec=train_sec,
        eval_corpus_docs=len(eval_docs),
        eval_queries=len(test_queries),
        before_recall_at_1=before_metrics.recall_at_1,
        before_recall_at_10=before_metrics.recall_at_10,
        before_mrr_at_10=before_metrics.mrr_at_10,
        before_ndcg_at_10=before_metrics.ndcg_at_10,
        after_recall_at_1=after_metrics.recall_at_1,
        after_recall_at_10=after_metrics.recall_at_10,
        after_mrr_at_10=after_metrics.mrr_at_10,
        after_ndcg_at_10=after_metrics.ndcg_at_10,
        ndcg_delta=round(after_metrics.ndcg_at_10 - before_metrics.ndcg_at_10, 4),
        mrr_delta=round(after_metrics.mrr_at_10 - before_metrics.mrr_at_10, 4),
    )


__all__ = [
    "ContrastiveFinetuneReport",
    "HardNegativeTriple",
    "finetune_bge_contrastive",
    "mine_bm25_hard_negatives",
]
