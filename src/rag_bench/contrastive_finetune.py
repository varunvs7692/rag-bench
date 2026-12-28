"""BM25 hard-negative InfoNCE contrastive fine-tuning of BGE on disjoint train/test splits."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

from rag_bench.beir_multi import (
    MultiBeirArmSummary,
    PairedBootstrapResult,
    evaluate_index_on_queries,
    evaluate_index_per_query_ndcg,
    load_beir_dataset,
    paired_bootstrap_test,
)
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


def _select_trainable_params(model: Any) -> list[Any]:
    for name, param in model.named_parameters():
        # Unfreeze top 2 BERT layers + pooler to preserve general semantics & fit CPU budget
        is_top = (
            "encoder.layer.4." in name
            or "encoder.layer.5." in name
            or "pooler." in name
        )
        param.requires_grad = is_top
    return [p for p in model.parameters() if p.requires_grad]


def _train_contrastive_epoch_loop(
    model: Any,
    tokenizer: Any,
    triples: list[HardNegativeTriple],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
) -> tuple[list[float], int, int, float]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable = _select_trainable_params(model)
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
    return losses, trainable_params, total_params, train_sec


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
    negative_mode: Literal["hard_bm25", "random_inbatch"] = "hard_bm25",
    seed: int = 42,
) -> ContrastiveFinetuneReport:
    """Fine-tune BGE-small via InfoNCE & evaluate held-out SciFact with paired bootstrap CI."""
    torch.manual_seed(seed)
    default_sub = (
        "bge-scifact-contrastive"
        if negative_mode == "hard_bm25"
        else "bge-scifact-contrastive-random"
    )
    save_dir = Path(output_dir or (Path.home() / ".cache" / "rag-bench" / default_sub))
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
        negative_mode=negative_mode,
        seed=seed,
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
    before_per_q = evaluate_index_per_query_ndcg(
        idx=before_idx,
        queries=test_queries,
        strategy=RetrievalStrategy.DENSE,
    )

    # 3. Train top transformer blocks + pooler with InfoNCE + BM25 hard negatives
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    losses, trainable_params, total_params, train_sec = _train_contrastive_epoch_loop(
        model,
        tokenizer,
        triples,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        temperature=temperature,
    )
    model.eval()
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # 4. Evaluate fine-tuned encoder on held-out SciFact test split + 1000-resample bootstrap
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
    after_per_q = evaluate_index_per_query_ndcg(
        idx=after_idx,
        queries=test_queries,
        strategy=RetrievalStrategy.DENSE,
    )
    boot = paired_bootstrap_test(before_per_q, after_per_q, n_resamples=1000, seed=seed)

    return ContrastiveFinetuneReport(
        base_model=model_name,
        output_dir=str(save_dir),
        negative_mode=negative_mode,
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
        bootstrap_ci_95_low=boot.ci_95_low,
        bootstrap_ci_95_high=boot.ci_95_high,
        bootstrap_p_value=boot.p_value,
        significant_p05=boot.significant_p05,
    )


def run_contrastive_ablation(
    model_name: str = "BAAI/bge-small-en-v1.5",
    max_train_triples: int = 128,
    epochs: int = 2,
    scifact_corpus_limit: int = 0,
    scifact_query_limit: int = 0,
    nfcorpus_corpus_limit: int = 0,
    nfcorpus_query_limit: int = 100,
    seed: int = 42,
) -> ContrastiveAblationReport:
    """Controlled 3-arm ablation (Zero-Shot vs Random Neg vs BM25 Hard-Neg) across BEIR."""
    rand_dir = Path.home() / ".cache" / "rag-bench" / "bge-scifact-contrastive-random"
    hard_dir = Path.home() / ".cache" / "rag-bench" / "bge-scifact-contrastive"

    # Train matched models using minimal quick eval internally, then score identically below
    finetune_bge_contrastive(
        model_name=model_name,
        output_dir=rand_dir,
        max_train_triples=max_train_triples,
        epochs=epochs,
        eval_corpus_limit=200,
        eval_query_limit=20,
        negative_mode="random_inbatch",
        seed=seed,
    )
    finetune_bge_contrastive(
        model_name=model_name,
        output_dir=hard_dir,
        max_train_triples=max_train_triples,
        epochs=epochs,
        eval_corpus_limit=200,
        eval_query_limit=20,
        negative_mode="hard_bm25",
        seed=seed,
    )

    zs_bi = HuggingFaceBiEncoder(model_name=model_name, batch_size=24)
    rand_bi = HuggingFaceBiEncoder(model_name=str(rand_dir), batch_size=24, use_query_prefix=True)
    hard_bi = HuggingFaceBiEncoder(model_name=str(hard_dir), batch_size=24, use_query_prefix=True)

    # Evaluate on SciFact
    sf_docs, sf_queries = load_beir_dataset(
        dataset_name="scifact",
        split="test",
        corpus_limit=scifact_corpus_limit,
        query_limit=scifact_query_limit,
    )
    sf_chunks = build_contextual_chunks(sf_docs, strategy=ChunkingStrategy.MARKDOWN)
    sf_zs_idx = HybridRagIndex(sf_chunks, embedder=zs_bi)
    sf_rand_idx = HybridRagIndex(sf_chunks, embedder=rand_bi)
    sf_hard_idx = HybridRagIndex(sf_chunks, embedder=hard_bi)

    sf_zs_sum = evaluate_index_on_queries(
        "scifact", "test", "Zero-Shot BGE", sf_zs_idx, sf_queries, RetrievalStrategy.DENSE,
        len(sf_docs),
    )
    sf_rand_sum = evaluate_index_on_queries(
        "scifact", "test", "Random-Neg InfoNCE", sf_rand_idx, sf_queries, RetrievalStrategy.DENSE,
        len(sf_docs),
    )
    sf_hard_sum = evaluate_index_on_queries(
        "scifact", "test", "BM25 Hard-Neg InfoNCE", sf_hard_idx, sf_queries,
        RetrievalStrategy.DENSE, len(sf_docs),
    )

    sf_zs_pq = evaluate_index_per_query_ndcg(sf_zs_idx, sf_queries, RetrievalStrategy.DENSE)
    sf_rand_pq = evaluate_index_per_query_ndcg(sf_rand_idx, sf_queries, RetrievalStrategy.DENSE)
    sf_hard_pq = evaluate_index_per_query_ndcg(sf_hard_idx, sf_queries, RetrievalStrategy.DENSE)

    # Evaluate on NFCorpus (out-of-domain zero-shot transfer check)
    nf_docs, nf_queries = load_beir_dataset(
        dataset_name="nfcorpus",
        split="test",
        corpus_limit=nfcorpus_corpus_limit,
        query_limit=nfcorpus_query_limit,
    )
    nf_chunks = build_contextual_chunks(nf_docs, strategy=ChunkingStrategy.MARKDOWN)
    nf_zs_idx = HybridRagIndex(nf_chunks, embedder=zs_bi)
    nf_rand_idx = HybridRagIndex(nf_chunks, embedder=rand_bi)
    nf_hard_idx = HybridRagIndex(nf_chunks, embedder=hard_bi)

    nf_zs_sum = evaluate_index_on_queries(
        "nfcorpus", "test", "Zero-Shot BGE", nf_zs_idx, nf_queries, RetrievalStrategy.DENSE,
        len(nf_docs),
    )
    nf_rand_sum = evaluate_index_on_queries(
        "nfcorpus", "test", "Random-Neg InfoNCE", nf_rand_idx, nf_queries, RetrievalStrategy.DENSE,
        len(nf_docs),
    )
    nf_hard_sum = evaluate_index_on_queries(
        "nfcorpus", "test", "BM25 Hard-Neg InfoNCE", nf_hard_idx, nf_queries,
        RetrievalStrategy.DENSE, len(nf_docs),
    )

    nf_zs_pq = evaluate_index_per_query_ndcg(nf_zs_idx, nf_queries, RetrievalStrategy.DENSE)
    nf_rand_pq = evaluate_index_per_query_ndcg(nf_rand_idx, nf_queries, RetrievalStrategy.DENSE)
    nf_hard_pq = evaluate_index_per_query_ndcg(nf_hard_idx, nf_queries, RetrievalStrategy.DENSE)

    return ContrastiveAblationReport(
        scifact_docs=len(sf_docs),
        scifact_queries=len(sf_queries),
        nfcorpus_docs=len(nf_docs),
        nfcorpus_queries=len(nf_queries),
        train_triples=max_train_triples,
        epochs=epochs,
        zero_shot_scifact=sf_zs_sum,
        random_neg_scifact=sf_rand_sum,
        hard_neg_scifact=sf_hard_sum,
        zero_shot_nfcorpus=nf_zs_sum,
        random_neg_nfcorpus=nf_rand_sum,
        hard_neg_nfcorpus=nf_hard_sum,
        hard_vs_zeroshot_scifact=paired_bootstrap_test(sf_zs_pq, sf_hard_pq, seed=seed),
        hard_vs_random_scifact=paired_bootstrap_test(sf_rand_pq, sf_hard_pq, seed=seed),
        random_vs_zeroshot_scifact=paired_bootstrap_test(sf_zs_pq, sf_rand_pq, seed=seed),
        hard_vs_zeroshot_nfcorpus=paired_bootstrap_test(nf_zs_pq, nf_hard_pq, seed=seed),
        hard_vs_random_nfcorpus=paired_bootstrap_test(nf_rand_pq, nf_hard_pq, seed=seed),
        notes=[
            "Controlled 3-arm negative mining ablation on identical train triples & seed.",
            "Statistical significance tested via 1000-resample paired bootstrap on per-query nDCG.",
        ],
    )


__all__ = [
    "ContrastiveAblationReport",
    "ContrastiveFinetuneReport",
    "HardNegativeTriple",
    "finetune_bge_contrastive",
    "mine_bm25_hard_negatives",
    "run_contrastive_ablation",
]
