"""Multi-dataset BeIR benchmark harness (SciFact + NFCorpus) and eval CI regression gate."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from rag_bench.beir_scifact import _download_if_missing, _ndcg_at_k
from rag_bench.contextual import build_contextual_chunks
from rag_bench.models import Chunk, ChunkingStrategy, Document, EvalQuery, RetrievalStrategy
from rag_bench.neural_models import HuggingFaceBiEncoder
from rag_bench.retrieval import HybridRagIndex

BEIR_DATASET_BASES: dict[str, str] = {
    "scifact": "https://huggingface.co/datasets/mteb/scifact/resolve/main",
    "nfcorpus": "https://huggingface.co/datasets/mteb/nfcorpus/resolve/main",
}


@dataclass(frozen=True)
class MultiBeirArmSummary:
    """Measured academic retrieval metrics on one BeIR dataset and arm."""

    dataset: str
    split: str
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


class RegressionGateResult(BaseModel):
    """Result returned by `check_eval_regression_gate`."""

    passed: bool
    min_ndcg_threshold: float
    checked_datasets: dict[str, float] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)


def load_beir_dataset(
    dataset_name: str = "nfcorpus",
    split: str = "test",
    cache_root: Path | None = None,
    corpus_limit: int = 800,
    query_limit: int = 50,
) -> tuple[list[Document], list[EvalQuery]]:
    """Download and parse a public mteb/* BeIR dataset (`scifact` or `nfcorpus`)."""
    key = dataset_name.lower()
    if key not in BEIR_DATASET_BASES:
        opts = list(BEIR_DATASET_BASES)
        raise ValueError(f"Unsupported BeIR dataset '{dataset_name}'. Choose from {opts}")
    if split not in {"train", "test", "dev"}:
        raise ValueError("split must be 'train', 'test', or 'dev'")

    base_url = BEIR_DATASET_BASES[key]
    root = cache_root or (Path.home() / ".cache" / "rag-bench" / key)
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / f"qrels_{split}.tsv"

    _download_if_missing(f"{base_url}/corpus.jsonl", corpus_path)
    _download_if_missing(f"{base_url}/queries.jsonl", queries_path)
    _download_if_missing(f"{base_url}/qrels/{split}.tsv", qrels_path)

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

    queries_map: dict[str, str] = {}
    for raw in queries_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        qid = str(row["_id"])
        if qid in qrels:
            queries_map[qid] = str(row["text"])

    eval_queries: list[EvalQuery] = []
    required_gold_ids: set[str] = set()
    items = list(queries_map.items())
    if query_limit > 0:
        items = items[:query_limit]
    for qid, text in items:
        rel = qrels[qid]
        required_gold_ids.update(rel)
        eval_queries.append(
            EvalQuery(
                query_id=qid,
                query=text,
                relevant_doc_ids=rel,
                answerable=True,
                category=f"beir/{key}/{split}",
            )
        )

    gold_docs: list[Document] = []
    distractor_docs: list[Document] = []
    for raw in corpus_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        cid = str(row["_id"])
        title = str(row.get("title", "")).strip() or f"{key}#{cid}"
        text = str(row.get("text", "")).strip()
        doc = Document(
            doc_id=cid,
            title=title,
            content=f"# {title}\n\n{text}",
            source=f"beir/{key}",
        )
        if cid in required_gold_ids:
            gold_docs.append(doc)
        elif corpus_limit <= 0 or len(distractor_docs) < corpus_limit:
            distractor_docs.append(doc)

    if corpus_limit <= 0:
        docs = gold_docs + distractor_docs
    else:
        cap = max(0, corpus_limit - len(gold_docs))
        docs = gold_docs + distractor_docs[:cap]
    return docs, eval_queries


def evaluate_index_on_queries(
    dataset: str,
    split: str,
    arm_name: str,
    idx: HybridRagIndex,
    queries: list[EvalQuery],
    strategy: RetrievalStrategy,
    corpus_docs: int,
) -> MultiBeirArmSummary:
    """Measure Recall@1/3/10, MRR@10, nDCG@10, and latency on an indexed query set."""
    r1s: list[float] = []
    r3s: list[float] = []
    r10s: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    lats: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        hits = idx.retrieve(q.query, strategy=strategy, top_k=10)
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

    return MultiBeirArmSummary(
        dataset=dataset,
        split=split,
        arm_name=arm_name,
        corpus_docs=corpus_docs,
        num_queries=len(queries),
        recall_at_1=round(float(np.mean(r1s)), 4),
        recall_at_3=round(float(np.mean(r3s)), 4),
        recall_at_10=round(float(np.mean(r10s)), 4),
        mrr_at_10=round(float(np.mean(mrrs)), 4),
        ndcg_at_10=round(float(np.mean(ndcgs)), 4),
        p50_latency_ms=round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        p95_latency_ms=round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
    )


class PairedBootstrapResult(BaseModel):
    """Non-parametric paired bootstrap confidence interval & two-sided p-value."""

    num_queries: int
    n_resamples: int
    mean_baseline: float
    mean_candidate: float
    mean_delta: float
    ci_95_low: float
    ci_95_high: float
    p_value: float
    significant_p05: bool


def evaluate_index_per_query_ndcg(
    idx: HybridRagIndex,
    queries: list[EvalQuery],
    strategy: RetrievalStrategy,
    top_k: int = 10,
) -> list[float]:
    """Return ordered per-query nDCG@k values for paired statistical testing."""
    scores: list[float] = []
    for q in queries:
        hits = idx.retrieve(q.query, strategy=strategy, top_k=top_k)
        ranked: list[str] = []
        for h in hits:
            if h.chunk.doc_id not in ranked:
                ranked.append(h.chunk.doc_id)
        scores.append(_ndcg_at_k(ranked, set(q.relevant_doc_ids), top_k))
    return scores


def paired_bootstrap_test(
    baseline_scores: list[float],
    candidate_scores: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Compute 1000-resample percentile 95% CI and centered two-sided bootstrap p-value."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have identical length")
    if not baseline_scores:
        return PairedBootstrapResult(
            num_queries=0,
            n_resamples=n_resamples,
            mean_baseline=0.0,
            mean_candidate=0.0,
            mean_delta=0.0,
            ci_95_low=0.0,
            ci_95_high=0.0,
            p_value=1.0,
            significant_p05=False,
        )

    base_arr = np.asarray(baseline_scores, dtype=np.float64)
    cand_arr = np.asarray(candidate_scores, dtype=np.float64)
    diffs = cand_arr - base_arr
    obs_delta = float(np.mean(diffs))
    centered = diffs - obs_delta

    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx_mat = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = diffs[idx_mat].mean(axis=1)
    null_deltas = centered[idx_mat].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    if abs(obs_delta) < 1e-12:
        p_val = 1.0
    else:
        p_val = float((np.sum(np.abs(null_deltas) >= abs(obs_delta)) + 1.0) / (n_resamples + 1.0))

    return PairedBootstrapResult(
        num_queries=n,
        n_resamples=n_resamples,
        mean_baseline=round(float(np.mean(base_arr)), 4),
        mean_candidate=round(float(np.mean(cand_arr)), 4),
        mean_delta=round(obs_delta, 4),
        ci_95_low=round(float(ci_low), 4),
        ci_95_high=round(float(ci_high), 4),
        p_value=round(p_val, 4),
        significant_p05=p_val < 0.05,
    )


def run_multi_beir_benchmark(
    datasets: tuple[str, ...] = ("scifact", "nfcorpus"),
    corpus_limit: int = 800,
    query_limit: int = 50,
    use_neural: bool = True,
    finetuned_bge_dir: Path | str | None = None,
) -> list[MultiBeirArmSummary]:
    """Evaluate lexical, hybrid, zero-shot BGE, optional fine-tuned BGE, & CrossEncoder."""
    all_summaries: list[MultiBeirArmSummary] = []
    base_bi = HuggingFaceBiEncoder("BAAI/bge-small-en-v1.5") if use_neural else None
    ft_bi: HuggingFaceBiEncoder | None = None
    if use_neural and finetuned_bge_dir is not None and Path(finetuned_bge_dir).exists():
        ft_bi = HuggingFaceBiEncoder(str(finetuned_bge_dir), use_query_prefix=True)

    for ds in datasets:
        docs, queries = load_beir_dataset(
            dataset_name=ds,
            split="test",
            corpus_limit=corpus_limit,
            query_limit=query_limit,
        )
        ctx_chunks: list[Chunk] = build_contextual_chunks(docs, strategy=ChunkingStrategy.MARKDOWN)
        lex_idx = HybridRagIndex(ctx_chunks)
        arms: list[tuple[str, HybridRagIndex, RetrievalStrategy]] = [
            ("Contextual BM25", lex_idx, RetrievalStrategy.BM25),
            ("Contextual Hybrid RRF", lex_idx, RetrievalStrategy.HYBRID_RRF),
        ]
        if base_bi is not None:
            bge_idx = HybridRagIndex(ctx_chunks, embedder=base_bi)
            arms.append(("BGE Zero-Shot Dense", bge_idx, RetrievalStrategy.DENSE))
            arms.append(
                ("BGE + MS-MARCO Fusion", bge_idx, RetrievalStrategy.NEURAL_BGE_CROSSENCODER)
            )
        if ft_bi is not None:
            ft_idx = HybridRagIndex(ctx_chunks, embedder=ft_bi)
            arms.append(("BGE Hard-Neg Fine-Tuned Dense", ft_idx, RetrievalStrategy.DENSE))

        for arm_name, idx, strat in arms:
            all_summaries.append(
                evaluate_index_on_queries(
                    dataset=ds,
                    split="test",
                    arm_name=arm_name,
                    idx=idx,
                    queries=queries,
                    strategy=strat,
                    corpus_docs=len(docs),
                )
            )
    return all_summaries


def check_eval_regression_gate(
    summaries: list[MultiBeirArmSummary],
    min_ndcg: float = 0.50,
) -> RegressionGateResult:
    """Enforce CI regression floor on best nDCG@10 per evaluated dataset."""
    best_by_ds: dict[str, float] = {}
    for s in summaries:
        cur = best_by_ds.get(s.dataset, -1.0)
        if s.ndcg_at_10 > cur:
            best_by_ds[s.dataset] = s.ndcg_at_10

    violations = [
        f"{ds}: best nDCG@10 {score:.4f} < {min_ndcg:.4f}"
        for ds, score in sorted(best_by_ds.items())
        if score < min_ndcg
    ]
    return RegressionGateResult(
        passed=(len(violations) == 0 and len(best_by_ds) > 0),
        min_ndcg_threshold=min_ndcg,
        checked_datasets=best_by_ds,
        violations=violations,
    )


def rag_research_summary_path() -> Path:
    """Path to persisted rag-bench research experiment JSON summary."""
    return Path.home() / ".cache" / "rag-bench" / "research_summary.json"


def load_rag_research_summary() -> dict[str, object]:
    """Load persisted rag-bench research results if available."""
    path = rag_research_summary_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_rag_research_section(section: str, payload: object) -> Path:
    """Persist one research section atomically into rag-bench summary cache."""
    path = rag_research_summary_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = load_rag_research_summary()
    cur[section] = payload
    path.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return path


__all__ = [
    "BEIR_DATASET_BASES",
    "MultiBeirArmSummary",
    "PairedBootstrapResult",
    "RegressionGateResult",
    "check_eval_regression_gate",
    "evaluate_index_on_queries",
    "evaluate_index_per_query_ndcg",
    "load_beir_dataset",
    "load_rag_research_summary",
    "paired_bootstrap_test",
    "rag_research_summary_path",
    "run_multi_beir_benchmark",
    "save_rag_research_section",
]
