"""Full-corpus BeIR/SciFact (5,183 docs x 300 queries) BM25 + BGE + CrossEncoder fusion study."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from rag_bench.beir_multi import load_beir_dataset
from rag_bench.beir_scifact import _ndcg_at_k
from rag_bench.contextual import build_contextual_chunks
from rag_bench.models import ChunkingStrategy
from rag_bench.neural_models import HuggingFaceBiEncoder, HuggingFaceCrossEncoder
from rag_bench.retrieval import HybridRagIndex
from rag_bench.text_utils import tokenize


def _score_rankings(
    ranked_lists: list[list[str]],
    gold_sets: list[set[str]],
) -> dict[str, float]:
    r1s: list[float] = []
    r3s: list[float] = []
    r10s: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    for ranked, rel in zip(ranked_lists, gold_sets, strict=True):
        r1s.append(len(set(ranked[:1]) & rel) / max(1, len(rel)))
        r3s.append(len(set(ranked[:3]) & rel) / max(1, len(rel)))
        r10s.append(len(set(ranked[:10]) & rel) / max(1, len(rel)))
        mrrs.append(
            next((1.0 / rank for rank, did in enumerate(ranked[:10], 1) if did in rel), 0.0)
        )
        ndcgs.append(_ndcg_at_k(ranked, rel, 10))
    return {
        "recall_at_1": round(float(np.mean(r1s)), 4),
        "recall_at_3": round(float(np.mean(r3s)), 4),
        "recall_at_10": round(float(np.mean(r10s)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fusion_study.csv"
    md_path = out_dir / "fusion_study.md"

    docs, queries = load_beir_dataset(
        dataset_name="scifact",
        split="test",
        corpus_limit=0,
        query_limit=0,
    )
    chunks = build_contextual_chunks(docs, strategy=ChunkingStrategy.MARKDOWN)
    doc_ids = [ch.doc_id for ch in chunks]
    texts = [f"{ch.title} {ch.heading_path}\n{ch.text}" for ch in chunks]
    gold_sets = [set(q.relevant_doc_ids) for q in queries]

    # 1. Print Full-Corpus Contextual BM25 baseline nDCG@10 first
    bm25_idx = HybridRagIndex(chunks)
    bm25_mats = [bm25_idx._bm25_scores(tokenize(q.query)) for q in queries]
    bm25_rankings: list[list[str]] = []
    for scores in bm25_mats:
        top = np.argsort(-np.asarray(scores))[:25]
        seen: list[str] = []
        for idx in top:
            did = doc_ids[int(idx)]
            if did not in seen:
                seen.append(did)
        bm25_rankings.append(seen[:10])
    bm25_metrics = _score_rankings(bm25_rankings, gold_sets)
    print(
        f"Full SciFact BM25 Baseline ({len(docs)} docs x {len(queries)} queries): "
        f"nDCG@10={bm25_metrics['ndcg_at_10']:.4f} | "
        f"MRR@10={bm25_metrics['mrr_at_10']:.4f} | "
        f"R@1={bm25_metrics['recall_at_1']:.4f} | R@10={bm25_metrics['recall_at_10']:.4f}",
        flush=True,
    )

    rows: list[dict[str, object]] = [
        {
            "dataset": "scifact_full",
            "corpus_docs": len(docs),
            "num_queries": len(queries),
            "arm_name": "Contextual BM25",
            "ce_weight": 0.0,
            "bm25_weight": 1.0,
            "dense_weight": 0.0,
            **bm25_metrics,
        }
    ]

    # 2. Precompute Zero-Shot BGE & Optional Fine-Tuned BGE embeddings once
    bge_base = HuggingFaceBiEncoder("BAAI/bge-small-en-v1.5", batch_size=32)
    doc_embs_base = bge_base.fit_transform(texts)
    q_embs_base = np.vstack([bge_base.embed_query(q.query) for q in queries])
    base_sim_mat = q_embs_base @ doc_embs_base.T  # [Q, C]

    ft_dir = Path.home() / ".cache" / "rag-bench" / "bge-scifact-contrastive"
    has_ft = ft_dir.exists()
    ft_sim_mat: np.ndarray | None = None
    if has_ft:
        bge_ft = HuggingFaceBiEncoder(str(ft_dir), batch_size=32, use_query_prefix=True)
        doc_embs_ft = bge_ft.fit_transform(texts)
        q_embs_ft = np.vstack([bge_ft.embed_query(q.query) for q in queries])
        ft_sim_mat = q_embs_ft @ doc_embs_ft.T

    def _dense_only(sim_mat: np.ndarray, name: str) -> None:
        rankings: list[list[str]] = []
        for qi in range(len(queries)):
            top = np.argsort(-sim_mat[qi])[:25]
            seen: list[str] = []
            for idx in top:
                did = doc_ids[int(idx)]
                if did not in seen:
                    seen.append(did)
            rankings.append(seen[:10])
        m = _score_rankings(rankings, gold_sets)
        rows.append(
            {
                "dataset": "scifact_full",
                "corpus_docs": len(docs),
                "num_queries": len(queries),
                "arm_name": name,
                "ce_weight": 0.0,
                "bm25_weight": 0.0,
                "dense_weight": 1.0,
                **m,
            }
        )

    def _rrf_pair(sim_mat: np.ndarray, name: str, k_val: int) -> None:
        rankings: list[list[str]] = []
        for qi in range(len(queries)):
            b_arr = np.asarray(bm25_mats[qi])
            d_arr = sim_mat[qi]
            b_top = np.argsort(-b_arr)[:80]
            d_top = np.argsort(-d_arr)[:80]
            fused: dict[int, float] = {}
            for r, idx in enumerate(b_top, 1):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k_val + r)
            for r, idx in enumerate(d_top, 1):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k_val + r)
            ordered = sorted(fused, key=lambda idx: -fused[idx])
            seen: list[str] = []
            for idx in ordered:
                did = doc_ids[idx]
                if did not in seen:
                    seen.append(did)
            rankings.append(seen[:10])
        m = _score_rankings(rankings, gold_sets)
        rows.append(
            {
                "dataset": "scifact_full",
                "corpus_docs": len(docs),
                "num_queries": len(queries),
                "arm_name": name,
                "ce_weight": 0.0,
                "bm25_weight": 0.5,
                "dense_weight": 0.5,
                **m,
            }
        )

    _dense_only(base_sim_mat, "BGE Zero-Shot Dense")
    _rrf_pair(base_sim_mat, "Hybrid RRF (BM25 + BGE Zero-Shot, k=60)", 60)
    _rrf_pair(base_sim_mat, "Hybrid RRF (BM25 + BGE Zero-Shot, k=20)", 20)
    if ft_sim_mat is not None:
        _dense_only(ft_sim_mat, "BGE Hard-Neg Fine-Tuned Dense")
        _rrf_pair(ft_sim_mat, "Hybrid RRF (BM25 + BGE Fine-Tuned, k=60)", 60)

    # 3. Precompute MS-MARCO CrossEncoder logits ONCE over top-35 union candidates per query
    ce = HuggingFaceCrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=32)
    pools: list[list[int]] = []
    ce_scores_list: list[list[float]] = []
    for qi, q in enumerate(queries):
        b_top = np.argsort(-np.asarray(bm25_mats[qi]))[:25].tolist()
        d_top = np.argsort(-base_sim_mat[qi])[:25].tolist()
        pool = list(dict.fromkeys([*b_top, *d_top]))[:35]
        pools.append(pool)
        ce_scores_list.append(ce.score_pairs([(q.query, texts[idx]) for idx in pool]))

    def _sweep_ce_fusion(
        sim_mat: np.ndarray, w_ce: float, w_bm25: float, w_dense: float, label: str
    ) -> None:
        rankings: list[list[str]] = []
        for qi, pool in enumerate(pools):
            max_bm25 = max([bm25_mats[qi][idx] for idx in pool] + [1e-6])
            scored: list[tuple[float, str]] = []
            for idx, logit in zip(pool, ce_scores_list[qi], strict=True):
                ce_prob = float(1.0 / (1.0 + np.exp(-logit)))
                lex_norm = bm25_mats[qi][idx] / max_bm25
                dense_norm = max(0.0, float(sim_mat[qi][idx]))
                score = w_ce * ce_prob + w_bm25 * lex_norm + w_dense * dense_norm
                scored.append((score, doc_ids[idx]))
            scored.sort(key=lambda x: -x[0])
            seen: list[str] = []
            for _, did in scored:
                if did not in seen:
                    seen.append(did)
            rankings.append(seen[:10])
        m = _score_rankings(rankings, gold_sets)
        rows.append(
            {
                "dataset": "scifact_full",
                "corpus_docs": len(docs),
                "num_queries": len(queries),
                "arm_name": label,
                "ce_weight": w_ce,
                "bm25_weight": w_bm25,
                "dense_weight": w_dense,
                **m,
            }
        )

    _sweep_ce_fusion(base_sim_mat, 1.0, 0.0, 0.0, "MS-MARCO CrossEncoder Only")
    _sweep_ce_fusion(base_sim_mat, 0.60, 0.25, 0.15, "Fusion (CE=0.60, BM25=0.25, BGE=0.15)")
    _sweep_ce_fusion(base_sim_mat, 0.45, 0.35, 0.20, "Fusion (CE=0.45, BM25=0.35, BGE=0.20)")
    _sweep_ce_fusion(base_sim_mat, 0.30, 0.50, 0.20, "Fusion (CE=0.30, BM25=0.50, BGE=0.20)")
    if ft_sim_mat is not None:
        _sweep_ce_fusion(ft_sim_mat, 0.45, 0.35, 0.20, "Fusion (CE=0.45, BM25=0.35, BGE-FT=0.20)")

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Full-Corpus BeIR/SciFact Fusion Study (`5,183` Docs x `300` Test Queries)",
        "",
        f"- **Full SciFact Contextual BM25 nDCG@10:** `{bm25_metrics['ndcg_at_10']:.4f}`",
        "",
        "| Arm | CE | BM25 | Dense | R@1 | R@3 | R@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['arm_name']} | {r['ce_weight']:.2f} | {r['bm25_weight']:.2f} | "
            f"{r['dense_weight']:.2f} | {r['recall_at_1']:.4f} | {r['recall_at_3']:.4f} | "
            f"{r['recall_at_10']:.4f} | {r['mrr_at_10']:.4f} | **{r['ndcg_at_10']:.4f}** |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved CSV -> {csv_path}")


if __name__ == "__main__":
    main()
