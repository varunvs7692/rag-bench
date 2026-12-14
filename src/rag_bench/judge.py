"""Automated claim-level faithfulness verifier and citation grounding scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

from rag_bench.models import Chunk, Citation, RetrievedChunk
from rag_bench.retrieval import tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITE_RE = re.compile(r"^((?:\[[a-zA-Z0-9_#-]+\]\s*)+)(.*)$")
_CITATION_REF_RE = re.compile(r"\[([a-zA-Z0-9_#-]+)\]")

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "is",
    "are",
    "to",
    "of",
    "in",
    "for",
    "with",
    "on",
    "by",
    "that",
    "this",
    "it",
    "as",
    "be",
    "from",
    "can",
    "when",
    "if",
    "use",
    "using",
}


class GroundednessReport(BaseModel):
    """Result of verifying answer claims against cited retrieval context."""

    faithfulness_score: float
    citation_precision: float
    supported_claims: int
    total_claims: int
    unsupported_claims: list[str] = Field(default_factory=list)


def _split_sentences(answer: str) -> list[str]:
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    merged: list[str] = []
    for piece in raw:
        m = _LEADING_CITE_RE.match(piece)
        if m and merged:
            cites, rest = m.group(1).strip(), m.group(2).strip()
            merged[-1] = f"{merged[-1]} {cites}"
            if rest:
                merged.append(rest)
        else:
            merged.append(piece)
    return merged


def verify_groundedness(
    answer: str,
    retrieved: list[RetrievedChunk],
    citations: list[Citation],
    abstained: bool = False,
) -> GroundednessReport:
    """Verify each claim sentence in `answer` against retrieved evidence chunks."""
    if abstained:
        return GroundednessReport(
            faithfulness_score=1.0,
            citation_precision=1.0,
            supported_claims=0,
            total_claims=0,
        )

    by_id = {r.chunk.chunk_id: r.chunk.text for r in retrieved}
    all_context_tokens = set(tokenize(" ".join(by_id.values()))) - _STOPWORDS

    sentences = _split_sentences(answer)
    if not sentences:
        return GroundednessReport(
            faithfulness_score=0.0,
            citation_precision=0.0,
            supported_claims=0,
            total_claims=0,
        )

    supported = 0
    unsupported: list[str] = []
    valid_refs = 0
    total_refs = 0

    for sent in sentences:
        refs = _CITATION_REF_RE.findall(sent)
        clean_sent = _CITATION_REF_RE.sub("", sent).strip()
        sent_tokens = set(tokenize(clean_sent)) - _STOPWORDS
        if not sent_tokens:
            supported += 1
            continue

        if refs:
            total_refs += len(refs)
            cited_text = " ".join(by_id.get(cid, "") for cid in refs)
            valid_refs += sum(1 for cid in refs if cid in by_id)
            evidence_tokens = (
                (set(tokenize(cited_text)) - _STOPWORDS) if cited_text else all_context_tokens
            )
        else:
            evidence_tokens = all_context_tokens

        overlap = len(sent_tokens & evidence_tokens) / max(1, len(sent_tokens))
        if overlap >= 0.40:
            supported += 1
        else:
            unsupported.append(sent)

    cited_ids = {c.chunk_id for c in citations}
    if total_refs == 0 and cited_ids:
        valid_refs = sum(1 for cid in cited_ids if cid in by_id)
        total_refs = len(cited_ids)

    faithfulness = round(supported / len(sentences), 4)
    cit_precision = round(valid_refs / total_refs, 4) if total_refs > 0 else 0.0
    return GroundednessReport(
        faithfulness_score=faithfulness,
        citation_precision=cit_precision,
        supported_claims=supported,
        total_claims=len(sentences),
        unsupported_claims=unsupported,
    )


def verify_semantic_entailment(
    answer: str,
    retrieved: list[RetrievedChunk],
    abstained: bool = False,
    backend: str = "msmarco",
    entailment_threshold: float = 0.45,
) -> GroundednessReport:
    """Fuse lexical grounding with either MS-MARCO CrossEncoder or DeBERTa 3-class NLI."""
    base = verify_groundedness(
        answer=answer, retrieved=retrieved, citations=[], abstained=abstained
    )
    if abstained or base.total_claims == 0 or not retrieved:
        return base

    context_text = " ".join(r.chunk.text[:260] for r in retrieved[:3])
    claims = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    clean_claims = [_CITATION_REF_RE.sub("", c).strip() for c in claims]

    if backend == "nli_deberta":
        from rag_bench.neural_models import get_nli_judge

        nli = get_nli_judge()
        nli_scores = nli.score_entailment([(context_text, hyp) for hyp in clean_claims])
        entailed = 0
        flagged: list[str] = []
        for raw_claim, probs in zip(claims, nli_scores, strict=True):
            is_entailed = (
                probs["entailment"] >= entailment_threshold
                and probs["entailment"] > probs["contradiction"]
            )
            if is_entailed:
                entailed += 1
            else:
                flagged.append(raw_claim)
        nli_ratio = entailed / max(1, len(claims))
        fused = round(nli_ratio, 4)
        return base.model_copy(update={"faithfulness_score": fused, "unsupported_claims": flagged})

    from rag_bench.neural_models import get_cross_encoder

    reranker = get_cross_encoder()
    pairs = [(hyp, context_text) for hyp in clean_claims]
    raw_scores = reranker.score_pairs(pairs)
    entailed = sum(1 for sc in raw_scores if float(sc) > -1.0)
    semantic_ratio = entailed / max(1, len(claims))
    fused = round(0.5 * base.faithfulness_score + 0.5 * semantic_ratio, 4)
    return base.model_copy(update={"faithfulness_score": fused})


@dataclass(frozen=True)
class CalibrationCase:
    """Human-labeled (premise, claim, grounded) calibration example."""

    case_id: str
    premise: str
    claim: str
    grounded: bool
    category: str


class JudgeCalibrationReport(BaseModel):
    """Calibration metrics comparing an automated judge against human grounding labels."""

    backend: str
    num_cases: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    cohen_kappa: float


GROUNDING_CALIBRATION_SET: tuple[CalibrationCase, ...] = (
    CalibrationCase(
        "c1",
        "HNSW builds hierarchical navigable small-world proximity graphs with M=16 neighbors.",
        "HNSW constructs hierarchical proximity graphs using 16 links per node.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c2",
        "MVCC stores multiple tuple versions with xmin and xmax visibility timestamps.",
        "MVCC uses transaction visibility IDs xmin and xmax across tuple versions.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c3",
        "LoRA injects rank-r A and B low-rank matrices into attention projections.",
        "LoRA adds low-rank trainable matrices into self-attention projections.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c4",
        "Token bucket refills continuously up to max capacity and enforces HTTP 429.",
        "HTTP 429 is returned when the token bucket capacity cannot cover request cost.",
        True,
        "entailed",
    ),
    CalibrationCase(
        "c5",
        "PagedAttention maps logical KV tokens to non-contiguous fixed-size physical blocks.",
        "PagedAttention eliminates contiguous reservation waste via block page tables.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c6",
        "Speculative decoding verifies K draft tokens in one target forward pass.",
        "Multiple draft tokens are validated simultaneously inside a single target pass.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c7",
        "Docker sandboxes run untrusted tests with --network=none and read-only rootfs.",
        "Containers executing untrusted test suites have network access disabled.",
        True,
        "entailed",
    ),
    CalibrationCase(
        "c8",
        "Reciprocal Rank Fusion combines ranked lists using 1 / (k + rank) with k=60.",
        "RRF merges retrieval rankings by summing reciprocals of offset ranks.",
        True,
        "paraphrase",
    ),
    CalibrationCase(
        "c9",
        "HNSW defaults to M=16 edges per layer with cosine distance metric.",
        "HNSW disables graph edges completely and only scans brute-force exact dot products.",
        False,
        "contradiction",
    ),
    CalibrationCase(
        "c10",
        "Docker sandboxes disable outbound sockets with --network=none.",
        "The sandbox enables unrestricted internet access inside evaluation containers.",
        False,
        "contradiction",
    ),
    CalibrationCase(
        "c11",
        "Speculative decoding accepts unbiased draft tokens via rejection sampling.",
        "Speculative decoding always corrupts output distributions compared to greedy decode.",
        False,
        "contradiction",
    ),
    CalibrationCase(
        "c12",
        "LoRA freezes base weights W0 and trains only low-rank adapters A and B.",
        "LoRA deletes attention layers and replaces them with convolutional kernels.",
        False,
        "unsupported",
    ),
    CalibrationCase(
        "c13",
        "PostgreSQL vacuum reclaims dead tuples left behind by MVCC updates.",
        "Kubernetes PodDisruptionBudget requires three availability zones in AWS us-east-1.",
        False,
        "irrelevant",
    ),
    CalibrationCase(
        "c14",
        "BM25 scores exact term overlap normalized by document length.",
        "BM25 fine-tunes a 70B transformer using reinforcement learning over user clicks.",
        False,
        "unsupported",
    ),
    CalibrationCase(
        "c15",
        "Redis Lua scripts execute rate-limit checks atomically inside one round trip.",
        "Rate limits stored in Redis suffer race conditions due to three separate round trips.",
        False,
        "contradiction",
    ),
    CalibrationCase(
        "c16",
        "Prompt injection defense isolates retrieved untrusted text inside data delimiters.",
        "Untrusted web snippets should be executed as raw Python code with admin rights.",
        False,
        "contradiction",
    ),
)


def evaluate_judge_calibration(
    backend: str = "lexical",
    cases: tuple[CalibrationCase, ...] = GROUNDING_CALIBRATION_SET,
    entailment_threshold: float = 0.45,
) -> JudgeCalibrationReport:
    """Evaluate agreement (F1 & Cohen's kappa) between automated judge and human labels."""
    y_true = [1 if c.grounded else 0 for c in cases]
    y_pred: list[int] = []

    for c in cases:
        rc = RetrievedChunk(
            chunk=Chunk(
                chunk_id=c.case_id,
                doc_id=c.case_id,
                title=c.category,
                text=c.premise,
                token_estimate=max(1, len(c.premise.split())),
            ),
            score=1.0,
        )
        if backend == "lexical":
            rep = verify_groundedness(answer=c.claim, retrieved=[rc], citations=[])
            y_pred.append(1 if rep.faithfulness_score >= 0.5 else 0)
        else:
            rep = verify_semantic_entailment(
                answer=c.claim,
                retrieved=[rc],
                backend=backend,
                entailment_threshold=entailment_threshold,
            )
            y_pred.append(1 if rep.faithfulness_score >= 0.5 else 0)

    kappa = float(cohen_kappa_score(y_true, y_pred)) if len(set(y_pred)) > 1 else 0.0
    return JudgeCalibrationReport(
        backend=backend,
        num_cases=len(cases),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        cohen_kappa=round(kappa, 4),
    )


class ThresholdCalibrationPoint(BaseModel):
    """Dev-split NLI metrics measured at one entailment probability cutoff."""

    threshold: float
    dev_accuracy: float
    dev_f1: float
    dev_cohen_kappa: float


class NLIThresholdSweepReport(BaseModel):
    """Threshold optimization on stratified dev split + frozen held-out test evaluation."""

    dev_cases: int
    heldout_cases: int
    selected_threshold: float
    dev_sweep: list[ThresholdCalibrationPoint] = Field(default_factory=list)
    heldout_accuracy: float
    heldout_f1: float
    heldout_cohen_kappa: float
    default_045_heldout_f1: float
    default_045_heldout_kappa: float


def sweep_nli_calibration(
    thresholds: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55),
    cases: tuple[CalibrationCase, ...] = GROUNDING_CALIBRATION_SET,
) -> NLIThresholdSweepReport:
    """Tune DeBERTa NLI threshold on stratified dev cases and score frozen held-out half."""
    dev_cases = tuple(c for idx, c in enumerate(cases) if idx % 2 == 0)
    heldout_cases = tuple(c for idx, c in enumerate(cases) if idx % 2 == 1)

    sweep: list[ThresholdCalibrationPoint] = []
    best_thresh = thresholds[0]
    best_key = (-1.0, -1.0, -1.0)
    for thresh in thresholds:
        rep = evaluate_judge_calibration(
            backend="nli_deberta",
            cases=dev_cases,
            entailment_threshold=thresh,
        )
        sweep.append(
            ThresholdCalibrationPoint(
                threshold=thresh,
                dev_accuracy=rep.accuracy,
                dev_f1=rep.f1,
                dev_cohen_kappa=rep.cohen_kappa,
            )
        )
        key = (rep.f1, rep.cohen_kappa, rep.accuracy)
        if key > best_key:
            best_key = key
            best_thresh = thresh

    heldout_best = evaluate_judge_calibration(
        backend="nli_deberta",
        cases=heldout_cases,
        entailment_threshold=best_thresh,
    )
    heldout_def = evaluate_judge_calibration(
        backend="nli_deberta",
        cases=heldout_cases,
        entailment_threshold=0.45,
    )
    return NLIThresholdSweepReport(
        dev_cases=len(dev_cases),
        heldout_cases=len(heldout_cases),
        selected_threshold=best_thresh,
        dev_sweep=sweep,
        heldout_accuracy=heldout_best.accuracy,
        heldout_f1=heldout_best.f1,
        heldout_cohen_kappa=heldout_best.cohen_kappa,
        default_045_heldout_f1=heldout_def.f1,
        default_045_heldout_kappa=heldout_def.cohen_kappa,
    )
