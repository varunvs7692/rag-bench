"""Calibration fixtures and report schemas for automated faithfulness judges."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field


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

__all__ = [
    "GROUNDING_CALIBRATION_SET",
    "CalibrationCase",
    "JudgeCalibrationReport",
    "NLIThresholdSweepReport",
    "ThresholdCalibrationPoint",
]
