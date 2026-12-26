"""Typed schemas and configuration for RAG Bench."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkingStrategy(StrEnum):
    """Document chunking strategies compared in benchmarks."""

    FIXED = "fixed"
    MARKDOWN = "markdown"
    SEMANTIC = "semantic"


class RetrievalStrategy(StrEnum):
    """Retrieval & reranking pipeline modes."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RRF_RERANK = "hybrid_rrf_rerank"
    GRAPH_HYBRID_RRF = "graph_hybrid_rrf"
    COLBERT_MAXSIM = "colbert_maxsim"
    NEURAL_COLBERT_MAXSIM = "neural_colbert_maxsim"
    NEURAL_BGE_CROSSENCODER = "neural_bge_crossencoder"
    CONTEXTUAL_HYDE_CROSSENCODER = "contextual_hyde_crossencoder"


class Document(BaseModel):
    """Source document ingested into the index."""

    doc_id: str
    title: str
    content: str
    source: str = "docs"
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Indexed document chunk with structural breadcrumb metadata."""

    chunk_id: str
    doc_id: str
    title: str
    heading_path: str = ""
    text: str
    token_estimate: int


class RetrievedChunk(BaseModel):
    """Scored chunk returned by retrieval or reranking."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    """Verified inline citation linking answer claim to source chunk."""

    chunk_id: str
    doc_id: str
    heading_path: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    """End-to-end RAG answer with citations, groundedness score, and cache telemetry."""

    query: str
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    faithfulness_score: float = 1.0
    unsupported_claims: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float = 0.0
    latency_ms: float = 0.0
    strategy: str = "hybrid_rrf_rerank"


class EvalQuery(BaseModel):
    """Labeled benchmark query with relevant doc IDs and answerability expectation."""

    query_id: str
    query: str
    relevant_doc_ids: list[str]
    expected_keywords: list[str] = Field(default_factory=list)
    answerable: bool = True
    category: str = "technical"


class BenchmarkArmSummary(BaseModel):
    """Aggregated IR + groundedness + latency metrics for a RAG pipeline configuration."""

    arm_name: str
    chunking: ChunkingStrategy
    retrieval: RetrievalStrategy
    total_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    mean_faithfulness: float
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float


class RagSettings(BaseSettings):
    """Environment configuration for RAG Bench."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    provider: Literal["local", "local_hf", "openai"] = "local"
    local_llm_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    cache_threshold: float = 0.90
    cache_ttl_sec: float = 3600.0
    cache_max_entries: int = 256
    db_path: str = ".rag_runs/rag.db"
    embedder_backend: Literal["local", "bge"] = "local"
    bge_model: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    redis_url: str | None = None
    pgvector_dsn: str | None = None
    api_key: str | None = None
    rate_limit_rpm: int = 240
    redact_pii_enabled: bool = True
    allowed_ingest_root: str | None = None
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "http://127.0.0.1:8001",
            "http://localhost:8001",
        ]
    )


@lru_cache(maxsize=1)
def get_settings() -> RagSettings:
    """Return cached RAG settings."""
    return RagSettings()
