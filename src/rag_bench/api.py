"""FastAPI gateway serving hybrid RAG queries, semantic cache telemetry, and benchmarks."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from rag_bench.beir_multi import load_rag_research_summary, run_multi_beir_benchmark
from rag_bench.beir_scifact import run_scifact_benchmark
from rag_bench.cache import SemanticCache
from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_eval_queries, get_sample_corpus
from rag_bench.crag import CorrectiveRagAgent, CRAGTrace
from rag_bench.evals import render_rag_benchmark_markdown, run_rag_benchmark
from rag_bench.generator import GroundedRagPipeline
from rag_bench.ingest import SUPPORTED_SUFFIXES, ingest_path
from rag_bench.judge import evaluate_judge_calibration
from rag_bench.models import (
    Chunk,
    ChunkingStrategy,
    Document,
    QueryResponse,
    RagSettings,
    RetrievalStrategy,
    get_settings,
)
from rag_bench.multimodal import ingest_image_document
from rag_bench.retrieval import Embedder, HybridRagIndex
from rag_bench.router import QueryRouteDecision, route_query
from rag_bench.security_metrics import RagPrometheusRegistry, RagSecurityMiddleware, redact_pii
from rag_bench.store import RagSqliteStore

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_BLOCKED_INGEST_PATTERNS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".env",
    ".git/",
    "id_rsa",
    "id_ed25519",
    ".pem",
    ".key",
    "/etc/",
    "/root/",
    "credentials",
)
_BLOCKED_PATH_PARTS = frozenset({".git", ".ssh", ".aws", ".gnupg", ".env"})
ALLOWED_UPLOAD_SUFFIXES = SUPPORTED_SUFFIXES | {".png", ".jpg", ".jpeg"}
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _check_sensitive_path(value: str) -> None:
    normalized = value.strip().replace("\\", "/").lower()
    for pat in _BLOCKED_INGEST_PATTERNS:
        if pat in normalized:
            raise HTTPException(status_code=403, detail=f"Blocked sensitive path pattern: {pat}")
    for part in normalized.split("/"):
        if part in _BLOCKED_PATH_PARTS or part.startswith(".env."):
            raise HTTPException(status_code=403, detail=f"Blocked sensitive path segment: {part}")


def _confine_ingest_path(raw_path: str, allowed_root: Path) -> Path:
    """Resolve an ingest path strictly within `allowed_root`, blocking sensitive locations."""
    if not raw_path.strip():
        raise HTTPException(status_code=400, detail="Ingest path must not be empty.")
    if "\x00" in raw_path:
        raise HTTPException(status_code=403, detail="Ingest path contains invalid null byte.")
    _check_sensitive_path(raw_path)

    root_real = os.path.realpath(str(allowed_root))
    root_prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
    try:
        expanded = os.path.expanduser(raw_path)
        joined = expanded if os.path.isabs(expanded) else os.path.join(root_real, expanded)
        candidate_real = os.path.realpath(joined)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid ingest path: {raw_path}"
        ) from exc
    if candidate_real != root_real and not candidate_real.startswith(root_prefix):
        raise HTTPException(
            status_code=403,
            detail="Ingest path escapes allowed root directory.",
        )
    target = Path(candidate_real)
    try:
        rel = target.relative_to(Path(root_real))
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Ingest path escapes allowed root directory.",
        ) from exc
    _check_sensitive_path(rel.as_posix())
    return target


class RagQueryRequest(BaseModel):
    """Query payload accepted by the RAG gateway."""

    query: str = Field(..., min_length=2)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RRF_RERANK
    top_k: int = Field(default=5, ge=1, le=12)
    use_cache: bool = True
    use_local_llm: bool = False
    auto_route: bool = False


class RouteRequest(BaseModel):
    """Query payload accepted by the read-only deterministic query router endpoint."""

    query: str = Field(..., min_length=1, max_length=4000)


class IngestRequest(BaseModel):
    """Directory or file path to ingest into the persistent RAG store."""

    path: str
    chunking: ChunkingStrategy = ChunkingStrategy.MARKDOWN


def _build_embedder(cfg: RagSettings) -> Embedder | None:
    if cfg.embedder_backend == "bge":
        from rag_bench.neural_models import HuggingFaceBiEncoder

        return HuggingFaceBiEncoder(model_name=cfg.bge_model)
    return None


def _build_cache(embedder: Embedder, cfg: RagSettings) -> SemanticCache:
    if cfg.redis_url:
        try:
            from rag_bench.redis_cache import RedisSemanticCache

            rc = RedisSemanticCache(
                redis_url=cfg.redis_url,
                embedder=embedder,
                threshold=cfg.cache_threshold,
                ttl_sec=cfg.cache_ttl_sec,
            )
            rc.client.ping()
            return rc  # type: ignore[return-value]
        except Exception:
            pass
    return SemanticCache(
        embedder=embedder,
        threshold=cfg.cache_threshold,
        ttl_sec=cfg.cache_ttl_sec,
        max_entries=cfg.cache_max_entries,
    )


def _maybe_redact_pii(query: str, cfg: RagSettings, metrics_reg: RagPrometheusRegistry) -> str:
    if not cfg.redact_pii_enabled:
        return query
    clean_q, pii_hits = redact_pii(query)
    if pii_hits:
        metrics_reg.inc_pii_redactions(len(pii_hits))
    return clean_q


def _validate_upload_filename(raw_filename: str | None) -> tuple[str, str]:
    raw_name = (raw_filename or "upload.txt").strip()
    decoded_name = unquote(raw_name)
    for candidate in (raw_name, decoded_name):
        if (
            "\x00" in candidate
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate)
            or ".." in candidate
            or "/" in candidate
            or "\\" in candidate
            or ":" in candidate
        ):
            raise HTTPException(
                status_code=403, detail="Upload filename contains invalid path traversal."
            )
    safe_name = Path(raw_name).name
    if not safe_name or safe_name in {".", ".."} or Path(raw_name).is_absolute():
        raise HTTPException(
            status_code=403, detail="Upload filename contains invalid path traversal."
        )
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        allowed_list = ", ".join(sorted(ALLOWED_UPLOAD_SUFFIXES))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported upload extension '{suffix}'. Allowed: {allowed_list}",
        )
    return safe_name, suffix


async def _write_upload_to_temp(file: UploadFile, suffix: str, max_upload_bytes: int) -> Path:
    tmp_path: Path | None = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds max size limit ({max_upload_bytes} bytes).",
                    )
                tmp.write(chunk)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _merge_docs_by_id(existing: list[Document], incoming: list[Document]) -> list[Document]:
    merged = {doc.doc_id: doc for doc in existing}
    merged.update({doc.doc_id: doc for doc in incoming})
    return list(merged.values())


def _merge_chunks_by_id(existing: list[Chunk], incoming: list[Chunk]) -> list[Chunk]:
    merged = {ch.chunk_id: ch for ch in existing}
    merged.update({ch.chunk_id: ch for ch in incoming})
    return list(merged.values())


async def _process_upload(
    file: UploadFile,
    cfg: RagSettings,
    store: RagSqliteStore,
    state: dict[str, Any],
) -> dict[str, Any]:
    safe_name, suffix = _validate_upload_filename(file.filename)
    tmp_path = await _write_upload_to_temp(file, suffix, cfg.max_upload_bytes)
    try:
        if suffix in {".png", ".jpg", ".jpeg"}:
            doc = await ingest_image_document(tmp_path, vision_api_key=cfg.openai_api_key)
            new_docs = [doc]
        else:
            new_docs = ingest_path(tmp_path)
        merged_docs = _merge_docs_by_id(state["docs"], new_docs)
        uploaded_chunks = chunk_documents(new_docs, strategy=ChunkingStrategy.MARKDOWN)
        merged_chunks = _merge_chunks_by_id(state["chunks"], uploaded_chunks)
        new_index = HybridRagIndex(merged_chunks, embedder=_build_embedder(cfg))
        new_pipeline = GroundedRagPipeline(
            index=new_index, settings=cfg, cache=_build_cache(new_index.embedder, cfg)
        )
        store.save_corpus(new_docs, uploaded_chunks)
        state["docs"] = merged_docs
        state["chunks"] = merged_chunks
        state["index"] = new_index
        state["pipeline"] = new_pipeline
        return {
            "filename": safe_name,
            "ingested_docs": len(new_docs),
            "total_chunks": len(merged_chunks),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def _ingest_path_request(
    req: IngestRequest,
    ingest_root: Path,
    store: RagSqliteStore,
    state: dict[str, Any],
) -> dict[str, Any]:
    safe_target = _confine_ingest_path(req.path, ingest_root)
    try:
        new_docs = ingest_path(safe_target, allowed_root=ingest_root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    fresh_chunks = chunk_documents(new_docs, strategy=req.chunking)
    active_index: HybridRagIndex = state["index"]
    store.save_corpus(new_docs, fresh_chunks)
    added = active_index.add_documents(fresh_chunks)
    state["docs"] = _merge_docs_by_id(state["docs"], new_docs)
    state["chunks"] = active_index.chunks
    return {
        "ingested_docs": len(new_docs),
        "incremental_chunks_added": added,
        "total_chunks": len(active_index.chunks),
    }


async def _stream_query_events(
    active_pipeline: GroundedRagPipeline,
    store: RagSqliteStore,
    req: RagQueryRequest,
    clean_q: str,
    strategy: RetrievalStrategy | None = None,
) -> AsyncIterator[dict[str, str]]:
    effective_strategy = strategy if strategy is not None else req.strategy
    async for evt in active_pipeline.stream_answer(
        query=clean_q,
        strategy=effective_strategy,
        top_k=req.top_k,
        use_cache=req.use_cache,
        use_local_llm=req.use_local_llm,
    ):
        if evt.get("stage") == "complete" and "response" in evt:
            store.log_query(QueryResponse.model_validate(evt["response"]))
        yield {"event": str(evt["stage"]), "data": json.dumps(evt)}


def create_app(settings: RagSettings | None = None) -> FastAPI:
    """Create configured FastAPI app with pre-indexed Markdown knowledge corpus."""
    cfg = settings or get_settings()
    ingest_root = Path(cfg.allowed_ingest_root or os.getenv("RAG_INGEST_ROOT") or ".").resolve()
    store = RagSqliteStore(Path(cfg.db_path))
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, strategy=ChunkingStrategy.MARKDOWN)
    store.save_corpus(docs, chunks)
    index = HybridRagIndex(chunks, embedder=_build_embedder(cfg))
    pipeline = GroundedRagPipeline(
        index=index,
        settings=cfg,
        cache=_build_cache(index.embedder, cfg),
    )
    state: dict[str, Any] = {
        "docs": docs,
        "chunks": chunks,
        "index": index,
        "pipeline": pipeline,
    }

    app = FastAPI(
        title="RAG Bench Gateway",
        version="0.3.0",
        description="Neural Hybrid RAG + GraphRAG + ColBERT + CRAG + Prometheus + PII Guard.",
    )
    metrics_reg = RagPrometheusRegistry()
    app.add_middleware(
        RagSecurityMiddleware,
        registry=metrics_reg,
        api_key=cfg.api_key,
        rate_limit_rpm=cfg.rate_limit_rpm,
    )
    allow_creds = bool(cfg.cors_origins) and all("*" not in origin for origin in cfg.cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def ui() -> HTMLResponse:
        if not STATIC_INDEX.exists():
            return HTMLResponse("<h1>RAG Bench Gateway</h1>")
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "docs": len(state["docs"]),
            "chunks": len(state["chunks"]),
            "provider": cfg.provider,
        }

    @app.post("/api/route", response_model=QueryRouteDecision)
    async def route_endpoint(req: RouteRequest) -> QueryRouteDecision:
        clean_q = _maybe_redact_pii(req.query, cfg, metrics_reg)
        return route_query(clean_q)

    @app.post("/api/query", response_model=QueryResponse)
    async def query_endpoint(req: RagQueryRequest) -> QueryResponse:
        active_pipeline: GroundedRagPipeline = state["pipeline"]
        clean_q = _maybe_redact_pii(req.query, cfg, metrics_reg)
        strategy = route_query(clean_q).strategy if req.auto_route else req.strategy
        resp = await active_pipeline.answer(
            query=clean_q,
            strategy=strategy,
            top_k=req.top_k,
            use_cache=req.use_cache,
            use_local_llm=req.use_local_llm,
            semantic_judge=req.use_local_llm,
        )
        store.log_query(resp)
        return resp

    @app.post("/api/query/stream")
    async def query_stream_endpoint(req: RagQueryRequest) -> EventSourceResponse:
        active_pipeline: GroundedRagPipeline = state["pipeline"]
        clean_q = _maybe_redact_pii(req.query, cfg, metrics_reg)
        strategy = route_query(clean_q).strategy if req.auto_route else req.strategy
        return EventSourceResponse(
            _stream_query_events(active_pipeline, store, req, clean_q, strategy=strategy)
        )

    @app.post("/api/crag", response_model=CRAGTrace)
    async def crag_endpoint(req: RagQueryRequest) -> CRAGTrace:
        active_index: HybridRagIndex = state["index"]
        active_pipeline: GroundedRagPipeline = state["pipeline"]
        clean_q = _maybe_redact_pii(req.query, cfg, metrics_reg)
        agent = CorrectiveRagAgent(index=active_index, pipeline=active_pipeline)
        trace = await agent.run(query=clean_q, top_k=req.top_k)
        store.log_query(trace.response)
        return trace

    @app.post("/api/ingest")
    async def ingest_endpoint(req: IngestRequest) -> dict[str, Any]:
        return _ingest_path_request(req, ingest_root, store, state)

    @app.post("/api/ingest/upload")
    async def upload_multimodal(file: UploadFile) -> dict[str, Any]:
        return await _process_upload(file, cfg, store, state)

    @app.get("/api/cache/stats")
    async def cache_stats() -> dict[str, float | int]:
        active_pipeline: GroundedRagPipeline = state["pipeline"]
        return active_pipeline.cache.stats()

    @app.get("/api/logs")
    async def query_logs(limit: int = 30) -> list[dict[str, Any]]:
        return store.list_query_logs(limit=limit)

    @app.post("/api/benchmark")
    async def benchmark_endpoint() -> dict[str, Any]:
        summaries = await run_rag_benchmark(
            docs=state["docs"], queries=get_eval_queries(), settings=cfg
        )
        return {
            "arms": [s.model_dump(mode="json") for s in summaries],
            "markdown": render_rag_benchmark_markdown(summaries),
        }

    @app.post("/api/scifact-bench")
    async def scifact_endpoint(
        corpus_limit: int = 300,
        query_limit: int = 20,
    ) -> dict[str, Any]:
        arms = run_scifact_benchmark(
            corpus_limit=corpus_limit,
            query_limit=query_limit,
            use_neural_rerank=True,
        )
        return {"arms": [asdict(a) for a in arms]}

    @app.get("/api/research/summary")
    async def rag_research_summary() -> dict[str, Any]:
        cached = dict(load_rag_research_summary())
        if "judge_calibration" not in cached:
            cached["judge_calibration"] = [
                evaluate_judge_calibration("lexical").model_dump(mode="json")
            ]
        active_index: HybridRagIndex = state["index"]
        cached["indexed_chunks"] = len(active_index.chunks)
        return cached

    @app.post("/api/research/beir-multi")
    async def beir_multi_endpoint(corpus_limit: int = 300, query_limit: int = 25) -> dict[str, Any]:
        arms = run_multi_beir_benchmark(
            datasets=("scifact", "nfcorpus"),
            corpus_limit=corpus_limit,
            query_limit=query_limit,
            use_neural=False,
        )
        return {"arms": [asdict(a) for a in arms]}

    return app
