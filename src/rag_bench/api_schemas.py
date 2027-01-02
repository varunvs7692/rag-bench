"""Path confinement helpers and Pydantic request schemas for the RAG FastAPI gateway."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import unquote

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_bench.ingest import SUPPORTED_SUFFIXES
from rag_bench.models import Chunk, ChunkingStrategy, Document, RetrievalStrategy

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


def _merge_docs_by_id(existing: list[Document], incoming: list[Document]) -> list[Document]:
    merged = {doc.doc_id: doc for doc in existing}
    merged.update({doc.doc_id: doc for doc in incoming})
    return list(merged.values())


def _merge_chunks_by_id(existing: list[Chunk], incoming: list[Chunk]) -> list[Chunk]:
    merged = {ch.chunk_id: ch for ch in existing}
    merged.update({ch.chunk_id: ch for ch in incoming})
    return list(merged.values())


__all__ = [
    "ALLOWED_UPLOAD_SUFFIXES",
    "IngestRequest",
    "RagQueryRequest",
    "RouteRequest",
    "_BLOCKED_INGEST_PATTERNS",
    "_BLOCKED_PATH_PARTS",
    "_UPLOAD_CHUNK_BYTES",
    "_check_sensitive_path",
    "_confine_ingest_path",
    "_merge_chunks_by_id",
    "_merge_docs_by_id",
    "_validate_upload_filename",
    "_write_upload_to_temp",
]
