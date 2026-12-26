"""Document ingestion for PDF, Markdown, and plain text files."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from rag_bench.models import Document

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def load_pdf_document(path: Path) -> Document:
    """Extract text across PDF pages into a structured Document."""
    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {idx}\n{text}")
    body = "\n\n".join(pages)
    return Document(
        doc_id=path.stem,
        title=path.stem.replace("_", " ").replace("-", " ").title(),
        content=body,
        source=str(path),
        metadata={"format": "pdf", "pages": str(len(reader.pages))},
    )


def load_text_document(path: Path) -> Document:
    """Load a Markdown or text file into a Document."""
    content = path.read_text(encoding="utf-8")
    first_heading = path.stem.replace("_", " ").title()
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            first_heading = stripped[2:].strip()
            break
    return Document(
        doc_id=path.stem,
        title=first_heading,
        content=content,
        source=str(path),
        metadata={"format": path.suffix.lstrip(".") or "txt"},
    )


def ingest_path(target: Path, allowed_root: Path | None = None) -> list[Document]:
    """Load a single file or recursively scan a directory for PDF/Markdown/text docs.

    When `target` is a directory (or `allowed_root` is provided), symlinks that resolve
    outside the allowed root or to unsupported extensions are skipped.
    """
    if not target.exists():
        raise FileNotFoundError(f"Ingestion target does not exist: {target}")
    root = (allowed_root or (target if target.is_dir() else target.parent)).resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Ingestion target escapes allowed root: {target}") from exc

    paths = [target] if target.is_file() else sorted(target.rglob("*"))
    docs: list[Document] = []
    for p in paths:
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        resolved = p.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if not resolved.is_file() or resolved.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if resolved.suffix.lower() == ".pdf":
            docs.append(load_pdf_document(resolved))
        else:
            docs.append(load_text_document(resolved))
    return docs
