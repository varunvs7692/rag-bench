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


def ingest_path(target: Path) -> list[Document]:
    """Load a single file or recursively scan a directory for PDF/Markdown/text docs."""
    if not target.exists():
        raise FileNotFoundError(f"Ingestion target does not exist: {target}")
    paths = [target] if target.is_file() else sorted(target.rglob("*"))
    docs: list[Document] = []
    for p in paths:
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if p.suffix.lower() == ".pdf":
            docs.append(load_pdf_document(p))
        else:
            docs.append(load_text_document(p))
    return docs
