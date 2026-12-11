"""Chunking strategies: fixed sliding window, markdown heading-aware, and semantic boundary."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_bench.models import Chunk, ChunkingStrategy, Document

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4) if text else 0


def chunk_fixed(doc: Document, max_words: int = 90, overlap_words: int = 20) -> list[Chunk]:
    """Fixed word-window chunking with sliding overlap."""
    words = doc.content.split()
    if not words:
        return []
    step = max(1, max_words - overlap_words)
    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start : start + max_words])
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#fixed_{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                heading_path=doc.title,
                text=piece,
                token_estimate=estimate_tokens(piece),
            )
        )
        if start + max_words >= len(words):
            break
    return chunks


def chunk_markdown(doc: Document, max_tokens: int = 160) -> list[Chunk]:
    """Structure-aware chunker preserving Markdown heading breadcrumbs per chunk."""
    lines = doc.content.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    current_heading = doc.title

    for line in lines:
        m = _HEADING_RE.match(line.strip())
        if m:
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            level = len(m.group(1))
            title = m.group(2).strip()
            stack = [item for item in stack if item[0] < level]
            stack.append((level, title))
            current_heading = " > ".join([doc.title, *(t for _, t in stack)])
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    idx = 0
    for heading, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf: list[str] = []
        for para in paragraphs:
            candidate = "\n\n".join([*buf, para])
            if buf and estimate_tokens(f"{heading}\n{candidate}") > max_tokens:
                text = f"[{heading}]\n" + "\n\n".join(buf)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#md_{idx}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        heading_path=heading,
                        text=text,
                        token_estimate=estimate_tokens(text),
                    )
                )
                idx += 1
                buf = [para]
            else:
                buf.append(para)
        if buf:
            text = f"[{heading}]\n" + "\n\n".join(buf)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#md_{idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    heading_path=heading,
                    text=text,
                    token_estimate=estimate_tokens(text),
                )
            )
            idx += 1
    return chunks


def chunk_semantic(
    doc: Document, max_tokens: int = 160, similarity_threshold: float = 0.12
) -> list[Chunk]:
    """Split on adjacent-sentence semantic similarity drops while respecting token bounds."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(doc.content) if s.strip()]
    if not sentences:
        return []
    if len(sentences) == 1:
        text = sentences[0]
        return [
            Chunk(
                chunk_id=f"{doc.doc_id}#sem_0",
                doc_id=doc.doc_id,
                title=doc.title,
                heading_path=doc.title,
                text=text,
                token_estimate=estimate_tokens(text),
            )
        ]

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        mat = vec.fit_transform(sentences).toarray()
    except ValueError:
        mat = np.ones((len(sentences), 1), dtype=float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    mat = mat / norms

    chunks: list[Chunk] = []
    buf: list[str] = [sentences[0]]
    idx = 0

    for i in range(1, len(sentences)):
        sim = float(np.dot(mat[i - 1], mat[i]))
        candidate = " ".join([*buf, sentences[i]])
        too_large = estimate_tokens(candidate) > max_tokens
        topic_shift = sim < similarity_threshold and estimate_tokens(" ".join(buf)) >= 45
        if too_large or topic_shift:
            text = " ".join(buf)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#sem_{idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    heading_path=doc.title,
                    text=text,
                    token_estimate=estimate_tokens(text),
                )
            )
            idx += 1
            buf = [sentences[i]]
        else:
            buf.append(sentences[i])

    if buf:
        text = " ".join(buf)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#sem_{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                heading_path=doc.title,
                text=text,
                token_estimate=estimate_tokens(text),
            )
        )
    return chunks


def chunk_documents(
    docs: list[Document],
    strategy: ChunkingStrategy = ChunkingStrategy.MARKDOWN,
) -> list[Chunk]:
    """Chunk a corpus using the selected strategy."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        if strategy == ChunkingStrategy.FIXED:
            all_chunks.extend(chunk_fixed(doc))
        elif strategy == ChunkingStrategy.SEMANTIC:
            all_chunks.extend(chunk_semantic(doc))
        else:
            all_chunks.extend(chunk_markdown(doc))
    return all_chunks
