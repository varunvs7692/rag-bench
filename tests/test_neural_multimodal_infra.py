"""Tests for OpenCV multimodal layout analysis, real BGE + CrossEncoder models, and infra."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rag_bench.models import Chunk, RetrievalStrategy
from rag_bench.multimodal import analyze_image_layout, ingest_image_document
from rag_bench.neural_models import HuggingFaceBiEncoder, HuggingFaceCrossEncoder
from rag_bench.retrieval import HybridRagIndex


@pytest.mark.asyncio
async def test_multimodal_opencv_layout_and_ingestion(tmp_path: Path) -> None:
    img = np.full((320, 480, 3), 255, dtype=np.uint8)
    # Draw 4 table/diagram boxes so morphological grid detector triggers
    for x in (40, 260):
        for y in (40, 170):
            cv2.rectangle(img, (x, y), (x + 160, y + 90), (20, 20, 20), 2)
    img_path = tmp_path / "arch_diagram.png"
    cv2.imwrite(str(img_path), img)

    layout = analyze_image_layout(img_path)
    assert layout.width == 480 and layout.height == 320
    assert layout.detected_table_boxes >= 3
    assert layout.layout_class == "tabular_or_architecture_diagram"

    doc = await ingest_image_document(
        img_path,
        caption="Microservice gateway connects FastAPI to Redis semantic cache and pgvector HNSW.",
    )
    assert doc.doc_id == "img_arch_diagram"
    assert "pgvector HNSW" in doc.content


@pytest.mark.slow
def test_real_bge_biencoder_and_ms_marco_cross_encoder() -> None:
    chunks = [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            title="Postgres Partial Index",
            heading_path="Postgres > Partial Index",
            text="Use CREATE INDEX ... WHERE status = 'pending' to shrink skewed job tables.",
            token_estimate=16,
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d2",
            title="Kubernetes Graceful Shutdown",
            heading_path="K8s > PreStop",
            text="Add a preStop sleep and terminationGracePeriodSeconds to stop HTTP 502 resets.",
            token_estimate=16,
        ),
    ]
    embedder = HuggingFaceBiEncoder("BAAI/bge-small-en-v1.5")
    index = HybridRagIndex(chunks, embedder=embedder)

    dense_hits = index.retrieve(
        "How do I avoid 502 connection errors when pods terminate during rollout?",
        strategy=RetrievalStrategy.DENSE,
        top_k=2,
    )
    assert dense_hits[0].chunk.doc_id == "d2"

    ce = HuggingFaceCrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked = ce.rerank(
        "How do I shrink skewed Postgres job indexes?",
        dense_hits,
        top_k=2,
    )
    assert reranked[0].chunk.doc_id == "d1"
