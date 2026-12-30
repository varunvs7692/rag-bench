"""Tests for RAG Prometheus /metrics, Bearer Auth, Rate Limiter, and PII Redaction."""

from __future__ import annotations

import sqlite3
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_bench import api as api_mod
from rag_bench.api import create_app
from rag_bench.ingest import ingest_path
from rag_bench.models import Chunk, Document, RagSettings
from rag_bench.security_metrics import RagPrometheusRegistry, RagSecurityMiddleware, redact_pii
from rag_bench.store import RagSqliteStore


def test_rag_pii_auth_rate_limit_and_metrics(tmp_path: Path) -> None:
    masked, labels = redact_pii("Contact bob@corp.io phone 415-555-1212 key ghp_0123456789abcdef01")
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_PHONE]" in masked
    assert "[REDACTED_API_SECRET]" in masked
    assert set(labels) >= {"EMAIL", "PHONE", "API_SECRET"}

    app = create_app(
        RagSettings(
            db_path=str(tmp_path / "rag.db"),
            api_key="rag-secret",
            rate_limit_rpm=2,
        )
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/cache/stats").status_code == 401

    h = {"Authorization": "Bearer rag-secret"}
    assert client.post("/api/ingest", headers=h, json={"path": "../../etc"}).status_code == 403
    r1 = client.post(
        "/api/query",
        headers=h,
        json={
            "query": "email alice@corp.io about Kafka CooperativeStickyAssignor",
            "use_cache": False,
        },
    )
    assert r1.status_code == 200
    assert client.get("/api/cache/stats", headers=h).status_code == 429
    assert client.get("/unmatched_probe_xyz").status_code == 404

    metrics = client.get("/metrics", headers=h)
    assert metrics.status_code == 200
    assert 'pii_redactions_total{service="rag-bench"} 1' in metrics.text
    assert 'path="/api/ingest"' in metrics.text
    assert 'path="/unmatched"' in metrics.text
    assert "unmatched_probe_xyz" not in metrics.text
    assert "security_rate_limited_total" in metrics.text

    fresh_app = create_app(RagSettings(db_path=str(tmp_path / "rag2.db")))
    fresh_client = TestClient(fresh_app)
    assert (
        fresh_client.post(
            "/api/ingest/upload",
            files={"file": ("../../etc/passwd", b"bad", "text/plain")},
        ).status_code
        == 403
    )
    a = fresh_client.post(
        "/api/query",
        json={"query": "How to index a skewed Postgres jobs table?", "strategy": "bm25"},
    ).json()
    b = fresh_client.post(
        "/api/query",
        json={"query": "How to index a skewed Postgres jobs table?", "strategy": "colbert_maxsim"},
    ).json()
    assert a["strategy"] == "bm25"
    assert b["strategy"] == "colbert_maxsim"
    assert b["cache_hit"] is False


def test_ingest_validation_and_missing_target(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    app = create_app(
        RagSettings(db_path=str(tmp_path / "val.db"), allowed_ingest_root=str(allowed))
    )
    client = TestClient(app)
    assert client.post("/api/ingest", json={"path": "does_not_exist.md"}).status_code == 404
    assert client.post("/api/ingest", json={"path": "ok.md\x00.txt"}).status_code == 403
    assert client.post("/api/ingest", json={"path": "   "}).status_code == 400


def test_ingest_symlink_escape_protection(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "ok.md").write_text("# Allowed Note\n\nSafe content.\n", encoding="utf-8")
    secret_file = outside / "secret.md"
    secret_file.write_text("# Secret\n\nDo not leak.\n", encoding="utf-8")
    nested = allowed / "sub"
    nested.mkdir()
    link_escape = nested / "escape.md"
    try:
        link_escape.symlink_to(secret_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host.")

    # Direct symlink escape through ingest_path raises PermissionError
    with pytest.raises(PermissionError):
        ingest_path(link_escape, allowed_root=allowed)

    # Directory ingestion skips symlinks resolving outside the allowed root
    docs = ingest_path(allowed, allowed_root=allowed)
    assert [d.doc_id for d in docs] == ["ok"]

    app = create_app(
        RagSettings(db_path=str(tmp_path / "sym.db"), allowed_ingest_root=str(allowed))
    )
    client = TestClient(app)
    assert client.post("/api/ingest", json={"path": str(link_escape)}).status_code == 403


def test_upload_allowlist_size_limit_and_sanitization(tmp_path: Path) -> None:
    app = create_app(
        RagSettings(
            db_path=str(tmp_path / "upload.db"),
            max_upload_bytes=64,
        )
    )
    client = TestClient(app)

    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("script.sh", b"echo hi", "text/plain")},
        ).status_code
        == 415
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("C:evil.md", b"hi", "text/markdown")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("note.md\x00.txt", b"hi", "text/plain")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("big.md", b"x" * 65, "text/markdown")},
        ).status_code
        == 413
    )
    ok = client.post(
        "/api/ingest/upload",
        files={"file": ("runbook.md", b"# Runbook\n\nSafe body.\n", "text/markdown")},
    )
    assert ok.status_code == 200
    assert ok.json()["filename"] == "runbook.md"
    assert ok.json()["ingested_docs"] == 1


def test_crag_pii_redaction_and_modern_secret_patterns(tmp_path: Path) -> None:
    masked, labels = redact_pii(
        "openai sk-proj-0123456789abcdef_xyz gemini AIzaSyA1234567890abcdef1234567890abc"
    )
    assert "sk-proj-" not in masked
    assert "AIzaSyA" not in masked
    assert masked.count("[REDACTED_API_SECRET]") == 2
    assert "API_SECRET" in labels

    app = create_app(RagSettings(db_path=str(tmp_path / "crag.db")))
    client = TestClient(app)
    resp = client.post(
        "/api/crag",
        json={"query": "email sec@corp.io about Postgres partial index"},
    )
    assert resp.status_code == 200
    assert "sec@corp.io" not in resp.text
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert 'pii_redactions_total{service="rag-bench"} 1' in metrics.text


def test_cors_wildcard_disables_credentials_and_metrics_method_cardinality(tmp_path: Path) -> None:
    wildcard_app = create_app(
        RagSettings(db_path=str(tmp_path / "cors1.db"), cors_origins=["*"])
    )
    wc_client = TestClient(wildcard_app)
    preflight = wc_client.options(
        "/api/cache/stats",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.headers.get("access-control-allow-credentials") != "true"

    explicit_app = create_app(
        RagSettings(
            db_path=str(tmp_path / "cors2.db"),
            cors_origins=["http://127.0.0.1:3000"],
        )
    )
    ex_client = TestClient(explicit_app)
    ex_preflight = ex_client.options(
        "/api/cache/stats",
        headers={
            "Origin": "http://127.0.0.1:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ex_preflight.headers.get("access-control-allow-credentials") == "true"

    reg = RagPrometheusRegistry()
    reg.observe("BOGUS_VERB", "/unmatched", 405, 0.01)
    rendered = reg.render()
    assert 'method="OTHER"' in rendered
    assert "BOGUS_VERB" not in rendered


def test_rate_limiter_prunes_stale_clients() -> None:
    reg = RagPrometheusRegistry()
    mw = RagSecurityMiddleware(app=object(), registry=reg, rate_limit_rpm=5)
    mw._hits["10.0.0.1"] = deque([0.0])
    mw._hits["10.0.0.2"] = deque([100.0])
    mw._prune_stale_clients(now=110.0)
    assert "10.0.0.1" not in mw._hits
    assert "10.0.0.2" in mw._hits


def test_upload_does_not_duplicate_existing_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "upload_dedup.db"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "fixed_doc.md").write_text(
        "# Fixed Runbook\n\n## Alpha\nQuartzite telemetry valve resets every Tuesday.\n",
        encoding="utf-8",
    )

    recorded_calls: list[tuple[list[Document], list[Chunk]]] = []
    orig_save_corpus = RagSqliteStore.save_corpus

    def spy_save_corpus(self: RagSqliteStore, docs: list[Document], chunks: list[Chunk]) -> None:
        recorded_calls.append((list(docs), list(chunks)))
        orig_save_corpus(self, docs, chunks)

    monkeypatch.setattr(RagSqliteStore, "save_corpus", spy_save_corpus)

    app = create_app(RagSettings(db_path=str(db_path), allowed_ingest_root=str(allowed)))
    client = TestClient(app)
    store = RagSqliteStore(db_path)

    # Ingest a fixed-chunked document so re-chunking merged_docs as MARKDOWN would create
    # duplicate #md_* rows alongside existing #fixed_* rows in SQLite.
    ing = client.post("/api/ingest", json={"path": "fixed_doc.md", "chunking": "fixed"})
    assert ing.status_code == 200
    fixed_chunks = [c for c in store.load_chunks() if c.doc_id == "fixed_doc"]
    assert fixed_chunks and all("#fixed_" in c.chunk_id for c in fixed_chunks)
    count_after_ingest = len(store.load_chunks())

    recorded_calls.clear()
    u1 = client.post(
        "/api/ingest/upload",
        files={
            "file": (
                "first_note.md",
                b"# First Upload\n\nCobalt failover token rotates via Vault lease renewal.\n",
                "text/markdown",
            )
        },
    )
    assert u1.status_code == 200
    assert len(recorded_calls) == 1
    u1_docs, u1_chunks = recorded_calls[0]
    assert len(u1_docs) == 1
    assert u1_chunks
    assert {c.doc_id for c in u1_chunks} == {u1_docs[0].doc_id}
    assert u1.json()["total_chunks"] == count_after_ingest + len(u1_chunks)
    assert len(store.load_chunks()) == count_after_ingest + len(u1_chunks)
    assert [c.chunk_id for c in store.load_chunks() if c.doc_id == "fixed_doc"] == [
        c.chunk_id for c in fixed_chunks
    ]

    recorded_calls.clear()
    u2 = client.post(
        "/api/ingest/upload",
        files={
            "file": (
                "second_note.md",
                b"# Second Upload\n\nBeryl shard compaction runs during the 0300 UTC window.\n",
                "text/markdown",
            )
        },
    )
    assert u2.status_code == 200
    assert len(recorded_calls) == 1
    u2_docs, u2_chunks = recorded_calls[0]
    assert len(u2_docs) == 1
    assert u2_chunks
    assert {c.doc_id for c in u2_chunks} == {u2_docs[0].doc_id}
    expected_total = count_after_ingest + len(u1_chunks) + len(u2_chunks)
    assert u2.json()["total_chunks"] == expected_total
    assert len(store.load_chunks()) == expected_total
    assert client.get("/health").json()["chunks"] == expected_total
    assert client.get("/api/research/summary").json()["indexed_chunks"] == expected_total
    stored_ids = [c.chunk_id for c in store.load_chunks()]
    assert len(stored_ids) == len(set(stored_ids))
    assert [c.chunk_id for c in store.load_chunks() if c.doc_id == "fixed_doc"] == [
        c.chunk_id for c in fixed_chunks
    ]

    # Empty upload edge case preserves existing stored and indexed chunks cleanly.
    recorded_calls.clear()
    u_empty = client.post(
        "/api/ingest/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert u_empty.status_code == 200
    assert len(recorded_calls) == 1
    assert recorded_calls[0][1] == []
    assert u_empty.json()["total_chunks"] == expected_total
    assert len(store.load_chunks()) == expected_total

    # In-memory index remains searchable across both uploaded docs and the fixed-chunked doc.
    q1 = client.post(
        "/api/query",
        json={"query": "Cobalt failover token Vault lease renewal", "use_cache": False},
    )
    assert q1.status_code == 200
    assert q1.json()["abstained"] is False
    assert any(c["doc_id"] == u1_docs[0].doc_id for c in q1.json()["citations"])

    q2 = client.post(
        "/api/query",
        json={"query": "Beryl shard compaction 0300 UTC window", "use_cache": False},
    )
    assert q2.status_code == 200
    assert q2.json()["abstained"] is False
    assert any(c["doc_id"] == u2_docs[0].doc_id for c in q2.json()["citations"])

    q_fixed = client.post(
        "/api/query",
        json={"query": "Quartzite telemetry valve Tuesday", "use_cache": False},
    )
    assert q_fixed.status_code == 200
    assert q_fixed.json()["abstained"] is False
    assert any(c["doc_id"] == "fixed_doc" for c in q_fixed.json()["citations"])


def test_upload_image_atomicity_and_id_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "upload_edge.db"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "fixed_doc.md").write_text(
        "# Fixed Doc\n\nGarnet relay heartbeat fires every 15 seconds.\n",
        encoding="utf-8",
    )
    recorded_calls: list[tuple[list[Document], list[Chunk]]] = []
    orig_save_corpus = RagSqliteStore.save_corpus

    def spy_save_corpus(self: RagSqliteStore, docs: list[Document], chunks: list[Chunk]) -> None:
        recorded_calls.append((list(docs), list(chunks)))
        orig_save_corpus(self, docs, chunks)

    monkeypatch.setattr(RagSqliteStore, "save_corpus", spy_save_corpus)

    app = create_app(RagSettings(db_path=str(db_path), allowed_ingest_root=str(allowed)))
    client = TestClient(app)
    store = RagSqliteStore(db_path)

    assert (
        client.post("/api/ingest", json={"path": "fixed_doc.md", "chunking": "fixed"}).status_code
        == 200
    )
    fixed_ids = [c.chunk_id for c in store.load_chunks() if c.doc_id == "fixed_doc"]
    assert fixed_ids
    count_before_png = len(store.load_chunks())

    # Image upload persists only the new image document and its chunks.
    img = np.full((120, 160, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (140, 100), (0, 0, 0), 2)
    encoded_ok, png_buf = cv2.imencode(".png", img)
    assert encoded_ok
    recorded_calls.clear()
    png_resp = client.post(
        "/api/ingest/upload",
        files={"file": ("diagram.png", png_buf.tobytes(), "image/png")},
    )
    assert png_resp.status_code == 200
    assert len(recorded_calls) == 1
    png_docs, png_chunks = recorded_calls[0]
    assert len(png_docs) == 1 and png_docs[0].doc_id.startswith("img_")
    assert png_chunks and {c.doc_id for c in png_chunks} == {png_docs[0].doc_id}
    expected_after_png = count_before_png + len(png_chunks)
    assert png_resp.json()["total_chunks"] == expected_after_png
    assert len(store.load_chunks()) == expected_after_png
    assert client.get("/health").json()["chunks"] == expected_after_png
    assert client.get("/api/research/summary").json()["indexed_chunks"] == expected_after_png
    assert [c.chunk_id for c in store.load_chunks() if c.doc_id == "fixed_doc"] == fixed_ids

    # Failure while rebuilding the index must not persist orphaned rows to SQLite.
    docs_before_fail = len(store.load_documents())

    def fail_embedder(_cfg: RagSettings) -> None:
        raise RuntimeError("embedder init failed")

    with monkeypatch.context() as mp:
        mp.setattr(api_mod, "_build_embedder", fail_embedder)
        with pytest.raises(RuntimeError, match="embedder init failed"):
            client.post(
                "/api/ingest/upload",
                files={"file": ("fail.md", b"# Fail Doc\n\nMust not persist.\n", "text/markdown")},
            )
    assert len(store.load_chunks()) == expected_after_png
    assert len(store.load_documents()) == docs_before_fail
    assert client.get("/health").json()["chunks"] == expected_after_png
    assert client.get("/health").json()["docs"] == docs_before_fail

    # Colliding doc_id keeps in-memory counts aligned with SQLite INSERT OR REPLACE.
    existing_doc = store.load_documents()[0]
    with monkeypatch.context() as mp:
        mp.setattr(
            api_mod,
            "ingest_path",
            lambda _p: [
                Document(
                    doc_id=existing_doc.doc_id,
                    title=existing_doc.title,
                    content="# Replaced\n\nObsidian quorum token overrides stale entry.\n",
                    source="mock",
                )
            ],
        )
        collide_resp = client.post(
            "/api/ingest/upload",
            files={"file": ("dup.md", b"# Replaced\n\nObsidian quorum token.\n", "text/markdown")},
        )
    assert collide_resp.status_code == 200
    assert collide_resp.json()["total_chunks"] == len(store.load_chunks())
    assert client.get("/health").json()["chunks"] == len(store.load_chunks())
    assert client.get("/health").json()["docs"] == len(store.load_documents())
    q_replaced = client.post(
        "/api/query",
        json={"query": "Obsidian quorum token overrides stale entry", "use_cache": False},
    )
    assert q_replaced.status_code == 200
    assert q_replaced.json()["abstained"] is False
    assert any(c["doc_id"] == existing_doc.doc_id for c in q_replaced.json()["citations"])

    # Re-ingesting the same file via /api/ingest keeps /health docs aligned with SQLite.
    assert (
        client.post("/api/ingest", json={"path": "fixed_doc.md", "chunking": "fixed"}).status_code
        == 200
    )
    assert client.get("/health").json()["docs"] == len(store.load_documents())


def _build_minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def test_upload_pdf_semantic_whitespace_and_store_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "pdf_edge.db"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "sem_doc.md").write_text(
        "# Semantic Doc\n\n"
        "Zirconium beacon emits pulses every 40 seconds. "
        "Glaciers drift slowly down steep alpine valleys over centuries.\n",
        encoding="utf-8",
    )
    (allowed / "extra.md").write_text(
        "# Extra Doc\n\nOpal circuit breaker trips after 5 consecutive errors.\n",
        encoding="utf-8",
    )
    recorded_calls: list[tuple[list[Document], list[Chunk]]] = []
    orig_save_corpus = RagSqliteStore.save_corpus

    def spy_save_corpus(self: RagSqliteStore, docs: list[Document], chunks: list[Chunk]) -> None:
        recorded_calls.append((list(docs), list(chunks)))
        orig_save_corpus(self, docs, chunks)

    monkeypatch.setattr(RagSqliteStore, "save_corpus", spy_save_corpus)

    app = create_app(RagSettings(db_path=str(db_path), allowed_ingest_root=str(allowed)))
    client = TestClient(app, raise_server_exceptions=False)
    store = RagSqliteStore(db_path)

    assert (
        client.post("/api/ingest", json={"path": "sem_doc.md", "chunking": "semantic"}).status_code
        == 200
    )
    sem_ids = [c.chunk_id for c in store.load_chunks() if c.doc_id == "sem_doc"]
    assert sem_ids and all("#sem_" in cid for cid in sem_ids)
    count_before_pdf = len(store.load_chunks())

    # PDF upload persists only the PDF doc/chunks and keeps #sem_* rows intact.
    recorded_calls.clear()
    pdf_resp = client.post(
        "/api/ingest/upload",
        files={
            "file": (
                "ledger.pdf",
                _build_minimal_pdf("Topaz ledger checkpoint validates epoch 77."),
                "application/pdf",
            )
        },
    )
    assert pdf_resp.status_code == 200
    assert len(recorded_calls) == 1
    pdf_docs, pdf_chunks = recorded_calls[0]
    assert len(pdf_docs) == 1 and pdf_chunks
    assert {c.doc_id for c in pdf_chunks} == {pdf_docs[0].doc_id}
    expected_after_pdf = count_before_pdf + len(pdf_chunks)
    assert pdf_resp.json()["total_chunks"] == expected_after_pdf
    assert len(store.load_chunks()) == expected_after_pdf
    assert client.get("/health").json()["chunks"] == expected_after_pdf
    assert client.get("/api/research/summary").json()["indexed_chunks"] == expected_after_pdf
    assert [c.chunk_id for c in store.load_chunks() if c.doc_id == "sem_doc"] == sem_ids
    q_pdf = client.post(
        "/api/query",
        json={"query": "Topaz ledger checkpoint validates epoch 77", "use_cache": False},
    )
    assert q_pdf.status_code == 200 and q_pdf.json()["abstained"] is False
    assert any(c["doc_id"] == pdf_docs[0].doc_id for c in q_pdf.json()["citations"])

    # Whitespace-only upload produces zero chunks without altering existing chunk counts.
    recorded_calls.clear()
    ws_resp = client.post(
        "/api/ingest/upload",
        files={"file": ("whitespace.txt", b"   \n\n\t  ", "text/plain")},
    )
    assert ws_resp.status_code == 200
    assert len(recorded_calls) == 1 and recorded_calls[0][1] == []
    assert ws_resp.json()["total_chunks"] == expected_after_pdf
    assert len(store.load_chunks()) == expected_after_pdf
    assert client.get("/health").json()["docs"] == len(store.load_documents())

    # SQLite failure during /api/ingest/upload and /api/ingest leaves memory and DB consistent.
    docs_before_fail = len(store.load_documents())

    def fail_save_corpus(self: RagSqliteStore, docs: list[Document], chunks: list[Chunk]) -> None:
        raise sqlite3.OperationalError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(RagSqliteStore, "save_corpus", fail_save_corpus)
        up_fail = client.post(
            "/api/ingest/upload",
            files={"file": ("fail.md", b"# Fail\n\nShould not stick.\n", "text/markdown")},
        )
        ing_fail = client.post("/api/ingest", json={"path": "extra.md", "chunking": "fixed"})
    assert up_fail.status_code == 500
    assert ing_fail.status_code == 500
    assert len(store.load_chunks()) == expected_after_pdf
    assert len(store.load_documents()) == docs_before_fail
    assert client.get("/health").json()["chunks"] == expected_after_pdf
    assert client.get("/health").json()["docs"] == docs_before_fail
    assert client.get("/api/research/summary").json()["indexed_chunks"] == expected_after_pdf
