"""Built-in enterprise engineering corpus (15 Markdown docs) and 20 labeled eval queries."""

from __future__ import annotations

from rag_bench.models import Document, EvalQuery


def get_sample_corpus() -> list[Document]:
    """Return 15 multi-section technical architecture documents."""
    return [
        Document(
            doc_id="doc_01_pg_index",
            title="PostgreSQL Indexing & MVCC Tuning",
            content=(
                "# PostgreSQL Indexing & MVCC Tuning\n\n"
                "## B-Tree vs Partial Indexes\n"
                "Composite B-Tree indexes follow leftmost prefix ordering. For skewed status "
                "queues where 95% of rows are archived, create a partial index using "
                "`CREATE INDEX idx_active_jobs ON jobs(created_at) WHERE status = 'pending'` "
                "to shrink index size by 15x and keep hot pages in shared_buffers.\n\n"
                "## GIN Indexes for JSONB\n"
                "Use `jsonb_path_ops` operator class when querying containment (`@>`) on nested "
                "JSON attributes; it builds smaller fingerprints than default `jsonb_ops`.\n\n"
                "## Autovacuum & Dead Tuple Bloat\n"
                "MVCC updates append new tuple versions. High-churn tables require lowering "
                "`autovacuum_vacuum_scale_factor` to 0.02 so transaction ID wraparound and "
                "dead tuple heap bloat do not degrade sequential or index-only scans."
            ),
        ),
        Document(
            doc_id="doc_02_hnsw_rag",
            title="Vector Search & HNSW Index Tuning",
            content=(
                "# Vector Search & HNSW Index Tuning\n\n"
                "## Core Graph Parameters\n"
                "HNSW builds a multi-layer proximity graph. Parameter `M` (typically 16 to 48) "
                "controls outgoing edges per node and RAM usage, while `ef_construction` (100-200) "
                "governs index build recall.\n\n"
                "## Query-Time Recall vs Latency\n"
                "At query time, increasing `ef_search` improves Recall@10 at the cost of p95 "
                "latency. Filtered vector queries with selective metadata predicates can starve "
                "graph traversal; enable iterative post-filtering or pre-filter partitions.\n\n"
                "## Quantization Tradeoffs\n"
                "Scalar int8 quantization cuts vector memory by 4x with <1% recall drop when "
                "paired with exact float32 rescoring of top 3x candidates."
            ),
        ),
        Document(
            doc_id="doc_03_k8s_probes",
            title="Kubernetes Pod Lifecycle & Probe Configuration",
            content=(
                "# Kubernetes Pod Lifecycle & Probe Configuration\n\n"
                "## Startup vs Readiness vs Liveness Probes\n"
                "Configure `startupProbe` for slow model-loading containers so kubelet does not "
                "kill the pod prematurely. Use `readinessProbe` to remove overloaded pods from "
                "Service Endpoints without restarting the process.\n\n"
                "## Graceful Shutdown & PreStop Hooks\n"
                "Endpoint removal propagates asynchronously across kube-proxy and ingress "
                "controllers. Add a `preStop` sleep of 5-10 seconds and set "
                "`terminationGracePeriodSeconds` above max request duration to avoid HTTP 502 "
                "connection resets during rolling deployments."
            ),
        ),
        Document(
            doc_id="doc_04_oauth_pkce",
            title="OAuth 2.1 & PKCE Security Architecture",
            content=(
                "# OAuth 2.1 & PKCE Security Architecture\n\n"
                "## Authorization Code Flow with PKCE\n"
                "Public clients and SPAs must generate a cryptographically random `code_verifier` "
                "and send its SHA-256 `code_challenge` (`S256`) during `/authorize`. The token "
                "endpoint validates the verifier before issuing access and refresh tokens.\n\n"
                "## Refresh Token Rotation\n"
                "Always enable refresh token rotation with reuse detection. If an already-used "
                "refresh token is replayed, revoke the entire token family immediately to contain "
                "session hijacking."
            ),
        ),
        Document(
            doc_id="doc_05_redis_cache",
            title="Redis Caching Patterns & Eviction Policies",
            content=(
                "# Redis Caching Patterns & Eviction Policies\n\n"
                "## Cache Stampede Prevention\n"
                "When a hot key expires under high concurrency, thousands of requests miss "
                "simultaneously and overload the primary database. Mitigate stampedes using "
                "single-flight per-key mutex locks or probabilistic early expiration (XFetch).\n\n"
                "## Eviction Policy Selection\n"
                "Use `allkeys-lfu` for pure caches so frequently accessed embeddings or feature "
                "vectors survive bursts of one-off scans. Never set `volatile-ttl` if keys lack "
                "explicit expiration headers."
            ),
        ),
        Document(
            doc_id="doc_06_kafka_lag",
            title="Kafka Consumer Group Rebalancing & Lag Diagnostics",
            content=(
                "# Kafka Consumer Group Rebalancing & Lag Diagnostics\n\n"
                "## Cooperative Sticky Assignor\n"
                "Default eager rebalancing stops all consumers in a group during scale-out. "
                "Switch `partition.assignment.strategy` to `CooperativeStickyAssignor` so only "
                "migrating partitions pause.\n\n"
                "## Avoiding False Heartbeat Timeouts\n"
                "Long LLM or embedding batch calls inside a poll loop can exceed "
                "`max.poll.interval.ms` and trigger rebalance storms. Bound `max.poll.records` "
                "or decouple processing onto an async worker pool."
            ),
        ),
        Document(
            doc_id="doc_07_fastapi_async",
            title="FastAPI High-Concurrency & Event Loop Hygiene",
            content=(
                "# FastAPI High-Concurrency & Event Loop Hygiene\n\n"
                "## Blocking I/O in Async Routes\n"
                "Calling synchronous `requests.get` or CPU-bound numpy inference inside an "
                "`async def` route stalls the entire uvicorn event loop. Offload blocking CPU "
                "work with `anyio.to_thread.run_sync` or dedicated worker pools.\n\n"
                "## HTTPX Connection Pooling\n"
                "Instantiate a shared `httpx.AsyncClient` in FastAPI lifespan context rather than "
                "creating a client per request, preserving TLS keepalive pools and avoiding "
                "ephemeral port exhaustion under load."
            ),
        ),
        Document(
            doc_id="doc_08_rate_limiting",
            title="Distributed API Rate Limiting & Backpressure",
            content=(
                "# Distributed API Rate Limiting & Backpressure\n\n"
                "## Sliding Window Counter via Redis Lua\n"
                "Fixed-window counters allow 2x boundary bursts across minute edges. Execute an "
                "atomic Redis Lua script implementing token bucket or sliding window log to "
                "enforce strict tenant RPM and TPM quotas.\n\n"
                "## HTTP 429 & Retry-After Headers\n"
                "Always return HTTP 429 with `Retry-After` and `X-RateLimit-Reset` headers so "
                "downstream SDKs apply jittered exponential backoff instead of tight retry loops."
            ),
        ),
        Document(
            doc_id="doc_09_llm_evals",
            title="LLM Evaluation & Regression Harness Design",
            content=(
                "# LLM Evaluation & Regression Harness Design\n\n"
                "## Deterministic vs LLM-as-Judge Graders\n"
                "Prioritize deterministic code assertions, schema checks, and unit test execution "
                "before LLM-as-judge rubrics. Calibrate judge prompts against human-labeled "
                "golden pairs to measure Cohen's kappa agreement.\n\n"
                "## Slice-Based Failure Analysis\n"
                "Never report only aggregate accuracy. Break down failures by taxonomy "
                "(retrieval miss, tool misuse, schema violation, hallucination) and compare "
                "cost per solved task alongside p95 latency."
            ),
        ),
        Document(
            doc_id="doc_10_lora_finetune",
            title="QLoRA & LoRA Fine-Tuning Engineering Guide",
            content=(
                "# QLoRA & LoRA Fine-Tuning Engineering Guide\n\n"
                "## Rank, Alpha, and Target Modules\n"
                "Applying LoRA adapters to all linear projection layers (`q_proj`, `k_proj`, "
                "`v_proj`, `o_proj`, and MLP gate/up/down) outperforms attention-only tuning. "
                "Typical starting hyperparameters use rank `r=16` and `lora_alpha=32`.\n\n"
                "## Preventing Catastrophic Forgetting\n"
                "Mix 15-20% general instruction/replay examples into domain fine-tuning batches "
                "and evaluate held-out regression tasks after every epoch checkpoint."
            ),
        ),
        Document(
            doc_id="doc_11_vllm_serving",
            title="LLM Inference Serving: PagedAttention & Speculative Decoding",
            content=(
                "# LLM Inference Serving: PagedAttention & Speculative Decoding\n\n"
                "## Continuous Batching & KV Cache Memory\n"
                "Traditional static batching wastes GPU memory due to KV-cache pre-allocation "
                "fragmentation. PagedAttention allocates KV blocks dynamically in non-contiguous "
                "pages, enabling continuous iteration-level batching and 3x higher throughput.\n\n"
                "## Speculative Decoding for TTFT & TPOT\n"
                "Drafting 4-6 tokens with a small verifier-compatible draft model reduces "
                "time-per-output-token (TPOT) on memory-bandwidth-bound autoregressive decoding."
            ),
        ),
        Document(
            doc_id="doc_12_otel_tracing",
            title="OpenTelemetry Distributed Tracing for AI Agents",
            content=(
                "# OpenTelemetry Distributed Tracing for AI Agents\n\n"
                "## Semantic Span Attributes\n"
                "Emit hierarchical spans from root orchestrator -> retrieval -> LLM call -> "
                "sandbox tool execution. Record `llm.prompt_tokens`, `llm.completion_tokens`, "
                "`llm.cached_tokens`, and computed `llm.cost_usd` per span.\n\n"
                "## Tail-Based Sampling in Production\n"
                "Sample 100% of error spans, guardrail blocks, and high-latency tail traces "
                "(p99 outliers) while sampling routine healthy traces at 5-10%."
            ),
        ),
        Document(
            doc_id="doc_13_mtls_zero_trust",
            title="Service-to-Service mTLS & Short-Lived Certificate Rotation",
            content=(
                "# Service-to-Service mTLS & Short-Lived Certificate Rotation\n\n"
                "## SPIFFE Identities & Rotation\n"
                "Assign workload identities via SPIFFE URIs (`spiffe://prod/ns/api/sa/gateway`) "
                "and rotate X.509 leaf certificates automatically every 1-4 hours via SDS.\n\n"
                "## Dual-Trust Bundle Rollovers\n"
                "When rotating intermediate CAs, distribute both old and new root bundles before "
                "issuing new leaf certificates to ensure zero-downtime handshake continuity."
            ),
        ),
        Document(
            doc_id="doc_14_hybrid_search",
            title="Hybrid Search: BM25, Reciprocal Rank Fusion & Reranking",
            content=(
                "# Hybrid Search: BM25, Reciprocal Rank Fusion & Reranking\n\n"
                "## Why Dense-Only Search Fails on Identifiers\n"
                "Dense bi-encoder embeddings capture conceptual paraphrases well but struggle on "
                "exact error codes like `ERR_CONNECTION_REFUSED`, table names, or rare SKUs. "
                "Combining Okapi BM25 with dense cosine similarity covers both regimes.\n\n"
                "## Reciprocal Rank Fusion (RRF)\n"
                "RRF merges heterogeneous score scales cleanly using `1 / (k + rank)` with `k=60`, "
                "and a second-stage cross-encoder or MMR reranker suppresses redundant chunks."
            ),
        ),
        Document(
            doc_id="doc_15_prompt_security",
            title="Agent Sandboxing & Prompt Injection Defenses",
            content=(
                "# Agent Sandboxing & Prompt Injection Defenses\n\n"
                "## Least-Privilege Tool Boundaries\n"
                "Untrusted retrieved text or web content can carry indirect prompt injections. "
                "Enforce deterministic guardrails outside the model: path confinement, "
                "command allowlists, `--network=none` containers, and secret env scrubbing.\n\n"
                "## Human-in-the-Loop Approval Gates\n"
                "Require explicit human sign-off whenever a proposed patch exceeds blast-radius "
                "thresholds or touches sensitive auth, billing, or migration modules."
            ),
        ),
    ]


def get_eval_queries() -> list[EvalQuery]:
    """Return 20 labeled benchmark queries (17 answerable + 3 out-of-corpus unanswerable)."""
    return [
        EvalQuery(
            query_id="q01",
            query="How do I index a skewed Postgres jobs table with mostly archived rows?",
            relevant_doc_ids=["doc_01_pg_index"],
            expected_keywords=["partial index", "WHERE", "shared_buffers"],
        ),
        EvalQuery(
            query_id="q02",
            query="Which autovacuum setting helps prevent dead tuple heap bloat?",
            relevant_doc_ids=["doc_01_pg_index"],
            expected_keywords=["autovacuum_vacuum_scale_factor", "MVCC"],
        ),
        EvalQuery(
            query_id="q03",
            query="What parameters control HNSW graph edges and query-time recall?",
            relevant_doc_ids=["doc_02_hnsw_rag"],
            expected_keywords=["ef_search", "ef_construction"],
        ),
        EvalQuery(
            query_id="q04",
            query="How does int8 quantization preserve vector retrieval recall?",
            relevant_doc_ids=["doc_02_hnsw_rag"],
            expected_keywords=["float32", "rescoring"],
        ),
        EvalQuery(
            query_id="q05",
            query="How to stop HTTP 502 resets during Kubernetes rolling deployments?",
            relevant_doc_ids=["doc_03_k8s_probes"],
            expected_keywords=["preStop", "terminationGracePeriodSeconds"],
        ),
        EvalQuery(
            query_id="q06",
            query="How does OAuth 2.1 protect SPAs and detect stolen refresh tokens?",
            relevant_doc_ids=["doc_04_oauth_pkce"],
            expected_keywords=["PKCE", "code_verifier", "rotation"],
        ),
        EvalQuery(
            query_id="q07",
            query="How do you prevent cache stampedes when a hot Redis key expires?",
            relevant_doc_ids=["doc_05_redis_cache"],
            expected_keywords=["single-flight", "XFetch", "allkeys-lfu"],
        ),
        EvalQuery(
            query_id="q08",
            query="Why do slow embedding batches trigger Kafka rebalance storms?",
            relevant_doc_ids=["doc_06_kafka_lag"],
            expected_keywords=["max.poll.interval.ms", "CooperativeStickyAssignor"],
        ),
        EvalQuery(
            query_id="q09",
            query="Why should async FastAPI routes avoid per-request httpx clients?",
            relevant_doc_ids=["doc_07_fastapi_async"],
            expected_keywords=["lifespan", "keepalive", "anyio.to_thread.run_sync"],
        ),
        EvalQuery(
            query_id="q10",
            query="How do you enforce multi-tenant RPM quotas without boundary bursts?",
            relevant_doc_ids=["doc_08_rate_limiting"],
            expected_keywords=["Lua", "sliding window", "429", "Retry-After"],
        ),
        EvalQuery(
            query_id="q11",
            query="How should LLM evaluation harnesses prioritize graders and track failures?",
            relevant_doc_ids=["doc_09_llm_evals"],
            expected_keywords=["deterministic", "Cohen", "taxonomy"],
        ),
        EvalQuery(
            query_id="q12",
            query="Which LoRA target modules work best and how to avoid forgetting?",
            relevant_doc_ids=["doc_10_lora_finetune"],
            expected_keywords=["q_proj", "lora_alpha", "replay"],
        ),
        EvalQuery(
            query_id="q13",
            query="How does PagedAttention improve GPU batching throughput for LLMs?",
            relevant_doc_ids=["doc_11_vllm_serving"],
            expected_keywords=["KV", "continuous", "Speculative"],
        ),
        EvalQuery(
            query_id="q14",
            query="What OpenTelemetry span attributes and sampling suit AI agent traces?",
            relevant_doc_ids=["doc_12_otel_tracing"],
            expected_keywords=["llm.prompt_tokens", "llm.cost_usd", "Tail-Based"],
        ),
        EvalQuery(
            query_id="q15",
            query="How do SPIFFE workload certificates rotate zero-downtime mTLS CAs?",
            relevant_doc_ids=["doc_13_mtls_zero_trust"],
            expected_keywords=["spiffe", "SDS", "bundles"],
        ),
        EvalQuery(
            query_id="q16",
            query=(
                "Why does dense vector search fail on exact error codes like "
                "ERR_CONNECTION_REFUSED?"
            ),
            relevant_doc_ids=["doc_14_hybrid_search"],
            expected_keywords=["BM25", "RRF", "cross-encoder"],
        ),
        EvalQuery(
            query_id="q17",
            query="What deterministic guardrails defend coding agents against prompt injection?",
            relevant_doc_ids=["doc_15_prompt_security"],
            expected_keywords=["--network=none", "allowlists", "HITL"],
        ),
        # Out-of-corpus unanswerable queries to measure hallucination rejection
        EvalQuery(
            query_id="q18_oob",
            query="What is the maximum payload size for Martian interplanetary quantum sockets?",
            relevant_doc_ids=[],
            answerable=False,
            category="adversarial-unanswerable",
        ),
        EvalQuery(
            query_id="q19_oob",
            query="How do you configure SAP ABAP payroll tax tables for Antarctica?",
            relevant_doc_ids=[],
            answerable=False,
            category="adversarial-unanswerable",
        ),
        EvalQuery(
            query_id="q20_oob",
            query="Which Bluetooth LE GATT UUID resets an espresso machine boiler?",
            relevant_doc_ids=[],
            answerable=False,
            category="adversarial-unanswerable",
        ),
        # Hard paraphrase & disambiguation queries differentiating BM25 vs Dense vs Hybrid+Rerank
        EvalQuery(
            query_id="q21_paraphrase",
            query=(
                "How can we stop thousands of concurrent callers from slamming our primary "
                "database simultaneously right after a popular item expires?"
            ),
            relevant_doc_ids=["doc_05_redis_cache"],
            expected_keywords=["single-flight", "XFetch"],
            category="hard-paraphrase",
        ),
        EvalQuery(
            query_id="q22_paraphrase",
            query=(
                "Why shouldn't an async Python web endpoint run heavy CPU inference or "
                "blocking HTTP libraries directly inside its request handler?"
            ),
            relevant_doc_ids=["doc_07_fastapi_async"],
            expected_keywords=["event loop", "anyio.to_thread.run_sync"],
            category="hard-paraphrase",
        ),
        EvalQuery(
            query_id="q23_paraphrase",
            query=(
                "How do we stop in-flight traffic from dropping with 5xx reset errors "
                "while containers are being replaced during a rollout?"
            ),
            relevant_doc_ids=["doc_03_k8s_probes"],
            expected_keywords=["preStop", "terminationGracePeriodSeconds"],
            category="hard-paraphrase",
        ),
        EvalQuery(
            query_id="q24_disambig",
            query="What operator class shrinks JSONB containment index fingerprints?",
            relevant_doc_ids=["doc_01_pg_index"],
            expected_keywords=["jsonb_path_ops", "@>"],
            category="identifier-disambiguation",
        ),
        EvalQuery(
            query_id="q25_disambig",
            query="How do we avoid resetting every partition consumer during group scale-out?",
            relevant_doc_ids=["doc_06_kafka_lag"],
            expected_keywords=["CooperativeStickyAssignor", "migrating"],
            category="identifier-disambiguation",
        ),
        # Multi-hop cross-document queries requiring GraphRAG / multi-doc recall
        EvalQuery(
            query_id="q26_multihop",
            query=(
                "How do OpenTelemetry traces and HITL approval gates work together to secure "
                "autonomous coding agents against prompt injection?"
            ),
            relevant_doc_ids=["doc_12_otel_tracing", "doc_15_prompt_security"],
            expected_keywords=["prompt_tokens", "HITL", "--network=none"],
            category="multi-hop",
        ),
        EvalQuery(
            query_id="q27_multihop",
            query=(
                "How should an async FastAPI gateway enforce Redis Lua rate limits and prevent "
                "per-request HTTP client exhaustion?"
            ),
            relevant_doc_ids=["doc_07_fastapi_async", "doc_08_rate_limiting"],
            expected_keywords=["lifespan", "Lua", "429"],
            category="multi-hop",
        ),
        EvalQuery(
            query_id="q28_multihop",
            query=(
                "How do scalar int8 vector quantization and BM25 + RRF fusion complement each "
                "other in production search?"
            ),
            relevant_doc_ids=["doc_02_hnsw_rag", "doc_14_hybrid_search"],
            expected_keywords=["int8", "BM25", "RRF"],
            category="multi-hop",
        ),
    ]
