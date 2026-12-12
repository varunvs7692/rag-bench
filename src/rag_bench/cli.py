"""Typer CLI for RAG Bench queries, IR evaluation benchmarks, and API server."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from rag_bench.chunking import chunk_documents
from rag_bench.corpus import get_sample_corpus
from rag_bench.evals import render_rag_benchmark_markdown, run_rag_benchmark
from rag_bench.generator import GroundedRagPipeline
from rag_bench.models import ChunkingStrategy, RetrievalStrategy, get_settings
from rag_bench.retrieval import HybridRagIndex

app = typer.Typer(name="ragbench", help="RAG Bench CLI: Hybrid retrieval, evals, and gateway.")
console = Console()


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Question to answer from indexed corpus.")],
    strategy: Annotated[
        RetrievalStrategy, typer.Option(help="Retrieval mode.")
    ] = RetrievalStrategy.HYBRID_RRF_RERANK,
    chunking: Annotated[
        ChunkingStrategy, typer.Option(help="Chunking strategy.")
    ] = ChunkingStrategy.MARKDOWN,
) -> None:
    """Query the hybrid RAG pipeline and display grounded answer with citations."""
    docs = get_sample_corpus()
    chunks = chunk_documents(docs, strategy=chunking)
    index = HybridRagIndex(chunks)
    pipeline = GroundedRagPipeline(index=index, settings=get_settings())

    resp = asyncio.run(pipeline.answer(question, strategy=strategy))
    console.print(
        Panel(escape(resp.answer), title=f"Answer (faithfulness={resp.faithfulness_score})")
    )
    for c in resp.citations:
        console.print(f"- [cyan]{c.chunk_id}[/cyan] ({c.heading_path}) score={c.score}")


@app.command("eval")
def eval_cmd(
    out: Annotated[
        Path | None, typer.Option(help="Optional path to save Markdown benchmark report.")
    ] = None,
) -> None:
    """Run the 5-arm chunking & retrieval benchmark across 20 queries."""
    summaries = asyncio.run(run_rag_benchmark(settings=get_settings()))
    md = render_rag_benchmark_markdown(summaries)
    console.print(md)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        console.print(f"Saved report to [cyan]{out}[/cyan]")


@app.command("scifact")
def scifact_cmd(
    corpus_limit: Annotated[int, typer.Option(help="SciFact docs (0 = full 5183 corpus).")] = 350,
    query_limit: Annotated[
        int, typer.Option(help="SciFact test queries (0 = all test queries).")
    ] = 30,
) -> None:
    """Evaluate Contextual BM25, RRF, ColBERT MaxSim, and BGE+CrossEncoder on BeIR/SciFact."""
    from rag_bench.beir_scifact import run_scifact_benchmark

    arms = run_scifact_benchmark(
        corpus_limit=corpus_limit,
        query_limit=query_limit,
        use_neural_rerank=True,
    )
    for arm in arms:
        console.print(
            f"[cyan]{arm.arm_name:26s}[/cyan] docs={arm.corpus_docs} q={arm.num_queries} "
            f"R@1={arm.recall_at_1:.3f} R@10={arm.recall_at_10:.3f} "
            f"MRR@10={arm.mrr_at_10:.3f} NDCG@10={arm.ndcg_at_10:.3f} p95={arm.p95_latency_ms}ms"
        )


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8001,
) -> None:
    """Launch the RAG Bench FastAPI gateway and interactive UI."""
    from rag_bench.api import create_app

    uvicorn.run(create_app(get_settings()), host=host, port=port)


if __name__ == "__main__":
    app()
