"""Typer CLI for RAG Bench queries, IR evaluation benchmarks, and API server."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict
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
    """Run the 7-arm chunking & retrieval benchmark across 28 queries."""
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


@app.command("contrastive-train")
def contrastive_train_cmd(
    triples: Annotated[int, typer.Option(help="BM25 hard-negative train triples.")] = 128,
    epochs: Annotated[int, typer.Option(help="InfoNCE epochs.")] = 2,
    eval_corpus: Annotated[int, typer.Option(help="Held-out eval corpus size (0 = all).")] = 1000,
    eval_queries: Annotated[int, typer.Option(help="Held-out eval queries (0 = all).")] = 80,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Fine-tune BGE-small via BM25 hard-negative InfoNCE & evaluate Before vs After."""
    from rag_bench.beir_multi import save_rag_research_section
    from rag_bench.contrastive_finetune import finetune_bge_contrastive

    report = finetune_bge_contrastive(
        max_train_triples=triples,
        epochs=epochs,
        eval_corpus_limit=eval_corpus,
        eval_query_limit=eval_queries,
    )
    save_rag_research_section("contrastive", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    console.print(
        f"[cyan]Trained on {report.train_triples} BM25 hard-neg triples "
        f"({report.train_sec}s)[/cyan] | "
        f"Loss {report.initial_infonce_loss:.3f}->{report.final_infonce_loss:.3f} | "
        f"Held-out nDCG@10: {report.before_ndcg_at_10:.4f} -> {report.after_ndcg_at_10:.4f} "
        f"(delta={report.ndcg_delta:+.4f})"
    )


@app.command("beir-multi")
def beir_multi_cmd(
    corpus_limit: Annotated[int, typer.Option(help="Docs per dataset (0 = full).")] = 800,
    query_limit: Annotated[int, typer.Option(help="Test queries per dataset (0 = full).")] = 50,
    use_neural: Annotated[bool, typer.Option(help="Evaluate BGE neural arms.")] = True,
    finetuned_dir: Annotated[
        Path | None, typer.Option(help="Optional fine-tuned BGE directory.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON array.")] = False,
) -> None:
    """Benchmark SciFact + NFCorpus across lexical, dense zero-shot, & fine-tuned BGE."""
    from rag_bench.beir_multi import run_multi_beir_benchmark, save_rag_research_section

    default_ft = Path.home() / ".cache" / "rag-bench" / "bge-scifact-contrastive"
    eff_ft = finetuned_dir or (default_ft if default_ft.exists() else None)
    arms = run_multi_beir_benchmark(
        datasets=("scifact", "nfcorpus"),
        corpus_limit=corpus_limit,
        query_limit=query_limit,
        use_neural=use_neural,
        finetuned_bge_dir=eff_ft,
    )
    payload = [asdict(a) for a in arms]
    save_rag_research_section("beir_multi", payload)
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return
    for arm in arms:
        console.print(
            f"[cyan]{arm.dataset:9s}[/cyan] {arm.arm_name:32s} "
            f"R@1={arm.recall_at_1:.3f} R@10={arm.recall_at_10:.3f} "
            f"MRR@10={arm.mrr_at_10:.3f} nDCG@10={arm.ndcg_at_10:.3f}"
        )


@app.command("judge-calibrate")
def judge_calibrate_cmd(
    include_nli: Annotated[
        bool, typer.Option("--nli", help="Include NLI DeBERTa-v3 judge.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Evaluate faithfulness judges (lexical, MS-MARCO, NLI DeBERTa) against human labels."""
    from rag_bench.beir_multi import save_rag_research_section
    from rag_bench.judge import evaluate_judge_calibration

    backends = ["lexical", "msmarco"]
    if include_nli:
        backends.append("nli_deberta")
    reports = [evaluate_judge_calibration(backend=b).model_dump(mode="json") for b in backends]
    save_rag_research_section("judge_calibration", reports)
    if json_out:
        typer.echo(json.dumps(reports, indent=2))
        return
    for rep in reports:
        console.print(
            f"[cyan]{rep['backend']:12s}[/cyan] acc={rep['accuracy']:.3f} "
            f"F1={rep['f1']:.3f} kappa={rep['cohen_kappa']:.3f}"
        )


@app.command("nli-sweep")
def nli_sweep_cmd(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Sweep DeBERTa NLI entailment threshold on dev split & score frozen held-out half."""
    from rag_bench.beir_multi import save_rag_research_section
    from rag_bench.judge import sweep_nli_calibration

    report = sweep_nli_calibration()
    save_rag_research_section("nli_threshold_sweep", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    console.print(
        f"[green]Selected threshold={report.selected_threshold:.2f}[/green] | "
        f"Held-out F1={report.heldout_f1:.3f} kappa={report.heldout_cohen_kappa:.3f} "
        f"(vs default 0.45 F1={report.default_045_heldout_f1:.3f})"
    )


@app.command("contrastive-ablation")
def contrastive_ablation_cmd(
    triples: Annotated[int, typer.Option(help="Train triples per condition.")] = 128,
    epochs: Annotated[int, typer.Option(help="InfoNCE training epochs.")] = 2,
    scifact_corpus: Annotated[int, typer.Option(help="SciFact corpus size (0 = all).")] = 0,
    scifact_queries: Annotated[int, typer.Option(help="SciFact queries (0 = all).")] = 0,
    nfcorpus_corpus: Annotated[int, typer.Option(help="NFCorpus corpus size (0 = all).")] = 0,
    nfcorpus_queries: Annotated[int, typer.Option(help="NFCorpus test queries.")] = 100,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Run controlled Zero-Shot vs Random-Neg vs BM25 Hard-Neg InfoNCE + bootstrap CIs."""
    from rag_bench.beir_multi import save_rag_research_section
    from rag_bench.contrastive_finetune import run_contrastive_ablation

    report = run_contrastive_ablation(
        max_train_triples=triples,
        epochs=epochs,
        scifact_corpus_limit=scifact_corpus,
        scifact_query_limit=scifact_queries,
        nfcorpus_corpus_limit=nfcorpus_corpus,
        nfcorpus_query_limit=nfcorpus_queries,
    )
    save_rag_research_section("contrastive_ablation", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    b_hs = report.hard_vs_zeroshot_scifact
    b_hr = report.hard_vs_random_scifact
    console.print(
        f"[green]SciFact ({report.scifact_docs}d x {report.scifact_queries}q)[/green] "
        f"ZS={report.zero_shot_scifact.ndcg_at_10:.4f} | "
        f"Rand={report.random_neg_scifact.ndcg_at_10:.4f} | "
        f"Hard={report.hard_neg_scifact.ndcg_at_10:.4f} "
        f"(Hard-ZS={b_hs.mean_delta:+.4f}, p={b_hs.p_value:.4f}; "
        f"Hard-Rand={b_hr.mean_delta:+.4f}, p={b_hr.p_value:.4f})"
    )


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _validate_output_path(output: Path) -> None:
    if output.exists() and output.is_dir():
        raise typer.BadParameter(f"--output path is a directory: {output}", param_hint="--output")


def _write_text_lf(output: Path, text: str) -> None:
    _validate_output_path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text if text.endswith("\n") else f"{text}\n")
    except OSError as exc:
        raise typer.BadParameter(
            f"Failed to write --output '{output}': {exc}", param_hint="--output"
        ) from exc


def _load_baseline_payload(baseline: Path) -> dict[str, object] | list[object]:
    from rag_bench.eval_diff import parse_baseline_arms

    if not baseline.exists():
        raise typer.BadParameter(
            f"--baseline file not found: {baseline}", param_hint="--baseline"
        )
    if baseline.is_dir():
        raise typer.BadParameter(
            f"--baseline path is a directory: {baseline}", param_hint="--baseline"
        )
    try:
        raw_text = baseline.read_text(encoding="utf-8")
        payload: object = json.loads(raw_text, parse_constant=_reject_json_constant)
        parse_baseline_arms(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise typer.BadParameter(
            f"Invalid --baseline file '{baseline}': {exc}", param_hint="--baseline"
        ) from exc
    if not isinstance(payload, (dict, list)):
        raise typer.BadParameter(
            f"Invalid --baseline root type in '{baseline}'", param_hint="--baseline"
        )
    return payload


@app.command("eval-gate")
def eval_gate_cmd(
    min_ndcg: Annotated[float, typer.Option(help="Minimum allowed best nDCG@10.")] = 0.50,
    corpus_limit: Annotated[int, typer.Option(help="Docs per BeIR dataset.")] = 400,
    query_limit: Annotated[int, typer.Option(help="Queries per BeIR dataset.")] = 25,
    baseline: Annotated[
        Path | None,
        typer.Option(help="Optional baseline BeIR JSON file for per-arm regression diffing."),
    ] = None,
    max_drop: Annotated[
        float,
        typer.Option(help="Maximum allowed nDCG@10 drop vs baseline."),
    ] = 0.015,
    output: Annotated[
        Path | None,
        typer.Option(help="Optional path to write JSON gate result (UTF-8, LF line endings)."),
    ] = None,
) -> None:
    """CI regression gate: fails with exit code 1 if nDCG@10 drops below floor or baseline."""
    from rag_bench.beir_multi import check_eval_regression_gate, run_multi_beir_benchmark
    from rag_bench.eval_diff import compare_eval_baseline

    if not math.isfinite(min_ndcg):
        raise typer.BadParameter(
            f"--min-ndcg must be finite, got {min_ndcg!r}", param_hint="--min-ndcg"
        )
    if not math.isfinite(max_drop) or max_drop < 0.0:
        raise typer.BadParameter(
            f"--max-drop must be a finite number >= 0, got {max_drop!r}", param_hint="--max-drop"
        )
    if output is not None:
        _validate_output_path(output)
    baseline_payload = _load_baseline_payload(baseline) if baseline is not None else None

    arms = run_multi_beir_benchmark(
        datasets=("scifact", "nfcorpus"),
        corpus_limit=corpus_limit,
        query_limit=query_limit,
        use_neural=False,
    )
    gate = check_eval_regression_gate(arms, min_ndcg=min_ndcg)
    if baseline_payload is None:
        json_text = gate.model_dump_json(indent=2)
        passed = gate.passed
    else:
        try:
            diff = compare_eval_baseline(arms, baseline_payload, max_drop=max_drop)
        except ValueError as exc:
            hint = "--baseline" if "arms[" not in str(exc) else None
            raise typer.BadParameter(str(exc), param_hint=hint) from exc
        merged = gate.model_dump(mode="json")
        passed = gate.passed and diff.passed
        merged["passed"] = passed
        merged["violations"] = list(gate.violations) + list(diff.violations)
        merged["baseline_diff"] = diff.model_dump(mode="json")
        json_text = json.dumps(merged, indent=2, allow_nan=False)

    if output is not None:
        _write_text_lf(output, json_text)
    typer.echo(json_text)
    if not passed:
        raise typer.Exit(code=1)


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
