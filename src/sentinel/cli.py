"""Sentinel-RCA CLI entrypoint.

Run ``sentinel --help`` after install for the full command list.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from sentinel.config import get_settings
from sentinel.logging import configure_logging, get_logger

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.callback()
def _root() -> None:
    """Sentinel-RCA: autonomous multi-agent RCA."""
    configure_logging()


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
ingest_app = typer.Typer(help="Ingest log data")
app.add_typer(ingest_app, name="ingest")


@ingest_app.command("loghub")
def ingest_loghub(
    dataset: str = typer.Option("hdfs", help="Dataset name: hdfs | bgl"),
    path: Path = typer.Option(..., exists=True, help="Path to Loghub raw file"),
    limit: int = typer.Option(50_000, help="Cap total events ingested"),
    no_embed: bool = typer.Option(False, help="Skip template embeddings"),
) -> None:
    """Ingest a Loghub dataset."""
    from sentinel.ingestion.loghub import load_dataset
    from sentinel.ingestion.pipeline import ingest_events

    events = load_dataset(dataset, path, limit=limit)
    stats = ingest_events(events, embed_templates=not no_embed)
    console.print(f"[green]Ingested {stats.events_written:,} events[/green]")
    console.print(f"  new templates:  {stats.new_templates:,}")
    console.print(f"  skipped:        {stats.skipped_invalid:,}")
    console.print(f"  by service:     {stats.by_service}")


# --------------------------------------------------------------------------- #
# Knowledge base
# --------------------------------------------------------------------------- #
kb_app = typer.Typer(help="Knowledge base management")
app.add_typer(kb_app, name="kb")


@kb_app.command("load")
def kb_load() -> None:
    """Load postmortems and runbooks from disk into Postgres."""
    from sentinel.retrieval.loader import load_postmortems, load_runbooks

    n_pm = load_postmortems()
    n_rb = load_runbooks()
    console.print(f"[green]Loaded {n_pm} postmortems, {n_rb} runbooks[/green]")


@kb_app.command("search")
def kb_search(
    query: str = typer.Argument(..., help="Query string"),
    top_k: int = typer.Option(5, help="Number of results"),
) -> None:
    """Test the hybrid retriever from the command line."""
    from sentinel.retrieval import HybridRetriever

    r = HybridRetriever()
    r.refresh()
    docs = r.search(query, top_k=top_k)
    table = Table(title=f'Top {top_k} for: "{query}"')
    table.add_column("Score", justify="right")
    table.add_column("Kind")
    table.add_column("ID")
    table.add_column("Title")
    for d in docs:
        table.add_row(f"{d.score:.3f}", d.kind, d.doc_id, d.title)
    console.print(table)


# --------------------------------------------------------------------------- #
# Investigate
# --------------------------------------------------------------------------- #
@app.command("investigate")
def investigate(
    bundle_path: Path = typer.Argument(
        ..., exists=True, help="Path to a JSON IncidentBundle"
    ),
    no_persist: bool = typer.Option(False, help="Skip writing to Postgres"),
    output: Path | None = typer.Option(None, help="Write result JSON here"),
) -> None:
    """Run the agent graph on a single incident bundle JSON."""
    from sentinel.agents import run_investigation
    from sentinel.schemas import IncidentBundle

    bundle = IncidentBundle.model_validate_json(bundle_path.read_text())
    result = run_investigation(bundle, persist=not no_persist)

    if result.synthesis:
        console.rule(f"[bold]Investigation: {result.investigation_id}[/bold]")
        console.print(f"[cyan]Root cause:[/cyan] {result.synthesis.root_cause}")
        console.print(f"[cyan]Confidence:[/cyan] {result.synthesis.confidence:.2f}")
        console.print(f"[cyan]Blast radius:[/cyan] {result.synthesis.blast_radius}")
        console.print(f"[cyan]Cost:[/cyan] ${result.total_cost_usd:.4f}")
        console.print(f"[cyan]Tokens:[/cyan] {result.total_tokens:,}")
        console.print("\n[cyan]Recommendations:[/cyan]")
        for i, rec in enumerate(result.synthesis.recommendations, start=1):
            console.print(f"  {i}. [{rec.risk}] {rec.title}")
    else:
        console.print(f"[yellow]Investigation status: {result.status}[/yellow]")
        if result.error:
            console.print(f"[red]Error: {result.error}[/red]")

    if output:
        output.write_text(result.model_dump_json(indent=2))
        console.print(f"[green]Result written to {output}[/green]")


# --------------------------------------------------------------------------- #
# Eval
# --------------------------------------------------------------------------- #
eval_app = typer.Typer(help="Evaluation harness")
app.add_typer(eval_app, name="eval")


@eval_app.command("replay")
def eval_replay(
    suite: str = typer.Option("golden", help="Suite name"),
    grade: bool = typer.Option(True, help="Run groundedness grader"),
    persist: bool = typer.Option(False, help="Persist investigations to DB"),
    output: Path = typer.Option(
        Path("eval_results.json"), help="Write aggregate metrics here"
    ),
) -> None:
    """Replay the golden incident set and compute metrics."""
    from sentinel.eval import replay_suite
    from sentinel.eval.replay import save_metrics

    metrics, _pairs = replay_suite(
        suite=suite, grade_groundedness=grade, persist_investigations=persist
    )
    save_metrics(metrics, output)

    table = Table(title=f"Eval metrics — suite={metrics.suite}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k, v in metrics.model_dump().items():
        if k == "suite":
            continue
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        else:
            table.add_row(k, str(v))
    console.print(table)


@eval_app.command("regression")
def eval_regression(
    new: Path = typer.Argument(..., exists=True, help="New metrics JSON"),
    baseline: Path = typer.Argument(..., exists=True, help="Baseline metrics JSON"),
) -> None:
    """Check whether new metrics regress vs a baseline. Exits 1 on regression."""
    from sentinel.eval.replay import check_regression, load_baseline
    from sentinel.schemas import EvalMetrics

    new_m = EvalMetrics.model_validate_json(new.read_text())
    base_m = load_baseline(baseline)
    if base_m is None:
        console.print("[yellow]No baseline; skipping[/yellow]")
        raise typer.Exit(0)
    regressed, reasons = check_regression(new_m, base_m)
    if regressed:
        console.print("[red]REGRESSION DETECTED:[/red]")
        for r in reasons:
            console.print(f"  - {r}")
        raise typer.Exit(1)
    console.print("[green]No regression[/green]")


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
@app.command("config")
def show_config() -> None:
    """Print the resolved settings."""
    s = get_settings()
    payload = s.model_dump()
    # Redact secrets
    for k in payload:
        if "key" in k.lower():
            payload[k] = "***" if payload[k] else ""
    console.print_json(json.dumps(payload, default=str))


if __name__ == "__main__":
    app()
