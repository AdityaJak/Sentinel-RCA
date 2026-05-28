"""Replay harness for the golden incident suite.

This is the regression-test surface for the agent graph. CI runs this on
every PR; metrics that degrade by more than ``replay_regression_threshold``
fail the build.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sentinel.agents import run_investigation
from sentinel.config import get_settings
from sentinel.eval.groundedness import grade_one
from sentinel.eval.metrics import compute_metrics
from sentinel.logging import get_logger
from sentinel.schemas import EvalMetrics, GoldenIncident, InvestigationResult

log = get_logger(__name__)


def load_golden_set(path: Path | None = None) -> list[GoldenIncident]:
    """Load the labeled golden incident set from JSON."""
    settings = get_settings()
    path = path or settings.golden_set_path
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return [GoldenIncident.model_validate(d) for d in data]


def replay_suite(
    *,
    suite: str = "golden",
    grade_groundedness: bool = True,
    persist_investigations: bool = False,
) -> tuple[EvalMetrics, list[tuple[GoldenIncident, InvestigationResult, int]]]:
    """Replay the golden set through the agent graph and compute metrics.

    Returns the aggregate metrics plus the per-incident (golden, result, latency_ms)
    triples for downstream reporting.
    """
    golden = load_golden_set()
    log.info("replay_start", suite=suite, n=len(golden))

    pairs: list[tuple[GoldenIncident, InvestigationResult, int]] = []
    groundedness_scores: list[float] = []

    for i, gi in enumerate(golden, start=1):
        log.info("replay_incident", i=i, of=len(golden), incident_id=gi.incident_id)
        t0 = time.perf_counter()
        result = run_investigation(gi.bundle, persist=persist_investigations)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        pairs.append((gi, result, latency_ms))

        if grade_groundedness and result.synthesis:
            synth_text = (
                f"Root cause: {result.synthesis.root_cause}\n"
                f"Blast radius: {result.synthesis.blast_radius}\n"
                f"Contributing factors: "
                f"{'; '.join(result.synthesis.contributing_factors)}\n"
                + "\n".join(
                    f"Recommendation: {r.title} — {r.rationale}"
                    for r in result.synthesis.recommendations
                )
            )
            try:
                g_score = grade_one(
                    bundle=gi.bundle,
                    retrieved=result.retrieved_docs,
                    synthesis_text=synth_text,
                )
            except Exception as e:  # noqa: BLE001
                log.warning("groundedness_failed", error=str(e))
                g_score = 0.0
            groundedness_scores.append(g_score)

    metrics = compute_metrics(
        suite, pairs, groundedness_scores=groundedness_scores or None
    )
    log.info("replay_complete", **metrics.model_dump())
    return metrics, pairs


def check_regression(
    metrics: EvalMetrics, baseline: EvalMetrics, threshold: float | None = None
) -> tuple[bool, list[str]]:
    """Return (regressed, reasons). Used by CI gate."""
    settings = get_settings()
    threshold = threshold if threshold is not None else settings.replay_regression_threshold
    reasons: list[str] = []

    def _check(name: str, new: float, old: float, *, higher_is_better: bool = True) -> None:
        if higher_is_better:
            if new < old - threshold:
                reasons.append(
                    f"{name} regressed: {new:.3f} vs baseline {old:.3f} "
                    f"(threshold {threshold})"
                )
        else:
            if new > old + threshold:
                reasons.append(
                    f"{name} regressed: {new:.3f} vs baseline {old:.3f} "
                    f"(threshold {threshold})"
                )

    _check("triage_recall", metrics.triage_recall, baseline.triage_recall)
    _check(
        "root_cause_keyword_recall",
        metrics.root_cause_keyword_recall,
        baseline.root_cause_keyword_recall,
    )
    _check(
        "service_identification_jaccard",
        metrics.service_identification_jaccard,
        baseline.service_identification_jaccard,
    )
    _check(
        "recommendation_theme_recall",
        metrics.recommendation_theme_recall,
        baseline.recommendation_theme_recall,
    )
    _check("groundedness_rate", metrics.groundedness_rate, baseline.groundedness_rate)
    _check(
        "mean_cost_usd",
        metrics.mean_cost_usd,
        baseline.mean_cost_usd,
        higher_is_better=False,
    )

    return bool(reasons), reasons


def save_metrics(metrics: EvalMetrics, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(metrics.model_dump_json(indent=2))


def load_baseline(path: Path) -> EvalMetrics | None:
    if not path.exists():
        return None
    return EvalMetrics.model_validate_json(path.read_text())
