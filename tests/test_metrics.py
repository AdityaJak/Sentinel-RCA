"""Tests for eval metrics: keyword recall, Jaccard, percentile, regression."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from sentinel.eval.metrics import (
    IncidentScore,
    _jaccard,
    _keyword_recall,
    _percentile,
    _theme_recall,
    compute_metrics,
    score_investigation,
)
from sentinel.eval.replay import check_regression
from sentinel.schemas import (
    EvalMetrics,
    GoldenIncident,
    IncidentBundle,
    InvestigationResult,
    Recommendation,
    Synthesis,
    TriageVerdict,
)


# --------------------------------------------------------------------------- #
# Atomic helpers
# --------------------------------------------------------------------------- #
def test_keyword_recall_perfect_when_all_present():
    assert _keyword_recall(["redis", "pool"], "redis pool exhausted") == 1.0


def test_keyword_recall_partial():
    score = _keyword_recall(["redis", "pool", "missing"], "redis pool exhausted")
    assert score == pytest.approx(2 / 3)


def test_keyword_recall_empty_expected_is_one():
    assert _keyword_recall([], "anything") == 1.0


def test_jaccard_basic():
    assert _jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert _jaccard(["a"], ["a"]) == 1.0
    assert _jaccard([], []) == 1.0
    assert _jaccard(["a"], ["b"]) == 0.0


def test_theme_recall_fuzzy():
    # "rollback deploy" should match "we rolled back the deploy"
    score = _theme_recall(["rollback deploy"], "we rolled back the deploy")
    assert score == 1.0


def test_percentile_p50_p95():
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert _percentile(vals, 50) == 5
    assert _percentile(vals, 95) == 10
    assert _percentile([], 95) == 0.0


# --------------------------------------------------------------------------- #
# Scoring + aggregation
# --------------------------------------------------------------------------- #
def _golden() -> GoldenIncident:
    ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    bundle = IncidentBundle(
        incident_id="INC-T",
        detected_at=ts,
        primary_service="checkout-api",
        alert_summary="errors",
        severity="SEV2",
    )
    return GoldenIncident(
        incident_id="INC-T",
        bundle=bundle,
        expected_root_cause="Redis pool exhaustion",
        expected_root_cause_keywords=["redis", "pool"],
        expected_affected_services=["checkout-api", "redis-cache"],
        expected_recommendation_themes=["rollback deploy", "pool size"],
        expected_severity="SEV2",
        historical_mttr_minutes=20,
    )


def _result(*, with_synthesis: bool = True) -> InvestigationResult:
    ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    triage = TriageVerdict(
        is_real_incident=True,
        confidence=0.9,
        suspected_categories=["resource-exhaustion"],
        affected_services=["checkout-api", "redis-cache"],
        summary="pool exhausted",
        next_action="investigate",
    )
    synth = (
        Synthesis(
            root_cause="Redis connection pool exhaustion from deploy",
            confidence=0.85,
            blast_radius="38% of checkout",
            contributing_factors=["no canary"],
            recommendations=[
                Recommendation(
                    title="Rollback deploy",
                    rationale="restores prior call pattern",
                    steps=["kubectl rollout undo"],
                    risk="low",
                ),
                Recommendation(
                    title="Increase pool size",
                    rationale="long-term fix",
                    steps=["set REDIS_POOL=200"],
                    risk="medium",
                ),
            ],
        )
        if with_synthesis
        else None
    )
    return InvestigationResult(
        investigation_id="INV-T",
        incident_id="INC-T",
        started_at=ts,
        finished_at=ts,
        status="success" if with_synthesis else "cost_capped",
        triage=triage,
        synthesis=synth,
        total_cost_usd=0.012,
        total_tokens=4200,
    )


def test_score_investigation_full_credit():
    s = score_investigation(_golden(), _result(), latency_ms=1500)
    assert s.triage_correct
    assert s.is_real_expected
    assert s.is_real_predicted
    assert s.root_cause_keyword_recall == 1.0
    assert s.service_jaccard == 1.0
    assert s.recommendation_theme_recall == 1.0


def test_score_investigation_handles_missing_synthesis():
    s = score_investigation(_golden(), _result(with_synthesis=False))
    assert s.root_cause_keyword_recall == 0.0
    assert s.recommendation_theme_recall == 0.0
    # Triage still scored: expected real, predicted real -> correct
    assert s.triage_correct


def _dismiss_golden() -> GoldenIncident:
    ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    bundle = IncidentBundle(
        incident_id="INC-NOISE",
        detected_at=ts,
        primary_service="data-warehouse",
        alert_summary="recurring nightly batch CPU spike",
        severity="SEV3",
    )
    return GoldenIncident(
        incident_id="INC-NOISE",
        bundle=bundle,
        expected_is_real_incident=False,
        expected_root_cause="Not an incident; scheduled batch job",
        expected_root_cause_keywords=["scheduled", "batch"],
        expected_affected_services=["data-warehouse"],
        expected_recommendation_themes=["no action"],
        expected_severity="SEV4",
        historical_mttr_minutes=0,
    )


def _dismissed_result() -> InvestigationResult:
    """Graph correctly dismissed at triage: is_real_incident False, no synthesis."""
    ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    triage = TriageVerdict(
        is_real_incident=False,
        confidence=0.95,
        suspected_categories=["scheduled"],
        affected_services=[],
        summary="recurring scheduled batch load; not an incident",
        next_action="dismiss",
    )
    return InvestigationResult(
        investigation_id="INV-NOISE",
        incident_id="INC-NOISE",
        started_at=ts,
        finished_at=ts,
        status="success",
        triage=triage,
        synthesis=None,
        total_cost_usd=0.001,
        total_tokens=600,
    )


def test_dismiss_case_correctly_scored_when_dismissed():
    s = score_investigation(_dismiss_golden(), _dismissed_result())
    assert s.is_real_expected is False
    assert s.is_real_predicted is False
    assert s.triage_correct  # correctly dismissed


def test_dismiss_case_scored_wrong_when_flagged_real():
    # Triage wrongly says this noise is a real incident -> false positive
    s = score_investigation(_dismiss_golden(), _result())
    assert s.is_real_expected is False
    assert s.is_real_predicted is True
    assert not s.triage_correct


def test_compute_metrics_precision_recall_with_dismiss_cases():
    # 2 real (both caught) + 2 dismiss (one correctly dismissed, one false-positive)
    pairs = [
        (_golden(), _result(), 1000),                       # TP
        (_golden(), _result(), 1200),                       # TP
        (_dismiss_golden(), _dismissed_result(), 300),      # TN
        (_dismiss_golden(), _result(), 1500),               # FP (flagged noise as real)
    ]
    m = compute_metrics("mixed", pairs)
    assert m.n_incidents == 4
    # TP=2, FP=1, FN=0 -> precision 2/3, recall 2/2
    assert m.triage_precision == pytest.approx(2 / 3)
    assert m.triage_recall == pytest.approx(1.0)
    # Quality metrics averaged over the 2 REAL incidents only (both perfect)
    assert m.root_cause_keyword_recall == pytest.approx(1.0)


def test_compute_metrics_quality_excludes_dismiss_cases():
    # One real (perfect synthesis) + one correctly-dismissed (no synthesis).
    # If dismiss were included, root_cause_keyword_recall would be ~0.5; it must be 1.0.
    pairs = [
        (_golden(), _result(), 1000),
        (_dismiss_golden(), _dismissed_result(), 300),
    ]
    m = compute_metrics("mixed", pairs)
    assert m.root_cause_keyword_recall == pytest.approx(1.0)
    assert m.recommendation_theme_recall == pytest.approx(1.0)


def test_compute_metrics_aggregates_correctly():
    pairs = [(_golden(), _result(), 1000), (_golden(), _result(), 2000)]
    m = compute_metrics("test", pairs, groundedness_scores=[0.9, 0.8])
    assert m.n_incidents == 2
    assert m.triage_recall == 1.0
    assert m.root_cause_keyword_recall == 1.0
    assert m.groundedness_rate == pytest.approx(0.85)
    assert m.p95_latency_ms == 2000


# --------------------------------------------------------------------------- #
# Regression gate
# --------------------------------------------------------------------------- #
def _metrics(**overrides) -> EvalMetrics:
    base = dict(
        suite="test",
        n_incidents=5,
        triage_precision=1.0,
        triage_recall=1.0,
        root_cause_keyword_recall=0.85,
        service_identification_jaccard=0.75,
        recommendation_theme_recall=0.80,
        groundedness_rate=0.90,
        mean_cost_usd=0.015,
        p95_latency_ms=8000.0,
        total_cost_usd=0.075,
    )
    base.update(overrides)
    return EvalMetrics(**base)


def test_check_regression_no_regression():
    regressed, reasons = check_regression(_metrics(), _metrics(), threshold=0.05)
    assert not regressed
    assert reasons == []


def test_check_regression_detects_keyword_recall_drop():
    new = _metrics(root_cause_keyword_recall=0.70)
    regressed, reasons = check_regression(new, _metrics(), threshold=0.05)
    assert regressed
    assert any("root_cause_keyword_recall" in r for r in reasons)


def test_check_regression_detects_cost_increase():
    new = _metrics(mean_cost_usd=0.50)
    regressed, reasons = check_regression(new, _metrics(), threshold=0.05)
    assert regressed
    assert any("mean_cost_usd" in r for r in reasons)


def test_check_regression_within_threshold_passes():
    new = _metrics(triage_recall=0.97)  # 0.03 below baseline; threshold 0.05
    regressed, _ = check_regression(new, _metrics(), threshold=0.05)
    assert not regressed
