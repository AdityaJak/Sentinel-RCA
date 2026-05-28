"""Eval metrics for investigation outputs.

The metrics here are deliberately keyword/Jaccard-based rather than LLM-judged
where possible — fast, deterministic, free, and reproducible across runs.
Where semantic judgment is needed (groundedness), we use a separate LLM grader.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

from sentinel.schemas import EvalMetrics, GoldenIncident, InvestigationResult


@dataclass
class IncidentScore:
    """Per-incident scoring breakdown."""

    incident_id: str
    is_real_expected: bool
    is_real_predicted: bool
    triage_correct: bool
    root_cause_keyword_recall: float
    service_jaccard: float
    recommendation_theme_recall: float
    cost_usd: float
    latency_ms: int
    status: str


_WORD_RE = re.compile(r"\w+")


def _tokenize(s: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(s or "") if len(t) > 2}


def _keyword_recall(expected_keywords: list[str], text: str) -> float:
    """Fraction of expected keywords that appear in ``text``."""
    if not expected_keywords:
        return 1.0
    tokens = _tokenize(text)
    hits = sum(1 for kw in expected_keywords if kw.lower() in tokens)
    return hits / len(expected_keywords)


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa = {x.lower() for x in a}
    sb = {x.lower() for x in b}
    if not sa and not sb:
        return 1.0
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def _theme_recall(expected_themes: list[str], recommendations_text: str) -> float:
    if not expected_themes:
        return 1.0
    tokens = _tokenize(recommendations_text)
    hits = 0
    for theme in expected_themes:
        # Fuzzy match: ANY word in the theme appears as a token.
        theme_tokens = _tokenize(theme)
        if theme_tokens & tokens:
            hits += 1
    return hits / len(expected_themes)


def score_investigation(
    golden: GoldenIncident, result: InvestigationResult, *, latency_ms: int = 0
) -> IncidentScore:
    """Score a single investigation against its golden record."""
    is_real_predicted = bool(result.triage and result.triage.is_real_incident)
    # Triage is correct when prediction matches the label — this is what lets
    # dismiss cases (expected_is_real_incident=False) contribute meaningfully.
    triage_correct = is_real_predicted == golden.expected_is_real_incident

    rc_text = result.synthesis.root_cause if result.synthesis else ""
    rc_recall = _keyword_recall(golden.expected_root_cause_keywords, rc_text)

    affected_services = (
        result.triage.affected_services if result.triage else []
    )
    services_jaccard = _jaccard(golden.expected_affected_services, affected_services)

    recs_text = ""
    if result.synthesis:
        recs_text = " ".join(
            f"{r.title} {r.rationale} {' '.join(r.steps)}"
            for r in result.synthesis.recommendations
        )
    theme_recall = _theme_recall(golden.expected_recommendation_themes, recs_text)

    return IncidentScore(
        incident_id=golden.incident_id,
        is_real_expected=golden.expected_is_real_incident,
        is_real_predicted=is_real_predicted,
        triage_correct=triage_correct,
        root_cause_keyword_recall=rc_recall,
        service_jaccard=services_jaccard,
        recommendation_theme_recall=theme_recall,
        cost_usd=result.total_cost_usd,
        latency_ms=latency_ms,
        status=result.status,
    )


def compute_metrics(
    suite: str,
    pairs: list[tuple[GoldenIncident, InvestigationResult, int]],
    *,
    groundedness_scores: list[float] | None = None,
) -> EvalMetrics:
    """Aggregate per-incident scores into suite-level metrics.

    Triage precision/recall are computed as a real confusion matrix over the
    real-vs-dismiss labels. The diagnostic-quality metrics (root cause recall,
    service Jaccard, recommendation theme recall) are averaged ONLY over the
    incidents labeled real — a correctly-dismissed alert has no synthesis to
    score, so including it would unfairly drag those means toward zero.
    """
    if not pairs:
        raise ValueError("no scored incidents provided")

    scores = [score_investigation(g, r, latency_ms=lat) for g, r, lat in pairs]
    n = len(scores)

    # Confusion matrix for triage (positive class = "real incident")
    tp = sum(1 for s in scores if s.is_real_expected and s.is_real_predicted)
    fp = sum(1 for s in scores if not s.is_real_expected and s.is_real_predicted)
    fn = sum(1 for s in scores if s.is_real_expected and not s.is_real_predicted)

    triage_precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    triage_recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    # Diagnostic-quality metrics over real incidents only
    real_scores = [s for s in scores if s.is_real_expected]
    quality_pool = real_scores or scores  # fall back to all if suite is all-dismiss

    return EvalMetrics(
        suite=suite,
        n_incidents=n,
        triage_precision=triage_precision,
        triage_recall=triage_recall,
        root_cause_keyword_recall=statistics.mean(
            s.root_cause_keyword_recall for s in quality_pool
        ),
        service_identification_jaccard=statistics.mean(
            s.service_jaccard for s in quality_pool
        ),
        recommendation_theme_recall=statistics.mean(
            s.recommendation_theme_recall for s in quality_pool
        ),
        groundedness_rate=(
            statistics.mean(groundedness_scores) if groundedness_scores else 0.0
        ),
        mean_cost_usd=statistics.mean(s.cost_usd for s in scores),
        p95_latency_ms=_percentile([s.latency_ms for s in scores], 95),
        total_cost_usd=sum(s.cost_usd for s in scores),
    )


def _percentile(values: list[float], p: int) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return float(s[k])
