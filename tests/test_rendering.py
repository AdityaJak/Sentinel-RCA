"""Tests for the bundle->prompt rendering helpers.

These helpers are where most prompt-quality regressions hide; tests pin the
exact text format so prompts can't silently drift.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sentinel.agents.rendering import (
    render_bundle_summary,
    render_changes,
    render_log_templates,
    render_metric_summary,
    render_triage,
)
from sentinel.schemas import (
    ChangeEvent,
    IncidentBundle,
    LogEvent,
    LogLevel,
    MetricPoint,
    TriageVerdict,
)


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def _bundle(**kwargs):
    base = dict(
        incident_id="INC-1",
        detected_at=_ts("2026-01-01T00:00:00"),
        primary_service="svc-a",
        alert_summary="error rate > 1%",
        severity="SEV2",
        logs=[],
        metrics=[],
        changes=[],
    )
    base.update(kwargs)
    return IncidentBundle(**base)


def test_render_log_templates_empty():
    assert "no logs" in render_log_templates(_bundle()).lower()


def test_render_log_templates_groups_and_counts_by_template():
    logs = [
        LogEvent(
            timestamp=_ts("2026-01-01T00:00:00"),
            service="svc-a",
            level=LogLevel.ERROR,
            raw="pool exhausted",
            template="pool exhausted",
            template_id=1,
        ),
        LogEvent(
            timestamp=_ts("2026-01-01T00:00:01"),
            service="svc-a",
            level=LogLevel.ERROR,
            raw="pool exhausted",
            template="pool exhausted",
            template_id=1,
        ),
        LogEvent(
            timestamp=_ts("2026-01-01T00:00:02"),
            service="svc-a",
            level=LogLevel.WARN,
            raw="slow downstream",
            template="slow downstream",
            template_id=2,
        ),
    ]
    out = render_log_templates(_bundle(logs=logs))
    assert "[T1]" in out
    assert "(x2)" in out
    assert "[T2]" in out
    assert "(x1)" in out
    # Order: most frequent first
    assert out.index("[T1]") < out.index("[T2]")


def test_render_log_templates_respects_top_n():
    logs = [
        LogEvent(
            timestamp=_ts(f"2026-01-01T00:00:0{i}"),
            service="svc",
            level=LogLevel.INFO,
            raw=f"msg {i}",
            template=f"msg {i}",
            template_id=i,
        )
        for i in range(5)
    ]
    out = render_log_templates(_bundle(logs=logs), top_n=2)
    assert out.count("[T") == 2


def test_render_changes_includes_actor_and_kind():
    c = ChangeEvent(
        timestamp=_ts("2026-01-01T12:00:00"),
        service="svc-a",
        kind="deploy",
        actor="ci-bot",
        summary="v1.2.3 release",
    )
    out = render_changes(_bundle(changes=[c]))
    assert "deploy" in out
    assert "ci-bot" in out
    assert "v1.2.3" in out


def test_render_metric_summary_aggregates_per_name():
    metrics = [
        MetricPoint(timestamp=_ts("2026-01-01T00:00:00"), name="cpu", value=0.4, labels={}),
        MetricPoint(timestamp=_ts("2026-01-01T00:01:00"), name="cpu", value=0.9, labels={}),
        MetricPoint(timestamp=_ts("2026-01-01T00:00:00"), name="rps", value=200, labels={}),
    ]
    out = render_metric_summary(_bundle(metrics=metrics))
    assert "cpu: min=0.40 max=0.90" in out
    assert "n=2" in out
    assert "rps" in out


def test_render_bundle_summary_includes_all_sections():
    out = render_bundle_summary(_bundle())
    for section in ("Incident ID", "LOG TEMPLATES", "CHANGES", "METRICS"):
        assert section in out


def test_render_triage_has_required_fields():
    v = TriageVerdict(
        is_real_incident=True,
        confidence=0.9,
        suspected_categories=["deploy-related"],
        affected_services=["svc-a", "svc-b"],
        summary="something broke",
        next_action="investigate",
    )
    out = render_triage(v)
    assert "is_real_incident=True" in out
    assert "0.90" in out
    assert "deploy-related" in out
    assert "svc-a" in out
    assert "investigate" in out
