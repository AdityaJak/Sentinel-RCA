"""Helpers for rendering bundle data into prompt-ready strings.

Kept separate from the agents themselves so they're easy to unit-test and
reason about — the rendering layer is where 80% of agent quality regressions
hide.
"""

from __future__ import annotations

from collections import Counter

from sentinel.schemas import (
    IncidentBundle,
    InvestigationFindings,
    RetrievedDoc,
    TriageVerdict,
)


def render_log_templates(bundle: IncidentBundle, *, top_n: int = 20) -> str:
    if not bundle.logs:
        return "(no logs in window)"
    counter: Counter[tuple[int | None, str]] = Counter(
        (e.template_id, e.template or e.raw[:120]) for e in bundle.logs
    )
    lines = []
    for (tid, tpl), count in counter.most_common(top_n):
        prefix = f"[T{tid}]" if tid is not None else "[T?]"
        lines.append(f"  {prefix} (x{count}) {tpl}")
    return "\n".join(lines)


def render_changes(bundle: IncidentBundle) -> str:
    if not bundle.changes:
        return "(no recent change events)"
    out = []
    for c in bundle.changes[:10]:
        out.append(
            f"  - {c.timestamp.isoformat()} [{c.kind}] {c.service} by {c.actor}: {c.summary}"
        )
    return "\n".join(out)


def render_metric_summary(bundle: IncidentBundle) -> str:
    if not bundle.metrics:
        return "(no metric anomalies)"
    by_name: dict[str, list[float]] = {}
    for m in bundle.metrics:
        by_name.setdefault(m.name, []).append(m.value)
    lines = []
    for name, vals in by_name.items():
        if not vals:
            continue
        lines.append(
            f"  - {name}: min={min(vals):.2f} max={max(vals):.2f} "
            f"avg={sum(vals)/len(vals):.2f} n={len(vals)}"
        )
    return "\n".join(lines)


def render_bundle_summary(bundle: IncidentBundle) -> str:
    return (
        f"Incident ID: {bundle.incident_id}\n"
        f"Detected: {bundle.detected_at.isoformat()}\n"
        f"Primary service: {bundle.primary_service}\n"
        f"Severity: {bundle.severity}\n"
        f"Alert: {bundle.alert_summary}\n\n"
        f"LOG TEMPLATES:\n{render_log_templates(bundle)}\n\n"
        f"CHANGES:\n{render_changes(bundle)}\n\n"
        f"METRICS:\n{render_metric_summary(bundle)}"
    )


def render_triage(triage: TriageVerdict) -> str:
    return (
        f"is_real_incident={triage.is_real_incident} "
        f"confidence={triage.confidence:.2f}\n"
        f"categories: {', '.join(triage.suspected_categories)}\n"
        f"affected_services: {', '.join(triage.affected_services)}\n"
        f"summary: {triage.summary}\n"
        f"next_action: {triage.next_action}"
    )


def render_retrieved(docs: list[RetrievedDoc]) -> str:
    if not docs:
        return "(no retrieved context)"
    lines = []
    for d in docs:
        lines.append(
            f"--- [{d.kind}] {d.doc_id} | {d.title} (score={d.score:.3f})\n"
            f"{d.snippet}\n"
        )
    return "\n".join(lines)


def render_findings(findings: InvestigationFindings) -> str:
    lines = ["HYPOTHESES:"]
    for i, h in enumerate(findings.hypotheses, start=1):
        lines.append(
            f"  {i}. ({h.confidence:.2f}) {h.statement}\n"
            f"     supporting: {', '.join(h.supporting_signals)}\n"
            f"     citations: {', '.join(h.citations) or 'none'}"
        )
    lines.append("\nTIMELINE:")
    lines.extend(f"  - {step}" for step in findings.timeline)
    lines.append("\nNOTABLE SIGNALS:")
    lines.extend(f"  - {sig}" for sig in findings.notable_signals)
    return "\n".join(lines)
