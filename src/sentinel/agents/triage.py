"""Triage agent: cheap first-pass classifier."""

from __future__ import annotations

from sentinel.agents.prompts import TRIAGE_SYSTEM, TRIAGE_USER_TEMPLATE
from sentinel.agents.rendering import (
    render_changes,
    render_log_templates,
    render_metric_summary,
)
from sentinel.agents.state import AgentState
from sentinel.llm import get_router
from sentinel.logging import get_logger
from sentinel.schemas import TriageVerdict

log = get_logger(__name__)


def triage_node(state: AgentState) -> AgentState:
    bundle = state["bundle"]
    router = get_router()

    prompt = TRIAGE_USER_TEMPLATE.format(
        incident_id=bundle.incident_id,
        detected_at=bundle.detected_at.isoformat(),
        primary_service=bundle.primary_service,
        severity=bundle.severity,
        alert_summary=bundle.alert_summary,
        n_templates=20,
        log_templates=render_log_templates(bundle),
        change_events=render_changes(bundle),
        metric_summary=render_metric_summary(bundle),
    )

    verdict, usage = router.complete_structured(
        tier="triage",
        system=TRIAGE_SYSTEM,
        user=prompt,
        schema=TriageVerdict,
        max_tokens=1024,
    )

    log.info(
        "triage_complete",
        incident_id=bundle.incident_id,
        is_real=verdict.is_real_incident,
        confidence=verdict.confidence,
        next_action=verdict.next_action,
    )
    return {
        "triage": verdict,
        "usage": [*state.get("usage", []), usage],
    }
