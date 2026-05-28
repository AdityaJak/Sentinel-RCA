"""Investigator agent: hypothesis generation grounded in signals + RAG."""

from __future__ import annotations

from sentinel.agents.prompts import INVESTIGATOR_SYSTEM, INVESTIGATOR_USER_TEMPLATE
from sentinel.agents.rendering import (
    render_bundle_summary,
    render_retrieved,
    render_triage,
)
from sentinel.agents.state import AgentState
from sentinel.llm import get_router
from sentinel.logging import get_logger
from sentinel.schemas import InvestigationFindings

log = get_logger(__name__)


def investigator_node(state: AgentState) -> AgentState:
    bundle = state["bundle"]
    triage = state["triage"]
    retrieved = state.get("retrieved", [])
    router = get_router()

    prompt = INVESTIGATOR_USER_TEMPLATE.format(
        triage_summary=render_triage(triage),
        bundle_summary=render_bundle_summary(bundle),
        retrieved_context=render_retrieved(retrieved),
    )

    findings, usage = router.complete_structured(
        tier="triage",  # mid-tier reasoning; small model is fine with strong context
        system=INVESTIGATOR_SYSTEM,
        user=prompt,
        schema=InvestigationFindings,
        max_tokens=2048,
    )

    log.info(
        "investigator_complete",
        incident_id=bundle.incident_id,
        n_hypotheses=len(findings.hypotheses),
        top_confidence=max((h.confidence for h in findings.hypotheses), default=0.0),
    )
    return {
        "findings": findings,
        "usage": [*state.get("usage", []), usage],
    }
