"""Synthesizer agent: final root cause and recommendations from frontier model."""

from __future__ import annotations

from sentinel.agents.prompts import SYNTHESIZER_SYSTEM, SYNTHESIZER_USER_TEMPLATE
from sentinel.agents.rendering import (
    render_bundle_summary,
    render_findings,
    render_retrieved,
    render_triage,
)
from sentinel.agents.state import AgentState
from sentinel.llm import get_router
from sentinel.logging import get_logger
from sentinel.schemas import Synthesis

log = get_logger(__name__)


def synthesizer_node(state: AgentState) -> AgentState:
    bundle = state["bundle"]
    triage = state["triage"]
    findings = state["findings"]
    retrieved = state.get("retrieved", [])
    router = get_router()

    prompt = SYNTHESIZER_USER_TEMPLATE.format(
        bundle_summary=render_bundle_summary(bundle),
        triage_summary=render_triage(triage),
        findings_summary=render_findings(findings),
        retrieved_context=render_retrieved(retrieved),
    )

    synthesis, usage = router.complete_structured(
        tier="synthesis",
        system=SYNTHESIZER_SYSTEM,
        user=prompt,
        schema=Synthesis,
        max_tokens=3072,
        temperature=0.1,
    )

    log.info(
        "synthesis_complete",
        incident_id=bundle.incident_id,
        root_cause=synthesis.root_cause[:120],
        confidence=synthesis.confidence,
        n_recommendations=len(synthesis.recommendations),
        n_citations=len(synthesis.citations),
    )
    return {
        "synthesis": synthesis,
        "usage": [*state.get("usage", []), usage],
    }
