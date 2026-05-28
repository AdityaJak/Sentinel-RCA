"""Cost guardrail: short-circuits the graph if budgets are exceeded."""

from __future__ import annotations

from sentinel.agents.state import AgentState
from sentinel.config import get_settings
from sentinel.logging import get_logger

log = get_logger(__name__)


def cost_guard_node(state: AgentState) -> AgentState:
    """Check spend so far and set ``cost_capped`` if over budget."""
    settings = get_settings()
    usage = state.get("usage", [])
    total_cost = sum(u.cost_usd for u in usage)
    total_tokens = sum(u.input_tokens + u.output_tokens for u in usage)

    capped = (
        total_cost > settings.max_cost_usd_per_incident
        or total_tokens > settings.max_tokens_per_incident
    )
    if capped:
        log.warning(
            "cost_cap_exceeded",
            total_cost_usd=round(total_cost, 4),
            total_tokens=total_tokens,
            limit_usd=settings.max_cost_usd_per_incident,
            limit_tokens=settings.max_tokens_per_incident,
        )
    return {"cost_capped": capped}


def route_after_triage(state: AgentState) -> str:
    """Decide whether to deep-investigate or short-circuit."""
    triage = state.get("triage")
    if triage is None:
        return "end"
    if not triage.is_real_incident or triage.next_action == "dismiss":
        return "end"
    return "retrieve"


def route_after_cost_guard(state: AgentState) -> str:
    if state.get("cost_capped"):
        return "end"
    return "synthesize"
