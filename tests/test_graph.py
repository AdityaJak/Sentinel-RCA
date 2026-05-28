"""End-to-end test of the LangGraph topology using FakeLLMRouter.

This is the integration test that catches structural regressions in the graph:
edge wiring, conditional routing, cost guard short-circuit, persistence path.
We mock the LLM router and retriever so the test is fast and offline.
"""

from __future__ import annotations

import pytest

from sentinel.agents.guards import (
    cost_guard_node,
    route_after_cost_guard,
    route_after_triage,
)
from sentinel.agents.state import AgentState
from sentinel.schemas import LLMUsage, TriageVerdict


# --------------------------------------------------------------------------- #
# Routing edges
# --------------------------------------------------------------------------- #
def test_route_after_triage_dismiss_ends_graph():
    state: AgentState = {
        "triage": TriageVerdict(
            is_real_incident=False,
            confidence=0.95,
            suspected_categories=["transient"],
            affected_services=[],
            summary="noise",
            next_action="dismiss",
        ),
    }
    assert route_after_triage(state) == "end"


def test_route_after_triage_investigate_continues():
    state: AgentState = {
        "triage": TriageVerdict(
            is_real_incident=True,
            confidence=0.9,
            suspected_categories=["deploy-related"],
            affected_services=["a"],
            summary="real",
            next_action="investigate",
        ),
    }
    assert route_after_triage(state) == "retrieve"


def test_route_after_triage_missing_triage_ends():
    assert route_after_triage({}) == "end"


def test_route_after_cost_guard_uncapped():
    assert route_after_cost_guard({"cost_capped": False}) == "synthesize"


def test_route_after_cost_guard_capped():
    assert route_after_cost_guard({"cost_capped": True}) == "end"


# --------------------------------------------------------------------------- #
# Cost guard
# --------------------------------------------------------------------------- #
def test_cost_guard_under_budget(monkeypatch):
    state: AgentState = {
        "usage": [
            LLMUsage(model="m", input_tokens=100, output_tokens=50, cost_usd=0.01, duration_ms=100),
        ],
    }
    out = cost_guard_node(state)
    assert out["cost_capped"] is False


def test_cost_guard_over_cost_budget(monkeypatch):
    # Default max_cost_usd_per_incident is 0.50
    state: AgentState = {
        "usage": [
            LLMUsage(model="m", input_tokens=10, output_tokens=5, cost_usd=10.0, duration_ms=100),
        ],
    }
    out = cost_guard_node(state)
    assert out["cost_capped"] is True


def test_cost_guard_over_token_budget(monkeypatch):
    # Default max_tokens_per_incident is 50_000
    state: AgentState = {
        "usage": [
            LLMUsage(model="m", input_tokens=60_000, output_tokens=0, cost_usd=0.001, duration_ms=100),
        ],
    }
    out = cost_guard_node(state)
    assert out["cost_capped"] is True


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def test_graph_runs_end_to_end(sample_bundle, fake_router, fake_retriever, monkeypatch):
    """Drive the full graph with mocks. No DB writes, no network."""
    # No-op persistence — the real fn requires a running Postgres
    monkeypatch.setattr(
        "sentinel.agents.graph._persist_investigation", lambda *a, **kw: None
    )

    from sentinel.agents import run_investigation

    result = run_investigation(sample_bundle, persist=False)

    assert result.status == "success"
    assert result.triage is not None
    assert result.triage.is_real_incident is True
    assert result.findings is not None
    assert len(result.findings.hypotheses) >= 1
    assert result.synthesis is not None
    assert "redis" in result.synthesis.root_cause.lower()
    assert len(result.synthesis.recommendations) >= 1
    assert result.total_cost_usd > 0
    assert result.total_tokens > 0
    # The retriever must have been consulted
    assert fake_retriever.search.called
    # Three structured LLM calls expected: triage, investigator, synthesizer
    assert len(fake_router.calls) == 3
    tiers = [c["tier"] for c in fake_router.calls]
    assert tiers == ["triage", "triage", "synthesis"]


def test_graph_short_circuits_on_dismissed_triage(
    sample_bundle, monkeypatch, fake_retriever
):
    """If triage says dismiss, the graph should skip everything downstream."""
    from sentinel.schemas import TriageVerdict

    class DismissingRouter:
        def __init__(self):
            self.calls = []

        def model_for(self, tier):
            return "fake"

        def complete_structured(self, **kwargs):
            self.calls.append(kwargs)
            return (
                TriageVerdict(
                    is_real_incident=False,
                    confidence=0.99,
                    suspected_categories=["noise"],
                    affected_services=[],
                    summary="not a real incident",
                    next_action="dismiss",
                ),
                LLMUsage(
                    model="fake",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.0001,
                    duration_ms=50,
                ),
            )

        def complete(self, **kwargs):
            raise AssertionError("complete should not be called in short-circuit path")

    r = DismissingRouter()
    for module in (
        "sentinel.agents.triage",
        "sentinel.agents.investigator",
        "sentinel.agents.synthesizer",
    ):
        monkeypatch.setattr(f"{module}.get_router", lambda r=r: r)
    monkeypatch.setattr(
        "sentinel.agents.graph._persist_investigation", lambda *a, **kw: None
    )

    from sentinel.agents import run_investigation

    result = run_investigation(sample_bundle, persist=False)
    assert result.status == "success"  # graph completed; just didn't investigate
    assert result.triage is not None
    assert result.findings is None
    assert result.synthesis is None
    # Only one LLM call (triage), no investigator or synthesizer
    assert len(r.calls) == 1
