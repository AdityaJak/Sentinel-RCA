"""LangGraph state for the investigation workflow."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from sentinel.schemas import (
    IncidentBundle,
    InvestigationFindings,
    LLMUsage,
    RetrievedDoc,
    Synthesis,
    TriageVerdict,
)


class AgentState(TypedDict, total=False):
    """State threaded through the LangGraph nodes.

    Using TypedDict keeps interop with langgraph's reducers while still giving
    us static type checking.
    """

    # Inputs
    bundle: IncidentBundle
    investigation_id: str

    # Stage outputs
    triage: TriageVerdict
    retrieved: list[RetrievedDoc]
    findings: InvestigationFindings
    synthesis: Synthesis

    # Telemetry
    usage: list[LLMUsage]
    cost_capped: bool
    error: str | None

    # Optional message log for debugging
    messages: Annotated[list, add_messages]
