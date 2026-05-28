"""LangGraph topology and top-level investigation runner.

Graph shape:

    triage ──[is_real?]──┬─▶ retrieve ─▶ investigator ─▶ cost_guard ─┬─▶ synthesizer ─▶ END
                         │                                            │
                         └────────────────────────────────────────────┴─▶ END
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from langgraph.graph import END, StateGraph
from sqlalchemy import text

from sentinel.agents.guards import (
    cost_guard_node,
    route_after_cost_guard,
    route_after_triage,
)
from sentinel.agents.investigator import investigator_node
from sentinel.agents.retrieve import retrieve_node
from sentinel.agents.state import AgentState
from sentinel.agents.synthesizer import synthesizer_node
from sentinel.agents.triage import triage_node
from sentinel.db import session_scope
from sentinel.logging import get_logger
from sentinel.schemas import IncidentBundle, InvestigationResult

log = get_logger(__name__)


def build_graph():
    """Compile the LangGraph workflow."""
    graph: StateGraph = StateGraph(AgentState)

    graph.add_node("triage", triage_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("investigator", investigator_node)
    graph.add_node("cost_guard", cost_guard_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.set_entry_point("triage")
    graph.add_conditional_edges(
        "triage",
        route_after_triage,
        {"retrieve": "retrieve", "end": END},
    )
    graph.add_edge("retrieve", "investigator")
    graph.add_edge("investigator", "cost_guard")
    graph.add_conditional_edges(
        "cost_guard",
        route_after_cost_guard,
        {"synthesize": "synthesizer", "end": END},
    )
    graph.add_edge("synthesizer", END)

    return graph.compile()


def run_investigation(
    bundle: IncidentBundle,
    *,
    persist: bool = True,
) -> InvestigationResult:
    """Run the full investigation workflow on an incident bundle."""
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    investigation_id = f"INV-{uuid.uuid4().hex[:12]}"

    log.info(
        "investigation_start",
        investigation_id=investigation_id,
        incident_id=bundle.incident_id,
    )

    initial: AgentState = {
        "bundle": bundle,
        "investigation_id": investigation_id,
        "usage": [],
    }

    app = build_graph()
    final: AgentState
    error: str | None = None
    try:
        final = app.invoke(initial)  # type: ignore[assignment]
    except Exception as e:  # noqa: BLE001
        log.exception("investigation_failed", error=str(e))
        final = initial
        error = str(e)

    finished = datetime.now(timezone.utc)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    usage = final.get("usage", [])
    total_cost = sum(u.cost_usd for u in usage)
    total_tokens = sum(u.input_tokens + u.output_tokens for u in usage)

    status: str
    if error:
        status = "failure"
    elif final.get("cost_capped"):
        status = "cost_capped"
    else:
        status = "success"

    result = InvestigationResult(
        investigation_id=investigation_id,
        incident_id=bundle.incident_id,
        started_at=started,
        finished_at=finished,
        status=status,  # type: ignore[arg-type]
        triage=final.get("triage"),
        findings=final.get("findings"),
        synthesis=final.get("synthesis"),
        retrieved_docs=final.get("retrieved", []),
        usage=usage,
        total_cost_usd=total_cost,
        total_tokens=total_tokens,
        error=error,
    )

    log.info(
        "investigation_complete",
        investigation_id=investigation_id,
        status=status,
        latency_ms=latency_ms,
        cost_usd=round(total_cost, 5),
        tokens=total_tokens,
    )

    if persist:
        _persist_investigation(result, latency_ms)

    return result


def _persist_investigation(result: InvestigationResult, latency_ms: int) -> None:
    """Persist investigation + per-step usage to Postgres."""
    import json

    with session_scope() as s:
        s.execute(
            text(
                """
                INSERT INTO investigations
                    (id, incident_id, started_at, finished_at, status,
                     triage_summary, root_cause, recommendations, citations,
                     cost_usd, total_tokens, latency_ms, trace_id)
                VALUES
                    (:id, :incident_id, :started_at, :finished_at, :status,
                     :triage_summary, :root_cause,
                     CAST(:recommendations AS JSONB), CAST(:citations AS JSONB),
                     :cost_usd, :total_tokens, :latency_ms, :trace_id)
                ON CONFLICT (id) DO NOTHING
                """
            ),
            {
                "id": result.investigation_id,
                "incident_id": result.incident_id,
                "started_at": result.started_at,
                "finished_at": result.finished_at,
                "status": result.status,
                "triage_summary": result.triage.summary if result.triage else None,
                "root_cause": result.synthesis.root_cause if result.synthesis else None,
                "recommendations": json.dumps(
                    [r.model_dump() for r in result.synthesis.recommendations]
                    if result.synthesis
                    else []
                ),
                "citations": json.dumps(
                    result.synthesis.citations if result.synthesis else []
                ),
                "cost_usd": result.total_cost_usd,
                "total_tokens": result.total_tokens,
                "latency_ms": latency_ms,
                "trace_id": result.trace_id,
            },
        )

        for u in result.usage:
            s.execute(
                text(
                    """
                    INSERT INTO agent_steps
                        (investigation_id, node, model, duration_ms,
                         input_tokens, output_tokens, cost_usd)
                    VALUES
                        (:inv_id, :node, :model, :duration_ms,
                         :input_tokens, :output_tokens, :cost_usd)
                    """
                ),
                {
                    "inv_id": result.investigation_id,
                    "node": "unknown",  # would be populated via OTel span linkage in prod
                    "model": u.model,
                    "duration_ms": u.duration_ms,
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "cost_usd": u.cost_usd,
                },
            )
