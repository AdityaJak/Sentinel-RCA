"""Retrieval node: pulls relevant postmortems and runbooks."""

from __future__ import annotations

from functools import lru_cache

from sentinel.agents.state import AgentState
from sentinel.logging import get_logger
from sentinel.retrieval import HybridRetriever

log = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_retriever() -> HybridRetriever:
    r = HybridRetriever()
    r.refresh()
    return r


def retrieve_node(state: AgentState) -> AgentState:
    bundle = state["bundle"]
    triage = state.get("triage")
    retriever = _get_retriever()

    # Build a retrieval query that fuses alert text + triage hints
    query_parts = [bundle.alert_summary]
    if triage:
        query_parts.append(triage.summary)
        query_parts.extend(triage.suspected_categories)

    # Include top log templates so retrieval picks up signature-level matches
    top_templates = sorted(
        {e.template for e in bundle.logs if e.template},
    )[:5]
    query_parts.extend(top_templates)

    query = "\n".join(query_parts)

    services_filter = None
    if triage and triage.affected_services:
        services_filter = list(triage.affected_services) + [bundle.primary_service]

    docs = retriever.search(query, services_filter=services_filter)
    log.info(
        "retrieval_complete",
        incident_id=bundle.incident_id,
        n_docs=len(docs),
        kinds=[d.kind for d in docs],
    )
    return {"retrieved": docs}
