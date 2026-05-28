"""Shared pytest fixtures.

The most important fixture here is ``mock_router``: a fake LLMRouter that
records calls and returns canned responses by schema. This lets us
end-to-end-test the agent graph without touching real LLM APIs.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from sentinel.schemas import (
    ChangeEvent,
    Hypothesis,
    IncidentBundle,
    InvestigationFindings,
    LLMUsage,
    LogEvent,
    LogLevel,
    MetricPoint,
    Recommendation,
    Synthesis,
    TriageVerdict,
)


# --------------------------------------------------------------------------- #
# Bundles
# --------------------------------------------------------------------------- #
@pytest.fixture
def sample_bundle() -> IncidentBundle:
    ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    return IncidentBundle(
        incident_id="INC-TEST-001",
        detected_at=ts,
        primary_service="checkout-api",
        alert_summary="Error rate > 1% sustained for 3m",
        severity="SEV2",
        logs=[
            LogEvent(
                timestamp=ts,
                service="checkout-api",
                host="pod-1",
                level=LogLevel.ERROR,
                raw="redis pool exhausted",
                template="redis pool exhausted",
                template_id=42,
            ),
        ],
        metrics=[
            MetricPoint(
                timestamp=ts,
                name="checkout_api.error_rate",
                value=0.05,
                labels={},
            ),
        ],
        changes=[
            ChangeEvent(
                timestamp=ts,
                service="checkout-api",
                kind="deploy",
                actor="ci-bot",
                summary="v2.41 added 3 redis calls per request",
            ),
        ],
    )


@pytest.fixture
def golden_bundles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "golden_incidents.json"


# --------------------------------------------------------------------------- #
# Fake LLM router
# --------------------------------------------------------------------------- #
class FakeLLMRouter:
    """Stand-in for :py:class:`LLMRouter` used in unit/integration tests.

    Returns canned payloads for the schemas the agent graph asks for. Records
    calls on ``self.calls`` so tests can assert routing behavior.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._usage_template = LLMUsage(
            model="fake-model",
            input_tokens=500,
            output_tokens=200,
            cost_usd=0.001,
            duration_ms=100,
        )

    def model_for(self, tier: str) -> str:
        return "fake-triage" if tier == "triage" else "fake-synthesis"

    def complete(self, **kwargs: Any) -> tuple[str, LLMUsage]:
        self.calls.append({"method": "complete", **kwargs})
        return "ok", self._usage_template

    def complete_structured(
        self,
        *,
        tier: str,
        system: str,
        user: str,
        schema: type,
        **_: Any,
    ) -> tuple[Any, LLMUsage]:
        self.calls.append(
            {"method": "complete_structured", "tier": tier, "schema": schema.__name__}
        )
        return _canned_for(schema), self._usage_template


def _canned_for(schema: type) -> Any:
    if schema is TriageVerdict:
        return TriageVerdict(
            is_real_incident=True,
            confidence=0.85,
            suspected_categories=["deploy-related", "resource-exhaustion"],
            affected_services=["checkout-api", "redis-cache"],
            summary="Redis pool exhaustion after recent deploy",
            next_action="investigate",
        )
    if schema is InvestigationFindings:
        return InvestigationFindings(
            hypotheses=[
                Hypothesis(
                    statement="checkout-api v2.41 deploy added new Redis calls without raising pool size",
                    supporting_signals=["template:42", "deploy:v2.41"],
                    confidence=0.9,
                    citations=["PM-2025-014"],
                ),
            ],
            timeline=["14:02 deploy", "14:11 first errors", "14:13 pool saturated"],
            notable_signals=["redis_pool_utilization=1.0"],
        )
    if schema is Synthesis:
        return Synthesis(
            root_cause="Redis connection pool exhaustion caused by v2.41 deploy raising per-request calls without scaling the pool",
            confidence=0.88,
            blast_radius="~38% of checkout traffic",
            contributing_factors=["no canary stage", "pool size unreviewed since 2023"],
            recommendations=[
                Recommendation(
                    title="Roll back to v2.40",
                    rationale="Restores prior call pattern",
                    steps=["kubectl rollout undo deploy/checkout-api"],
                    risk="low",
                    requires_human_approval=True,
                    runbook_id="RB-001",
                ),
            ],
            citations=["PM-2025-014", "RB-001"],
        )
    raise NotImplementedError(f"FakeLLMRouter has no canned response for {schema}")


@pytest.fixture
def fake_router(monkeypatch: pytest.MonkeyPatch) -> FakeLLMRouter:
    """Patch get_router() across all modules that use it."""
    r = FakeLLMRouter()
    for module in (
        "sentinel.llm",
        "sentinel.agents.triage",
        "sentinel.agents.investigator",
        "sentinel.agents.synthesizer",
        "sentinel.eval.groundedness",
    ):
        monkeypatch.setattr(f"{module}.get_router", lambda r=r: r)
    return r


# --------------------------------------------------------------------------- #
# Fake retriever
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_retriever(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Patch the retrieval node so tests don't need a running Postgres."""
    from sentinel.schemas import RetrievedDoc

    mock = MagicMock()
    mock.search.return_value = [
        RetrievedDoc(
            doc_id="PM-2025-014",
            kind="postmortem",
            title="Checkout API 5xx from Redis pool exhaustion",
            snippet="A deploy increased per-request Redis calls...",
            score=0.92,
            dense_score=0.88,
            bm25_score=0.76,
            metadata={"services": ["checkout-api", "redis-cache"]},
        ),
        RetrievedDoc(
            doc_id="RB-001",
            kind="runbook",
            title="Diagnose connection pool exhaustion",
            snippet="Check the per-service pool dashboard...",
            score=0.81,
            metadata={"services": ["checkout-api"]},
        ),
    ]
    mock.refresh.return_value = None
    monkeypatch.setattr("sentinel.agents.retrieve._get_retriever", lambda: mock)
    return mock
