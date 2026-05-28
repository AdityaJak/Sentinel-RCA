"""Pydantic schemas shared across modules.

These are the canonical data shapes that flow through the system. Every
agent input/output, every retrieval result, every eval record uses these.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Telemetry primitives
# --------------------------------------------------------------------------- #


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    FATAL = "FATAL"


class LogEvent(BaseModel):
    """A single parsed log line."""

    timestamp: datetime
    service: str
    host: str | None = None
    level: LogLevel
    raw: str
    template: str | None = None
    template_id: int | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    incident_id: str | None = None


class MetricPoint(BaseModel):
    timestamp: datetime
    name: str
    value: float
    labels: dict[str, str] = Field(default_factory=dict)


class ChangeEvent(BaseModel):
    timestamp: datetime
    service: str
    kind: Literal["deploy", "config", "feature_flag", "scaling", "rollback"]
    actor: str
    summary: str
    diff_url: str | None = None


# --------------------------------------------------------------------------- #
# Incident input bundle
# --------------------------------------------------------------------------- #


class IncidentBundle(BaseModel):
    """Everything the agent graph receives about an incident at t=0."""

    incident_id: str
    detected_at: datetime
    primary_service: str
    alert_summary: str
    severity: Literal["SEV1", "SEV2", "SEV3", "SEV4"]
    logs: list[LogEvent] = Field(default_factory=list)
    metrics: list[MetricPoint] = Field(default_factory=list)
    changes: list[ChangeEvent] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


class RetrievedDoc(BaseModel):
    """A document returned from hybrid retrieval."""

    doc_id: str
    kind: Literal["postmortem", "runbook", "log_template"]
    title: str
    snippet: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Postmortem(BaseModel):
    id: str
    title: str
    incident_date: datetime
    services: list[str]
    root_cause: str
    resolution: str
    blast_radius: str | None = None
    mttr_minutes: int | None = None
    body: str


class Runbook(BaseModel):
    id: str
    title: str
    services: list[str]
    triggers: list[str] = Field(default_factory=list)
    steps: str


# --------------------------------------------------------------------------- #
# Agent outputs
# --------------------------------------------------------------------------- #


class TriageVerdict(BaseModel):
    """Cheap first-pass classification by the small/fast model."""

    is_real_incident: bool
    confidence: float = Field(ge=0.0, le=1.0)
    suspected_categories: list[str]
    affected_services: list[str]
    summary: str
    next_action: Literal["investigate", "dismiss", "escalate"]


class Hypothesis(BaseModel):
    statement: str
    supporting_signals: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[str] = Field(default_factory=list)


class InvestigationFindings(BaseModel):
    hypotheses: list[Hypothesis]
    timeline: list[str]
    notable_signals: list[str]


class Recommendation(BaseModel):
    title: str
    rationale: str
    steps: list[str]
    risk: Literal["low", "medium", "high"]
    requires_human_approval: bool = True
    runbook_id: str | None = None


class Synthesis(BaseModel):
    """Final synthesis from the high-capability model."""

    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    blast_radius: str
    contributing_factors: list[str]
    recommendations: list[Recommendation]
    citations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Cost / observability
# --------------------------------------------------------------------------- #


class LLMUsage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    duration_ms: int


class InvestigationResult(BaseModel):
    """The full record of an agent run on an incident."""

    investigation_id: str
    incident_id: str
    started_at: datetime
    finished_at: datetime
    status: Literal["success", "failure", "cost_capped"]
    triage: TriageVerdict | None = None
    findings: InvestigationFindings | None = None
    synthesis: Synthesis | None = None
    retrieved_docs: list[RetrievedDoc] = Field(default_factory=list)
    usage: list[LLMUsage] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    trace_id: str | None = None
    error: str | None = None


# --------------------------------------------------------------------------- #
# Golden set / eval
# --------------------------------------------------------------------------- #


class GoldenIncident(BaseModel):
    """A labeled incident used for replay evaluation.

    Set ``expected_is_real_incident=False`` for "dismiss" cases: alerts that a
    competent triage agent should recognize as noise (scheduled batch jobs,
    post-deploy JIT warmup, canary error budgets, load-test traffic). These
    negative examples are what make triage precision a meaningful metric — a
    suite of only real incidents can't distinguish a good triager from one
    that rubber-stamps everything as real.
    """

    incident_id: str
    bundle: IncidentBundle
    expected_is_real_incident: bool = True
    expected_root_cause: str
    expected_root_cause_keywords: list[str]
    expected_affected_services: list[str]
    expected_recommendation_themes: list[str]
    expected_severity: Literal["SEV1", "SEV2", "SEV3", "SEV4"]
    historical_mttr_minutes: int


class EvalMetrics(BaseModel):
    """Per-suite aggregate metrics computed by the replay harness."""

    suite: str
    n_incidents: int
    triage_precision: float
    triage_recall: float
    root_cause_keyword_recall: float
    service_identification_jaccard: float
    recommendation_theme_recall: float
    groundedness_rate: float
    mean_cost_usd: float
    p95_latency_ms: float
    total_cost_usd: float
