"""Observability wiring: OpenTelemetry traces + Prometheus metrics.

This module is the single import surface for instrumentation. Modules that
want to emit spans or metrics call :py:func:`get_tracer` or use the
``track_*`` helpers; nothing else imports OTel SDK directly. Setup is lazy
and a no-op if ``OTEL_EXPORTER_OTLP_ENDPOINT`` is unset, so the same code
runs locally without an OTel collector running.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from prometheus_client import Counter, Histogram
from prometheus_client import start_http_server as _prom_start_http

from sentinel.logging import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Prometheus metrics — module-level so registry stays stable across calls.
# --------------------------------------------------------------------------- #
INVESTIGATIONS_TOTAL = Counter(
    "sentinel_investigations_total",
    "Number of investigations executed",
    ["status"],
)
INVESTIGATION_DURATION = Histogram(
    "sentinel_investigation_duration_seconds",
    "End-to-end investigation latency",
    buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300),
)
LLM_CALLS_TOTAL = Counter(
    "sentinel_llm_calls_total",
    "Number of LLM completions",
    ["model", "tier"],
)
LLM_TOKENS_TOTAL = Counter(
    "sentinel_llm_tokens_total",
    "Cumulative LLM tokens consumed",
    ["model", "direction"],  # input | output
)
LLM_COST_TOTAL = Counter(
    "sentinel_llm_cost_usd_total",
    "Cumulative LLM spend in USD",
    ["model"],
)
RETRIEVAL_LATENCY = Histogram(
    "sentinel_retrieval_latency_seconds",
    "Hybrid retrieval latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)


def start_metrics_server(port: int = 9464) -> None:
    """Start the Prometheus exposition endpoint on the given port."""
    _prom_start_http(port)
    log.info("prometheus_metrics_server_started", port=port)


# --------------------------------------------------------------------------- #
# OpenTelemetry — lazy init, no-op if endpoint unset
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _init_tracing() -> Any:
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    service_name = os.environ.get("OTEL_SERVICE_NAME", "sentinel-rca")

    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            log.info("otel_tracing_enabled", endpoint=endpoint, service=service_name)
        except ImportError:
            log.warning(
                "otel_exporter_unavailable; install opentelemetry-exporter-otlp"
            )
    else:
        log.debug("otel_tracing_disabled; OTEL_EXPORTER_OTLP_ENDPOINT not set")

    trace.set_tracer_provider(provider)
    return trace


def get_tracer(name: str = "sentinel") -> Any:
    """Return a tracer; safe to call even when OTel endpoint is unset."""
    trace = _init_tracing()
    return trace.get_tracer(name)


@contextmanager
def trace_span(name: str, **attrs: Any) -> Any:
    """Context manager that opens an OTel span and times it.

    Usage::

        with trace_span("retrieval.hybrid_search", query_len=len(q)) as span:
            ...
    """
    tracer = get_tracer()
    t0 = time.perf_counter()
    with tracer.start_as_current_span(name) as span:
        for k, v in attrs.items():
            span.set_attribute(k, v)
        try:
            yield span
        except Exception as e:
            span.record_exception(e)
            span.set_attribute("error", True)
            raise
        finally:
            span.set_attribute("duration_ms", int((time.perf_counter() - t0) * 1000))


# --------------------------------------------------------------------------- #
# Convenience helpers used by agents / router
# --------------------------------------------------------------------------- #
def record_llm_call(
    *, model: str, tier: str, input_tokens: int, output_tokens: int, cost_usd: float
) -> None:
    LLM_CALLS_TOTAL.labels(model=model, tier=tier).inc()
    LLM_TOKENS_TOTAL.labels(model=model, direction="input").inc(input_tokens)
    LLM_TOKENS_TOTAL.labels(model=model, direction="output").inc(output_tokens)
    LLM_COST_TOTAL.labels(model=model).inc(cost_usd)


def record_investigation(*, status: str, duration_seconds: float) -> None:
    INVESTIGATIONS_TOTAL.labels(status=status).inc()
    INVESTIGATION_DURATION.observe(duration_seconds)


def record_retrieval(duration_seconds: float) -> None:
    RETRIEVAL_LATENCY.observe(duration_seconds)
