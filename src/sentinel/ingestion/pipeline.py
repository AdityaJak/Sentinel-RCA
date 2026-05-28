"""End-to-end ingestion pipeline.

Streams events through: parse -> dedupe templates -> embed templates ->
persist. Designed to be re-runnable; templates are upserted by content.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from sqlalchemy import text

from sentinel.db import session_scope
from sentinel.ingestion.parser import ParsedTemplate, TemplateParser
from sentinel.logging import get_logger
from sentinel.retrieval.embeddings import Embedder
from sentinel.schemas import LogEvent

log = get_logger(__name__)


@dataclass
class IngestStats:
    events_seen: int = 0
    events_written: int = 0
    new_templates: int = 0
    skipped_invalid: int = 0
    by_service: dict[str, int] = field(default_factory=dict)


def ingest_events(
    events: Iterable[LogEvent],
    *,
    batch_size: int = 500,
    embed_templates: bool = True,
) -> IngestStats:
    """Ingest a stream of LogEvents end-to-end."""
    parser = TemplateParser()
    embedder = Embedder() if embed_templates else None
    stats = IngestStats()

    buf_events: list[LogEvent] = []
    seen_template_ids: set[int] = set()
    pending_templates: list[ParsedTemplate] = []

    with session_scope() as s:
        for evt in events:
            stats.events_seen += 1
            try:
                tpl = parser.add(evt)
            except Exception as e:  # noqa: BLE001
                log.warning("parse_failed", error=str(e), raw=evt.raw[:120])
                stats.skipped_invalid += 1
                continue

            buf_events.append(evt)
            stats.by_service[evt.service] = stats.by_service.get(evt.service, 0) + 1

            if tpl.template_id not in seen_template_ids:
                seen_template_ids.add(tpl.template_id)
                pending_templates.append(tpl)

            if len(buf_events) >= batch_size:
                _flush_templates(s, pending_templates, embedder, stats)
                _flush_events(s, buf_events, stats)
                pending_templates.clear()
                buf_events.clear()

        if pending_templates:
            _flush_templates(s, pending_templates, embedder, stats)
        if buf_events:
            _flush_events(s, buf_events, stats)

    log.info(
        "ingest_complete",
        seen=stats.events_seen,
        written=stats.events_written,
        new_templates=stats.new_templates,
        skipped=stats.skipped_invalid,
    )
    return stats


def _flush_templates(
    session,
    templates: list[ParsedTemplate],
    embedder: Embedder | None,
    stats: IngestStats,
) -> None:
    if not templates:
        return
    embeddings: list[list[float] | None]
    if embedder is not None:
        embeddings = embedder.embed([t.template for t in templates])  # type: ignore[assignment]
    else:
        embeddings = [None] * len(templates)

    sql = text(
        """
        INSERT INTO log_templates (template, cluster_size, embedding)
        VALUES (:template, :cluster_size, :embedding)
        ON CONFLICT (template) DO UPDATE
        SET cluster_size = EXCLUDED.cluster_size,
            last_seen = NOW()
        RETURNING id, (xmax = 0) AS inserted
        """
    )
    for t, emb in zip(templates, embeddings, strict=True):
        row = session.execute(
            sql,
            {
                "template": t.template,
                "cluster_size": t.cluster_size,
                "embedding": emb,
            },
        ).first()
        if row and row.inserted:
            stats.new_templates += 1


def _flush_events(session, events: list[LogEvent], stats: IngestStats) -> None:
    if not events:
        return
    payload = [
        {
            "incident_id": e.incident_id,
            "template_id": e.template_id,
            "service": e.service,
            "host": e.host,
            "level": e.level.value,
            "timestamp": e.timestamp,
            "raw": e.raw,
            "parameters": e.parameters,
        }
        for e in events
    ]
    session.execute(
        text(
            """
            INSERT INTO log_events
                (incident_id, template_id, service, host, level, timestamp, raw, parameters)
            VALUES
                (:incident_id, :template_id, :service, :host, :level, :timestamp, :raw,
                 CAST(:parameters AS JSONB))
            """
        ),
        # JSONB cast wants strings
        [{**p, "parameters": _json(p["parameters"])} for p in payload],
    )
    stats.events_written += len(events)


def _json(obj: dict) -> str:
    import json as _j

    return _j.dumps(obj, default=str)
