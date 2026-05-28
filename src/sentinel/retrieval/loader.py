"""Load postmortems and runbooks from disk into the database with embeddings.

Documents live as Markdown files with YAML frontmatter under
``data/postmortems/`` and ``data/runbooks/``. This module parses them,
computes embeddings, and upserts them into Postgres.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import text

from sentinel.config import get_settings
from sentinel.db import session_scope
from sentinel.logging import get_logger
from sentinel.retrieval.embeddings import Embedder

log = get_logger(__name__)

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def _parse_doc(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        raise ValueError(f"{path}: missing YAML frontmatter")
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2).strip()
    return meta, body


def load_postmortems() -> int:
    """Load all postmortems from disk into Postgres. Returns count loaded."""
    settings = get_settings()
    embedder = Embedder()
    paths = sorted(settings.postmortems_dir.glob("*.md"))
    if not paths:
        log.warning("no_postmortems_found", dir=str(settings.postmortems_dir))
        return 0

    docs: list[dict] = []
    for p in paths:
        meta, body = _parse_doc(p)
        docs.append(
            {
                "id": meta["id"],
                "title": meta["title"],
                "incident_date": meta["incident_date"]
                if isinstance(meta["incident_date"], date)
                else date.fromisoformat(str(meta["incident_date"])),
                "services": list(meta.get("services", [])),
                "root_cause": meta["root_cause"],
                "resolution": meta["resolution"],
                "blast_radius": meta.get("blast_radius"),
                "mttr_minutes": meta.get("mttr_minutes"),
                "body": body,
            }
        )

    embed_inputs = [
        f"{d['title']}\n{d['root_cause']}\n{d['resolution']}\n{d['body']}" for d in docs
    ]
    embeddings = embedder.embed(embed_inputs)

    with session_scope() as s:
        for d, emb in zip(docs, embeddings, strict=True):
            s.execute(
                text(
                    """
                    INSERT INTO postmortems
                        (id, title, incident_date, services, root_cause, resolution,
                         blast_radius, mttr_minutes, body, embedding)
                    VALUES
                        (:id, :title, :incident_date, CAST(:services AS TEXT[]),
                         :root_cause, :resolution, :blast_radius, :mttr_minutes,
                         :body, :embedding)
                    ON CONFLICT (id) DO UPDATE SET
                        title = EXCLUDED.title,
                        incident_date = EXCLUDED.incident_date,
                        services = EXCLUDED.services,
                        root_cause = EXCLUDED.root_cause,
                        resolution = EXCLUDED.resolution,
                        blast_radius = EXCLUDED.blast_radius,
                        mttr_minutes = EXCLUDED.mttr_minutes,
                        body = EXCLUDED.body,
                        embedding = EXCLUDED.embedding
                    """
                ),
                {**d, "embedding": emb},
            )
    log.info("postmortems_loaded", count=len(docs))
    return len(docs)


def load_runbooks() -> int:
    """Load all runbooks from disk. Returns count loaded."""
    settings = get_settings()
    embedder = Embedder()
    paths = sorted(settings.runbooks_dir.glob("*.md"))
    if not paths:
        log.warning("no_runbooks_found", dir=str(settings.runbooks_dir))
        return 0

    docs: list[dict] = []
    for p in paths:
        meta, body = _parse_doc(p)
        docs.append(
            {
                "id": meta["id"],
                "title": meta["title"],
                "services": list(meta.get("services", [])),
                "triggers": list(meta.get("triggers", [])),
                "steps": body,
            }
        )

    embed_inputs = [f"{d['title']}\n{' '.join(d['triggers'])}\n{d['steps']}" for d in docs]
    embeddings = embedder.embed(embed_inputs)

    with session_scope() as s:
        for d, emb in zip(docs, embeddings, strict=True):
            s.execute(
                text(
                    """
                    INSERT INTO runbooks
                        (id, title, services, triggers, steps, embedding)
                    VALUES
                        (:id, :title, CAST(:services AS TEXT[]),
                         CAST(:triggers AS TEXT[]), :steps, :embedding)
                    ON CONFLICT (id) DO UPDATE SET
                        title = EXCLUDED.title,
                        services = EXCLUDED.services,
                        triggers = EXCLUDED.triggers,
                        steps = EXCLUDED.steps,
                        embedding = EXCLUDED.embedding
                    """
                ),
                {**d, "embedding": emb},
            )
    log.info("runbooks_loaded", count=len(docs))
    return len(docs)
