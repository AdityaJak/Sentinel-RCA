#!/usr/bin/env python3
"""One-shot database seeding.

Usage::

    python scripts/seed_db.py

Runs in order:
    1. Verify the database is reachable
    2. Apply ``docker/init.sql`` if the ``log_templates`` table is missing
    3. Load postmortems from ``data/postmortems/``
    4. Load runbooks from ``data/runbooks/``
    5. Print a summary table

Safe to run repeatedly; all writes are upserts.
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinel.db import session_scope  # noqa: E402
from sentinel.logging import configure_logging, get_logger  # noqa: E402
from sentinel.retrieval.loader import load_postmortems, load_runbooks  # noqa: E402


def _ensure_schema() -> None:
    """Apply init.sql if log_templates table doesn't exist."""
    log = get_logger(__name__)
    with session_scope() as s:
        exists = s.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_name = 'log_templates'"
            )
        ).first()
        if exists:
            log.info("schema_already_applied")
            return

        init_sql = (PROJECT_ROOT / "docker" / "init.sql").read_text()
        log.info("applying_init_sql")
        # Split on semicolon boundaries that aren't inside dollar-quoted strings
        # (init.sql has none, so a naive split is fine here)
        for stmt in init_sql.split(";"):
            stmt = stmt.strip()
            if stmt:
                s.execute(text(stmt))


def _summarize() -> None:
    with session_scope() as s:
        pm_count = s.execute(text("SELECT COUNT(*) FROM postmortems")).scalar()
        rb_count = s.execute(text("SELECT COUNT(*) FROM runbooks")).scalar()
        tpl_count = s.execute(text("SELECT COUNT(*) FROM log_templates")).scalar()
        evt_count = s.execute(text("SELECT COUNT(*) FROM log_events")).scalar()
        inv_count = s.execute(text("SELECT COUNT(*) FROM investigations")).scalar()
    print()
    print(f"  postmortems:   {pm_count}")
    print(f"  runbooks:      {rb_count}")
    print(f"  log_templates: {tpl_count}")
    print(f"  log_events:    {evt_count}")
    print(f"  investigations:{inv_count}")


def main() -> int:
    configure_logging()
    log = get_logger(__name__)
    log.info("seed_start")

    _ensure_schema()
    n_pm = load_postmortems()
    n_rb = load_runbooks()
    log.info("seed_complete", postmortems=n_pm, runbooks=n_rb)
    _summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
