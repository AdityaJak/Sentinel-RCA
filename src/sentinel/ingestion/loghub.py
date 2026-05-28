"""Loghub dataset adapter.

Loghub is the de-facto public benchmark corpus for log analysis research
(see Zhu et al., 2023). We support HDFS and BGL out of the box; both are
distributed as plain-text logs with optional anomaly labels.

This module reads pre-downloaded Loghub files from ``data/raw/`` and yields
:py:class:`LogEvent` objects. The download itself is left to a script
(``scripts/fetch_loghub.py``) so this module stays network-free and testable.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from sentinel.logging import get_logger
from sentinel.schemas import LogEvent, LogLevel

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# HDFS format:
#   081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 ...
#   YYMMDD HHMMSS PID LEVEL COMPONENT: MESSAGE
# --------------------------------------------------------------------------- #
_HDFS_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+"
    r"(?P<component>[\w.$]+):\s+(?P<msg>.*)$"
)

# --------------------------------------------------------------------------- #
# BGL format:
#   - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
#   LABEL TIMESTAMP DATE NODE TIMESTAMP_STR NODE_REPEAT TYPE COMPONENT LEVEL MESSAGE
# --------------------------------------------------------------------------- #
_BGL_RE = re.compile(
    r"^(?P<label>[-\w]+)\s+(?P<unix_ts>\d+)\s+(?P<date>\S+)\s+"
    r"(?P<node>\S+)\s+(?P<ts_str>\S+)\s+(?P<node_repeat>\S+)\s+"
    r"(?P<type>\S+)\s+(?P<component>\S+)\s+(?P<level>\S+)\s+(?P<msg>.*)$"
)


def _parse_hdfs_level(s: str) -> LogLevel:
    try:
        return LogLevel(s.upper())
    except ValueError:
        return LogLevel.INFO


def iter_hdfs(path: Path, service: str = "hdfs") -> Iterator[LogEvent]:
    """Yield :py:class:`LogEvent` from an HDFS Loghub file."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            m = _HDFS_RE.match(line)
            if not m:
                log.debug("hdfs_parse_skip", lineno=lineno, line=line[:120])
                continue
            try:
                dt = datetime.strptime(
                    m.group("date") + m.group("time"), "%y%m%d%H%M%S"
                ).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            yield LogEvent(
                timestamp=dt,
                service=service,
                host=m.group("pid"),
                level=_parse_hdfs_level(m.group("level")),
                raw=line,
                parameters={"component": m.group("component"), "message": m.group("msg")},
            )


def iter_bgl(path: Path, service: str = "bgl") -> Iterator[LogEvent]:
    """Yield :py:class:`LogEvent` from a BGL Loghub file."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            m = _BGL_RE.match(line)
            if not m:
                log.debug("bgl_parse_skip", lineno=lineno, line=line[:120])
                continue
            try:
                dt = datetime.fromtimestamp(int(m.group("unix_ts")), tz=timezone.utc)
            except (ValueError, OSError):
                continue
            yield LogEvent(
                timestamp=dt,
                service=service,
                host=m.group("node"),
                level=_parse_hdfs_level(m.group("level")),
                raw=line,
                parameters={
                    "component": m.group("component"),
                    "type": m.group("type"),
                    "label": m.group("label"),  # "-" means normal; other = anomaly
                    "message": m.group("msg"),
                },
            )


# --------------------------------------------------------------------------- #
# Public entry
# --------------------------------------------------------------------------- #


def load_dataset(
    dataset: str, path: Path, limit: int | None = None
) -> Iterator[LogEvent]:
    """Load a Loghub dataset by name. ``limit`` caps total events emitted."""
    if dataset == "hdfs":
        it: Iterator[LogEvent] = iter_hdfs(path)
    elif dataset == "bgl":
        it = iter_bgl(path)
    else:
        raise ValueError(f"unknown dataset: {dataset!r} (supported: hdfs, bgl)")

    n = 0
    for evt in it:
        if limit is not None and n >= limit:
            return
        yield evt
        n += 1
