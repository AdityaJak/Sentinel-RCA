"""Tests for log parsing and ingestion helpers.

These tests are pure-function and don't require a database or models, so they
run in <1s on CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sentinel.ingestion.loghub import iter_bgl, iter_hdfs
from sentinel.ingestion.parser import TemplateParser
from sentinel.schemas import LogEvent, LogLevel


# --------------------------------------------------------------------------- #
# Loghub parsers
# --------------------------------------------------------------------------- #
HDFS_SAMPLE = """\
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
081109 203807 222 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-6952295868487656571 terminating
081109 203807 223 WARN dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_-6952295868487656571
not_a_valid_line_at_all
081109 204005 252 ERROR dfs.DataNode$DataXceiver: 10.251.31.180:50010:DataXceiver
"""


def test_hdfs_parser_extracts_levels_and_timestamps(tmp_path: Path):
    p = tmp_path / "hdfs.log"
    p.write_text(HDFS_SAMPLE)
    events = list(iter_hdfs(p))
    assert len(events) == 4  # invalid line dropped
    levels = [e.level for e in events]
    assert levels.count(LogLevel.INFO) == 2
    assert LogLevel.WARN in levels
    assert LogLevel.ERROR in levels
    assert events[0].service == "hdfs"
    # PID becomes "host" surrogate
    assert events[0].host == "148"
    assert "PacketResponder" in events[0].parameters["component"]


def test_hdfs_parser_handles_empty_file(tmp_path: Path):
    p = tmp_path / "empty.log"
    p.write_text("")
    assert list(iter_hdfs(p)) == []


def test_hdfs_parser_handles_malformed_timestamp(tmp_path: Path):
    p = tmp_path / "bad.log"
    p.write_text("999999 999999 1 INFO foo: msg\n")
    # Malformed timestamp causes the line to be dropped, not crash
    assert list(iter_hdfs(p)) == []


BGL_SAMPLE = """\
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
KERNDTLB 1117838572 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.52.675872 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL data TLB error interrupt
"""


def test_bgl_parser_marks_anomaly_label(tmp_path: Path):
    p = tmp_path / "bgl.log"
    p.write_text(BGL_SAMPLE)
    events = list(iter_bgl(p))
    assert len(events) == 2
    assert events[0].parameters["label"] == "-"  # normal
    assert events[1].parameters["label"] == "KERNDTLB"  # anomaly
    assert events[1].level == LogLevel.FATAL


# --------------------------------------------------------------------------- #
# Drain3 template parser
# --------------------------------------------------------------------------- #
def _evt(msg: str) -> LogEvent:
    from datetime import datetime, timezone

    return LogEvent(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        service="svc",
        level=LogLevel.INFO,
        raw=msg,
        parameters={"message": msg},
    )


def test_template_parser_clusters_similar_lines():
    p = TemplateParser()
    t1 = p.add(_evt("user 42 logged in from 10.0.0.1"))
    t2 = p.add(_evt("user 88 logged in from 10.0.0.2"))
    t3 = p.add(_evt("user 91 logged in from 10.0.0.3"))
    assert t1.template_id == t2.template_id == t3.template_id
    # Final template should contain wildcards
    assert "<*>" in t1.template


def test_template_parser_separates_distinct_patterns():
    p = TemplateParser()
    t1 = p.add(_evt("user 42 logged in from 10.0.0.1"))
    t2 = p.add(_evt("connection pool exhausted; size=50"))
    assert t1.template_id != t2.template_id


def test_template_parser_annotates_event_in_place():
    p = TemplateParser()
    e = _evt("disk usage at 95% on /var")
    p.add(e)
    assert e.template_id is not None
    assert e.template is not None and len(e.template) > 0


def test_template_parser_all_templates_includes_seen():
    p = TemplateParser()
    p.add(_evt("a 1"))
    p.add(_evt("b 2"))
    p.add(_evt("c 3"))
    all_t = p.all_templates()
    # At least the distinct patterns
    assert len(all_t) >= 1
    assert all(t.cluster_size >= 1 for t in all_t)
