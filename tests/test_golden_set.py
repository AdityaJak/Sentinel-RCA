"""Tests that validate the shipped golden incident set against the schema.

If someone edits golden_incidents.json and forgets a field or breaks a type,
the CI gate fails here before the eval harness even runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinel.schemas import GoldenIncident


GOLDEN_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_incidents.json"


def test_golden_file_exists():
    assert GOLDEN_PATH.exists(), "data/golden_incidents.json missing"


def test_golden_set_parses_against_schema():
    raw = json.loads(GOLDEN_PATH.read_text())
    assert isinstance(raw, list)
    assert len(raw) >= 10, "golden set should have at least 10 incidents for meaningful stats"
    for entry in raw:
        GoldenIncident.model_validate(entry)


def test_golden_set_incident_ids_unique():
    raw = json.loads(GOLDEN_PATH.read_text())
    ids = [e["incident_id"] for e in raw]
    assert len(ids) == len(set(ids)), "incident_id must be unique across golden set"


def test_golden_set_covers_multiple_severities():
    raw = json.loads(GOLDEN_PATH.read_text())
    severities = {e["expected_severity"] for e in raw}
    # SEV1 through SEV4 all represented (SEV4 = dismiss-class noise)
    assert len(severities) >= 3, "golden set should span at least SEV1, SEV2, SEV3"


def test_golden_set_includes_dismiss_cases():
    """Triage precision is meaningless without negative examples."""
    raw = json.loads(GOLDEN_PATH.read_text())
    dismiss = [e for e in raw if e.get("expected_is_real_incident", True) is False]
    real = [e for e in raw if e.get("expected_is_real_incident", True)]
    assert len(dismiss) >= 3, "need at least 3 dismiss cases for a meaningful precision metric"
    assert len(real) >= 10, "need a real-incident majority"


def test_dismiss_cases_have_zero_mttr():
    raw = json.loads(GOLDEN_PATH.read_text())
    for e in raw:
        if e.get("expected_is_real_incident", True) is False:
            assert e["historical_mttr_minutes"] == 0, (
                f"{e['incident_id']}: a dismissed alert has no remediation time"
            )


def test_golden_set_covers_diverse_failure_modes():
    """Catches the case where someone adds 10 near-duplicate Redis incidents."""
    raw = json.loads(GOLDEN_PATH.read_text())
    services = set()
    for entry in raw:
        services.update(entry["expected_affected_services"])
    assert len(services) >= 8, (
        f"golden set should touch at least 8 distinct services for coverage; "
        f"got {len(services)}: {sorted(services)}"
    )


def test_golden_set_has_expected_keywords_populated():
    raw = json.loads(GOLDEN_PATH.read_text())
    for entry in raw:
        # We allow expected_recommendation_themes to be empty for low-severity
        # noise-class incidents, but root cause keywords + services must be set.
        assert entry["expected_root_cause_keywords"], entry["incident_id"]
        assert entry["expected_affected_services"], entry["incident_id"]
