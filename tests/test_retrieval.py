"""Tests for hybrid retrieval fusion math.

The DB-dependent search paths are covered by the end-to-end graph test with a
fake retriever. Here we test the fusion arithmetic, which is the part most
likely to regress.
"""

from __future__ import annotations

import pytest

from sentinel.retrieval.hybrid import _normalize, _tokenize


def test_normalize_basic_range():
    assert _normalize([0, 5, 10]) == [0.0, 0.5, 1.0]


def test_normalize_handles_constant_values():
    # All-equal scores collapse to zero (we don't want them to dominate fusion)
    assert _normalize([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]


def test_normalize_handles_empty():
    assert _normalize([]) == []


def test_normalize_single_value():
    assert _normalize([5.0]) == [0.0]


def test_tokenize_basic():
    assert _tokenize("Redis pool exhausted!") == ["redis", "pool", "exhausted"]


def test_tokenize_handles_punctuation_and_case():
    out = _tokenize("HTTP/1.1 503 Service-Unavailable")
    assert "http" in out
    assert "503" in out
    assert "service" in out
    assert "unavailable" in out


def test_tokenize_empty_string():
    assert _tokenize("") == []


def test_tokenize_underscores_preserved():
    # Underscores are word chars; identifier-like tokens survive
    assert _tokenize("error_rate_pct") == ["error_rate_pct"]


# --------------------------------------------------------------------------- #
# Fusion behavior — exercised via a tiny synthetic two-doc scenario
# --------------------------------------------------------------------------- #
def test_fusion_weights_apply_correctly(monkeypatch):
    """A doc strong in dense + weak in sparse should still rank top with default weights."""
    from sentinel.config import get_settings
    from sentinel.retrieval.hybrid import HybridRetriever
    from sentinel.schemas import RetrievedDoc

    s = get_settings()
    # Confirm default weights are 0.6 / 0.4
    assert s.retrieval_dense_weight == pytest.approx(0.6)
    assert s.retrieval_bm25_weight == pytest.approx(0.4)

    r = HybridRetriever.__new__(HybridRetriever)  # skip embedder init
    r.settings = s

    doc_a = RetrievedDoc(doc_id="A", kind="postmortem", title="A", snippet="", score=0.0)
    doc_b = RetrievedDoc(doc_id="B", kind="postmortem", title="B", snippet="", score=0.0)
    dense = {("postmortem", "A"): (doc_a, 0.95), ("postmortem", "B"): (doc_b, 0.10)}
    sparse = {("postmortem", "A"): (doc_a, 1.0), ("postmortem", "B"): (doc_b, 5.0)}

    out = r._fuse(dense, sparse, top_k=2)
    ids = [d.doc_id for d in out]
    # A: dense_norm=1.0, sparse_norm=0.0 -> 0.6
    # B: dense_norm=0.0, sparse_norm=1.0 -> 0.4
    # A should rank above B
    assert ids[0] == "A"
    assert ids[1] == "B"
    assert out[0].score == pytest.approx(0.6)
    assert out[1].score == pytest.approx(0.4)


def test_fusion_returns_at_most_top_k():
    from sentinel.config import get_settings
    from sentinel.retrieval.hybrid import HybridRetriever
    from sentinel.schemas import RetrievedDoc

    r = HybridRetriever.__new__(HybridRetriever)
    r.settings = get_settings()

    docs = {
        ("postmortem", f"d{i}"): (
            RetrievedDoc(doc_id=f"d{i}", kind="postmortem", title=f"d{i}", snippet="", score=0.0),
            float(i),
        )
        for i in range(10)
    }
    out = r._fuse(docs, {}, top_k=3)
    assert len(out) == 3
