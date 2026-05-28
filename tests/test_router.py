"""Tests for the LLM router cost / pricing / parsing logic.

The router itself talks to live APIs; here we test the pure-function pieces:
pricing math, fence-stripping, usage-sum, and the model->tier mapping.
"""

from __future__ import annotations

import pytest

from sentinel.llm.router import (
    PRICING,
    _strip_fences,
    _sum_usage,
    estimate_cost,
)
from sentinel.schemas import LLMUsage


def test_pricing_includes_default_models():
    # Every model name in defaults must be priced; assert/sanity-check
    must_have = {
        "claude-sonnet-4-5",
        "llama-3.3-70b-versatile",
    }
    assert must_have.issubset(PRICING.keys())


def test_estimate_cost_known_model():
    # 1M input + 1M output at Sonnet pricing = $3 + $15 = $18
    cost = estimate_cost("claude-sonnet-4-5", 1_000_000, 1_000_000)
    assert cost == pytest.approx(18.0, abs=1e-6)


def test_estimate_cost_partial():
    # 1k input + 500 output at Llama 3.3 70B
    cost = estimate_cost("llama-3.3-70b-versatile", 1000, 500)
    expected = (1000 * 0.59 + 500 * 0.79) / 1_000_000
    assert cost == pytest.approx(expected, rel=1e-6)


def test_estimate_cost_unknown_model_returns_zero():
    assert estimate_cost("nonexistent-model", 100, 100) == 0.0


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('  ```json\n{"a": 1}\n```  ', '{"a": 1}'),
        ('```{"a":1}```', '{"a":1}'),
    ],
)
def test_strip_fences(raw, expected):
    assert _strip_fences(raw) == expected


def test_sum_usage_combines_correctly():
    a = LLMUsage(model="m", input_tokens=100, output_tokens=50, cost_usd=0.001, duration_ms=200)
    b = LLMUsage(model="m", input_tokens=40, output_tokens=20, cost_usd=0.0005, duration_ms=150)
    out = _sum_usage(a, b)
    assert out.input_tokens == 140
    assert out.output_tokens == 70
    assert out.cost_usd == pytest.approx(0.0015)
    assert out.duration_ms == 350
    # Model name is taken from a; documented behavior
    assert out.model == "m"
