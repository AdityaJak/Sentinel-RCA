"""LLM-as-judge groundedness scoring.

For each synthesis, ask a model to count the grounded vs ungrounded claims.
Returns a score in [0, 1] = grounded / total. Cheap model is fine — we're
counting, not reasoning.
"""

from __future__ import annotations

import json

from sentinel.agents.rendering import render_bundle_summary, render_retrieved
from sentinel.agents.prompts import GROUNDEDNESS_SYSTEM
from sentinel.llm import get_router
from sentinel.logging import get_logger
from sentinel.schemas import InvestigationResult

log = get_logger(__name__)


def score_groundedness(
    bundle_summary: str, retrieved_summary: str, synthesis_text: str
) -> float:
    router = get_router()
    user = (
        f"SOURCE: INCIDENT BUNDLE\n{bundle_summary}\n\n"
        f"SOURCE: RETRIEVED DOCS\n{retrieved_summary}\n\n"
        f"SYNTHESIS TO GRADE\n{synthesis_text}\n\n"
        'Return JSON: {"grounded_claims": int, "total_claims": int, '
        '"ungrounded_examples": [string]}.'
    )
    text, _usage = router.complete(
        tier="triage",
        system=GROUNDEDNESS_SYSTEM,
        user=user,
        max_tokens=512,
        temperature=0.0,
        json_mode=True,
    )
    try:
        data = json.loads(text)
        g = int(data.get("grounded_claims", 0))
        t = int(data.get("total_claims", 0))
        return g / t if t > 0 else 0.0
    except (json.JSONDecodeError, ValueError, TypeError):
        log.warning("groundedness_parse_failed", raw=text[:300])
        return 0.0


def score_investigation_groundedness(result: InvestigationResult) -> float:
    """Compute groundedness for a completed investigation."""
    if not result.synthesis:
        return 0.0
    synthesis_text = (
        f"Root cause: {result.synthesis.root_cause}\n"
        f"Blast radius: {result.synthesis.blast_radius}\n"
        f"Contributing factors: {'; '.join(result.synthesis.contributing_factors)}\n"
        + "\n".join(
            f"Recommendation: {r.title} — {r.rationale}"
            for r in result.synthesis.recommendations
        )
    )
    # We don't have the original bundle here; this function is used by the
    # replay harness which provides full context separately.
    return 0.0  # placeholder for non-replay callers


def grade_one(
    *, bundle, retrieved, synthesis_text: str
) -> float:
    bundle_summary = render_bundle_summary(bundle)
    retrieved_summary = render_retrieved(retrieved)
    return score_groundedness(bundle_summary, retrieved_summary, synthesis_text)
