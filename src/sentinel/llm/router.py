"""Hybrid LLM router.

Routes requests to the cheap/fast model (Groq Llama) for triage/extraction
and the high-capability model (Claude) for cross-signal synthesis. Tracks
per-call cost and exposes a single :py:meth:`complete` interface so the rest
of the codebase doesn't care which provider is on the other end.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, Literal, TypeVar

import anthropic
from groq import Groq
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from sentinel.config import get_settings
from sentinel.logging import get_logger
from sentinel.schemas import LLMUsage

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

ModelTier = Literal["triage", "synthesis"]

# --------------------------------------------------------------------------- #
# Pricing (USD per 1M tokens). Update as providers change pricing.
# Treat these as authoritative for the cost dashboard; tests assert the keys
# exist for every routable model.
# --------------------------------------------------------------------------- #
PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-opus-4-5": (15.00, 75.00),
    "claude-haiku-4-5": (1.00, 5.00),
    # Groq
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICING:
        log.warning("unknown_model_for_pricing", model=model)
        return 0.0
    in_price, out_price = PRICING[model]
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #


class LLMRouter:
    """Thin facade over Anthropic + Groq with structured output helpers."""

    def __init__(self) -> None:
        settings = get_settings()
        self._anthropic = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._groq = Groq(api_key=settings.groq_api_key)
        self._triage_model = settings.triage_model
        self._synthesis_model = settings.synthesis_model

    def model_for(self, tier: ModelTier) -> str:
        return self._triage_model if tier == "triage" else self._synthesis_model

    # ------------------------------------------------------------------ #
    # Core completion
    # ------------------------------------------------------------------ #
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(
            (anthropic.APIError, anthropic.APIStatusError, ConnectionError)
        ),
        reraise=True,
    )
    def complete(
        self,
        *,
        tier: ModelTier,
        system: str,
        user: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> tuple[str, LLMUsage]:
        """Run a completion, returning (text, usage)."""
        model = self.model_for(tier)
        t0 = time.perf_counter()

        if tier == "triage":
            text, in_toks, out_toks = self._groq_complete(
                model=model,
                system=system,
                user=user,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
            )
        else:
            text, in_toks, out_toks = self._anthropic_complete(
                model=model,
                system=system,
                user=user,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        dt_ms = int((time.perf_counter() - t0) * 1000)
        cost = estimate_cost(model, in_toks, out_toks)
        usage = LLMUsage(
            model=model,
            input_tokens=in_toks,
            output_tokens=out_toks,
            cost_usd=cost,
            duration_ms=dt_ms,
        )
        log.info(
            "llm_call",
            tier=tier,
            model=model,
            in_tokens=in_toks,
            out_tokens=out_toks,
            cost_usd=round(cost, 5),
            duration_ms=dt_ms,
        )
        return text, usage

    def complete_structured(
        self,
        *,
        tier: ModelTier,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int = 2048,
        temperature: float = 0.1,
        max_repairs: int = 1,
    ) -> tuple[T, LLMUsage]:
        """Run a completion, parse JSON into ``schema``, repair on failure."""
        schema_hint = (
            f"\n\nYou MUST respond with a single JSON object matching this schema:\n"
            f"```json\n{json.dumps(schema.model_json_schema(), indent=2)}\n```\n"
            "Return ONLY the JSON object, no preamble, no markdown fences."
        )
        text, usage = self.complete(
            tier=tier,
            system=system + schema_hint,
            user=user,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=True,
        )

        for attempt in range(max_repairs + 1):
            try:
                parsed = schema.model_validate_json(_strip_fences(text))
                return parsed, usage
            except ValidationError as e:
                if attempt >= max_repairs:
                    log.error("llm_structured_parse_failed", error=str(e), raw=text[:500])
                    raise
                log.warning("llm_structured_repair", attempt=attempt + 1, error=str(e))
                text, repair_usage = self.complete(
                    tier=tier,
                    system=system + schema_hint,
                    user=(
                        f"Your previous response failed validation with: {e}\n\n"
                        f"Previous response:\n{text}\n\n"
                        "Return a corrected JSON object. JSON only, no prose."
                    ),
                    max_tokens=max_tokens,
                    temperature=0.0,
                    json_mode=True,
                )
                usage = _sum_usage(usage, repair_usage)
        raise RuntimeError("unreachable")

    # ------------------------------------------------------------------ #
    # Provider impls
    # ------------------------------------------------------------------ #
    def _anthropic_complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        resp = self._anthropic.messages.create(
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    def _groq_complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._groq.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        return text, resp.usage.prompt_tokens, resp.usage.completion_tokens


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    return s.strip()


def _sum_usage(a: LLMUsage, b: LLMUsage) -> LLMUsage:
    return LLMUsage(
        model=a.model,
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cost_usd=a.cost_usd + b.cost_usd,
        duration_ms=a.duration_ms + b.duration_ms,
    )


@lru_cache(maxsize=1)
def get_router() -> LLMRouter:
    return LLMRouter()
