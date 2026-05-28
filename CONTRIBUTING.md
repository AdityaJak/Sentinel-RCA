# Contributing

Sentinel-RCA is a reference implementation of production agent patterns, so
the bar for changes is "this would pass review at an SRE-adjacent AI team".

## Setup

```bash
make bootstrap     # one-shot: venv, deps, docker, schema, sample data
source .venv/bin/activate
```

## Workflow

```bash
make format        # ruff format + autofix
make lint          # ruff check
make type-check    # mypy
make test          # pytest
```

CI runs all four and rejects on any failure.

## Eval gate

If your change touches prompts, the agent graph, the LLM router, or the
retrieval layer, you **must** include the eval results in the PR description:

```bash
make eval
cat eval_results.json
```

If any metric regresses by more than 5% vs `eval_baseline.json`, CI will
fail. The threshold lives in `SENTINEL_REPLAY_REGRESSION_THRESHOLD`.

To intentionally update the baseline (e.g. you improved a metric and want
to lock the gain in):

```bash
cp eval_results.json eval_baseline.json
git add eval_baseline.json
```

## Prompts

All prompts live in `src/sentinel/agents/prompts.py` and are versioned via
the `PROMPT_VERSION` constant at the top of that file. Bump it whenever you
ship a prompt change so historical investigations can be traced back to the
prompt that produced them.

## Adding a golden incident

1. Add the labeled bundle to `data/golden_incidents.json`.
2. Run `pytest tests/test_golden_set.py` to confirm it validates.
3. Run `make eval` and inspect the per-incident scores.
4. If your new incident is well-handled, update the baseline.

## Adding a postmortem or runbook

1. Drop a Markdown file with YAML frontmatter into `data/postmortems/` or
   `data/runbooks/`. Use an existing one as a template — required fields are
   enforced by the loader.
2. Re-run `python scripts/seed_db.py` to embed and upsert it.
