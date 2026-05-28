# Sentinel-RCA

**Autonomous multi-agent root cause analysis and incident prevention for production systems.**

Sentinel-RCA ingests live telemetry (logs, metrics, traces, change events), predicts incidents before SLO breach, performs cross-signal root cause analysis, retrieves relevant prior postmortems and runbooks, and proposes remediation — with a rigorous offline eval harness that replays labeled historical incidents.

> Built as a portfolio reference implementation of production agent patterns: LangGraph orchestration, hybrid LLM routing, hybrid retrieval, and replay-based evaluation.

---

## Why this exists

Today's AIOps tools alert *after* degradation and dump correlated signals on the on-call. They don't reason across signals, they don't learn from prior incidents, and they have no honest eval story. Sentinel-RCA closes that loop:

```
   Telemetry → Predict → Diagnose → Recommend → Verify → Learn
```

Every prompt, every retrieval, every agent step is replayable against a labeled corpus so regressions are caught *before* they reach on-call.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                       Ingestion Layer                            │
│   Loghub HDFS/BGL  •  OTel collector (stub)  •  Change events    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                ┌────────────▼────────────┐
                │  Parsing + Embedding    │
                │  Drain3 templates       │
                │  BGE-small (384-dim)    │
                └────────────┬────────────┘
                             │
                ┌────────────▼────────────┐
                │  pgvector + BM25        │
                │  Hybrid retrieval       │
                │  (0.6 dense + 0.4 BM25) │
                └────────────┬────────────┘
                             │
       ┌─────────────────────▼─────────────────────┐
       │           LangGraph Agent Mesh            │
       │                                           │
       │   ┌─────────┐  dismiss? ────────► END     │
       │   │ Triage  │                             │
       │   │ (Groq)  │──────┐                      │
       │   └─────────┘      │ investigate          │
       │                    ▼                      │
       │            ┌────────────┐                 │
       │            │  Retrieve  │                 │
       │            └─────┬──────┘                 │
       │                  ▼                        │
       │         ┌────────────────┐                │
       │         │  Investigator  │                │
       │         │     (Groq)     │                │
       │         └─────┬──────────┘                │
       │               ▼                           │
       │         ┌────────────┐  capped? ──► END   │
       │         │ Cost Guard │                    │
       │         └────┬───────┘                    │
       │              ▼                            │
       │       ┌──────────────┐                    │
       │       │ Synthesizer  │                    │
       │       │   (Claude)   │                    │
       │       └──────┬───────┘                    │
       └──────────────│────────────────────────────┘
                     ▼
        ┌────────────────────────┐
        │ InvestigationResult     │
        │ + persisted to Postgres │
        └─────────────┬──────────┘
                      │
         ┌────────────▼────────────┐
         │  Eval / Replay Harness  │
         │  Triage · keyword recall│
         │  Jaccard · groundedness │
         │  Cost · p95 latency     │
         └─────────────────────────┘
```

**Hybrid LLM routing:** small/fast model (Groq Llama 3.3 70B) handles triage and hypothesis generation; frontier model (Claude Sonnet) handles cross-signal synthesis and remediation reasoning. Routing is config-driven and swappable for self-hosted vLLM.

---

## Quickstart

The fastest path from clone to a running demo:

```bash
git clone <repo> && cd sentinel-rca
./scripts/bootstrap.sh         # docker + venv + deps + DB schema + sample data
$EDITOR .env                   # add ANTHROPIC_API_KEY and GROQ_API_KEY
source .venv/bin/activate
sentinel investigate data/example_bundles/checkout_api_sev2.json
```

Manual setup, step by step:

```bash
# 1. Start Postgres + pgvector
docker compose -f docker/docker-compose.yml up -d

# 2. Python env
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Configure
cp .env.example .env       # add ANTHROPIC_API_KEY and GROQ_API_KEY

# 4. Apply schema, load postmortems and runbooks
python scripts/seed_db.py

# 5. (Optional) Ingest a real log corpus
python scripts/fetch_loghub.py --dataset hdfs
sentinel ingest loghub --dataset hdfs --path data/raw/hdfs.log --limit 50000

# 6. Run an investigation on a sample incident
sentinel investigate data/example_bundles/checkout_api_sev2.json

# 7. Replay the labeled golden set and compute metrics
sentinel eval replay --output eval_results.json

# 8. Launch the demo UI
streamlit run src/sentinel/ui/streamlit_app.py
```

---

## Results

> Run `make eval` then `make eval-baseline` to populate with your numbers.

| Metric | Value |
| --- | --- |
| Triage precision | — |
| Triage recall | — |
| Root-cause keyword recall | — |
| Affected-service Jaccard | — |
| Recommendation-theme recall | — |
| Synthesis groundedness | — |
| Mean cost per incident (USD) | — |
| p95 latency (ms) | — |
| Incidents in suite | 19 (15 real + 4 dismiss) |

Measured on the golden incident suite covering: Redis pool exhaustion, DB failover, feature-flag misconfig, payment cascade, JVM OOM, DNS overload, cert expiry, Kafka backpressure, cross-AZ partition, disk full, JWT expiry, CDN stampede, schema drift, node eviction storm, and 4 dismiss cases (scheduled batch, post-deploy warmup, canary error budget, load-test traffic).

---

```
src/sentinel/
├── config.py            Pydantic Settings; everything overridable via env
├── schemas.py           Pydantic data models shared across modules
├── logging.py           structlog setup (JSON or console renderer)
├── observability.py     OpenTelemetry tracing + Prometheus metrics
├── db.py                SQLAlchemy engine + session_scope
├── cli.py               Typer-based `sentinel` entry point
├── llm/
│   └── router.py        Hybrid Groq + Anthropic router with cost tracking
├── ingestion/
│   ├── loghub.py        HDFS / BGL parsers
│   ├── parser.py        Drain3 template miner wrapper
│   └── pipeline.py      Parse → embed → upsert pipeline
├── retrieval/
│   ├── embeddings.py    BGE-small embedder
│   ├── hybrid.py        pgvector + BM25 fusion retriever
│   └── loader.py        Postmortem / runbook ingestion
├── agents/
│   ├── prompts.py       All system prompts, versioned
│   ├── state.py         LangGraph state type
│   ├── rendering.py     Bundle → prompt rendering helpers
│   ├── triage.py        Triage node (Groq)
│   ├── retrieve.py      Retrieval node
│   ├── investigator.py  Hypothesis-generation node (Groq)
│   ├── synthesizer.py   Final synthesis node (Claude)
│   ├── guards.py        Cost guardrail + routing logic
│   └── graph.py         LangGraph topology + run_investigation()
├── eval/
│   ├── metrics.py       Per-incident + suite-level scoring
│   ├── groundedness.py  LLM-as-judge groundedness scorer
│   └── replay.py        Golden-set replay + regression gate
└── ui/
    └── streamlit_app.py 3-tab demo UI

data/
├── postmortems/         9 labeled incident reports (RAG corpus)
├── runbooks/            6 runbooks for common failure modes
├── example_bundles/     6 IncidentBundle JSONs for the demo
└── golden_incidents.json  19-incident eval suite (15 real + 4 dismiss)

tests/                   pytest suite (unit + integration)
scripts/                 fetch_loghub, seed_db, bootstrap
docker/                  docker-compose + init.sql
.github/workflows/ci.yml lint + tests + eval regression gate
```

---

## Development

```bash
# Run tests
pytest

# Lint + format
ruff check src tests
ruff format src tests

# Type check
mypy src/sentinel

# Replay eval (requires API keys + seeded DB)
sentinel eval replay --output eval_results.json
sentinel eval regression eval_results.json eval_baseline.json
```

Every PR runs lint, mypy, pytest, and (if API keys are configured) the
golden-set replay with a 5% regression gate.

---

## Eval philosophy

A pretty demo without an eval harness is a vibe, not a system. Sentinel-RCA ships with:

- **Golden incident set** — 19 labeled incidents: 15 real failures (Redis pool exhaustion, DB replication lag, feature-flag misconfig, provider cascade, JVM OOM, DNS overload, cert expiry, Kafka backpressure, cross-AZ partition, disk full, JWT expiry, CDN stampede, schema drift, node eviction storm) plus **4 dismiss cases** (scheduled batch spikes, post-deploy JIT warmup, canary error budgets, load-test traffic)
- **Why the dismiss cases matter** — triage precision is meaningless on a suite of only-real incidents, because an agent that flags *everything* as real scores 100%. The negative examples turn triage scoring into a real confusion matrix (precision = did we avoid false alarms; recall = did we catch the real ones)
- **Replay harness** — deterministic re-execution of the agent graph against fixed inputs
- **Per-stage metrics** — triage precision/recall, root-cause keyword recall, affected-service Jaccard, recommendation-theme recall, and LLM-judged synthesis groundedness. Diagnostic-quality metrics are averaged over real incidents only, since a correctly-dismissed alert has no synthesis to grade
- **Cost + latency tracking** — per-incident $ and p95 latency, broken down by agent node
- **Regression CI** — PRs that degrade golden-set metrics by >5% fail the build

---

## Roadmap (post-MVP)

- Self-hosted OSS via vLLM (Llama 3.1 8B for triage, 70B for synthesis)
- Time-series forecasting agent (Chronos-Bolt) for 5–30 min ahead anomaly prediction
- Live OTel collector integration with ClickHouse backend
- Chaos Mesh harness for synthetic incident injection on a kind cluster
- Helm chart + multi-tenant deployment
- Human-in-the-loop remediation execution with approval gates

---

## License

MIT
