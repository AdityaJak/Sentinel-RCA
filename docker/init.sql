-- Sentinel-RCA initial schema
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Log templates extracted by Drain3 (parsed log skeletons with placeholders)
CREATE TABLE IF NOT EXISTS log_templates (
    id           BIGSERIAL PRIMARY KEY,
    template     TEXT NOT NULL UNIQUE,
    cluster_size INTEGER NOT NULL DEFAULT 1,
    first_seen   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    embedding    vector(384)
);
CREATE INDEX IF NOT EXISTS log_templates_embedding_idx
    ON log_templates USING hnsw (embedding vector_cosine_ops);

-- Parsed log events
CREATE TABLE IF NOT EXISTS log_events (
    id           BIGSERIAL PRIMARY KEY,
    incident_id  TEXT,
    template_id  BIGINT REFERENCES log_templates(id),
    service      TEXT,
    host         TEXT,
    level        TEXT,
    timestamp    TIMESTAMPTZ NOT NULL,
    raw          TEXT NOT NULL,
    parameters   JSONB
);
CREATE INDEX IF NOT EXISTS log_events_incident_idx ON log_events (incident_id);
CREATE INDEX IF NOT EXISTS log_events_time_idx ON log_events (timestamp DESC);

-- Postmortems (institutional memory; primary RAG corpus)
CREATE TABLE IF NOT EXISTS postmortems (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    incident_date DATE NOT NULL,
    services      TEXT[] NOT NULL,
    root_cause    TEXT NOT NULL,
    resolution    TEXT NOT NULL,
    blast_radius  TEXT,
    mttr_minutes  INTEGER,
    body          TEXT NOT NULL,
    embedding     vector(384)
);
CREATE INDEX IF NOT EXISTS postmortems_embedding_idx
    ON postmortems USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS postmortems_body_trgm_idx
    ON postmortems USING gin (body gin_trgm_ops);

-- Runbooks (operational procedures)
CREATE TABLE IF NOT EXISTS runbooks (
    id        TEXT PRIMARY KEY,
    title     TEXT NOT NULL,
    services  TEXT[] NOT NULL,
    triggers  TEXT[],
    steps     TEXT NOT NULL,
    embedding vector(384)
);
CREATE INDEX IF NOT EXISTS runbooks_embedding_idx
    ON runbooks USING hnsw (embedding vector_cosine_ops);

-- Investigations (an agent run on an incident)
CREATE TABLE IF NOT EXISTS investigations (
    id              TEXT PRIMARY KEY,
    incident_id     TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ,
    status          TEXT NOT NULL,
    triage_summary  TEXT,
    root_cause      TEXT,
    recommendations JSONB,
    citations       JSONB,
    cost_usd        NUMERIC(10, 6),
    total_tokens    INTEGER,
    latency_ms      INTEGER,
    trace_id        TEXT
);

-- Agent step traces (one row per LangGraph node execution)
CREATE TABLE IF NOT EXISTS agent_steps (
    id               BIGSERIAL PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    node             TEXT NOT NULL,
    model            TEXT NOT NULL,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    duration_ms      INTEGER,
    input_tokens     INTEGER,
    output_tokens    INTEGER,
    cost_usd         NUMERIC(10, 6),
    input            JSONB,
    output           JSONB
);
CREATE INDEX IF NOT EXISTS agent_steps_investigation_idx
    ON agent_steps (investigation_id);
