"""Streamlit demo UI for Sentinel-RCA.

Run with:  streamlit run src/sentinel/ui/streamlit_app.py

Three tabs:
1. Investigate — paste/select an incident bundle and run the agent graph
2. History — browse past investigations with cost / latency breakdown
3. Eval — view the latest replay metrics
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import text

from sentinel.agents import run_investigation
from sentinel.config import get_settings
from sentinel.db import session_scope
from sentinel.logging import configure_logging
from sentinel.schemas import EvalMetrics, IncidentBundle

configure_logging()
settings = get_settings()

st.set_page_config(
    page_title="Sentinel-RCA",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Sentinel-RCA")
st.caption(
    "Autonomous multi-agent root cause analysis — LangGraph + hybrid LLM routing"
)

tab_run, tab_history, tab_eval = st.tabs(["Investigate", "History", "Eval"])


# --------------------------------------------------------------------------- #
# Tab 1: Investigate
# --------------------------------------------------------------------------- #
with tab_run:
    st.subheader("Run a new investigation")
    examples_dir = settings.data_dir / "example_bundles"
    examples = sorted(examples_dir.glob("*.json")) if examples_dir.exists() else []

    col_a, col_b = st.columns([1, 2])
    with col_a:
        choice = st.selectbox(
            "Example bundle",
            options=["(paste below)"] + [p.name for p in examples],
        )
    if choice != "(paste below)":
        default_text = (examples_dir / choice).read_text()
    else:
        default_text = "{}"

    with col_b:
        st.caption("Paste or edit an IncidentBundle JSON")

    bundle_json = st.text_area("Incident bundle", value=default_text, height=300)

    if st.button("🔍 Investigate", type="primary"):
        try:
            bundle = IncidentBundle.model_validate_json(bundle_json)
        except Exception as e:  # noqa: BLE001
            st.error(f"Invalid bundle: {e}")
        else:
            with st.spinner("Running agent graph..."):
                result = run_investigation(bundle, persist=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("Status", result.status)
            c2.metric("Cost", f"${result.total_cost_usd:.4f}")
            c3.metric("Tokens", f"{result.total_tokens:,}")

            if result.triage:
                st.subheader("Triage")
                st.json(result.triage.model_dump())
            if result.findings:
                st.subheader("Investigator findings")
                st.json(result.findings.model_dump())
            if result.synthesis:
                st.subheader("Synthesis")
                st.markdown(f"**Root cause:** {result.synthesis.root_cause}")
                st.markdown(f"**Confidence:** {result.synthesis.confidence:.2f}")
                st.markdown(f"**Blast radius:** {result.synthesis.blast_radius}")
                st.markdown("**Recommendations**")
                for i, rec in enumerate(result.synthesis.recommendations, start=1):
                    with st.expander(f"{i}. [{rec.risk}] {rec.title}"):
                        st.write(rec.rationale)
                        for step in rec.steps:
                            st.markdown(f"- {step}")
                        if rec.requires_human_approval:
                            st.warning("Requires human approval before execution")

            if result.retrieved_docs:
                st.subheader("Retrieved context")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "score": d.score,
                                "kind": d.kind,
                                "doc_id": d.doc_id,
                                "title": d.title,
                            }
                            for d in result.retrieved_docs
                        ]
                    )
                )

            if result.usage:
                st.subheader("LLM usage")
                st.dataframe(pd.DataFrame([u.model_dump() for u in result.usage]))


# --------------------------------------------------------------------------- #
# Tab 2: History
# --------------------------------------------------------------------------- #
with tab_history:
    st.subheader("Past investigations")
    with session_scope() as s:
        df = pd.read_sql(
            text(
                """
                SELECT id, incident_id, status, started_at, finished_at,
                       cost_usd, total_tokens, latency_ms, root_cause
                FROM investigations
                ORDER BY started_at DESC
                LIMIT 100
                """
            ),
            s.bind,
        )

    if df.empty:
        st.info("No investigations yet. Run one in the Investigate tab.")
    else:
        st.dataframe(df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                df, x="cost_usd", nbins=20, title="Cost per investigation (USD)"
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(
                df, x="latency_ms", nbins=20, title="Latency per investigation (ms)"
            )
            st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab 3: Eval
# --------------------------------------------------------------------------- #
with tab_eval:
    st.subheader("Latest replay metrics")
    results_path = Path("eval_results.json")
    if results_path.exists():
        metrics = EvalMetrics.model_validate_json(results_path.read_text())
        cols = st.columns(4)
        cols[0].metric("Triage recall", f"{metrics.triage_recall:.2%}")
        cols[1].metric("RC keyword recall", f"{metrics.root_cause_keyword_recall:.2%}")
        cols[2].metric("Service Jaccard", f"{metrics.service_identification_jaccard:.2%}")
        cols[3].metric("Groundedness", f"{metrics.groundedness_rate:.2%}")
        cols2 = st.columns(3)
        cols2[0].metric("Mean cost (USD)", f"${metrics.mean_cost_usd:.4f}")
        cols2[1].metric("p95 latency", f"{metrics.p95_latency_ms:.0f} ms")
        cols2[2].metric("Incidents", str(metrics.n_incidents))

        st.json(metrics.model_dump())
    else:
        st.info(
            "No eval results yet. Run `sentinel eval replay` to generate "
            "`eval_results.json`."
        )
