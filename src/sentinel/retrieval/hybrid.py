"""Hybrid retrieval (dense + BM25) over the knowledge corpus.

Postmortems and runbooks live in Postgres. Dense search uses pgvector;
sparse search uses an in-process rank-bm25 index built lazily from the
corpus. Scores are normalized to [0, 1] and combined with config-weighted
sum (default 0.6 dense + 0.4 BM25). This is the simplest hybrid scheme that
consistently outperforms either signal alone on retrieval benchmarks.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Literal

from rank_bm25 import BM25Okapi
from sqlalchemy import text

from sentinel.config import get_settings
from sentinel.db import session_scope
from sentinel.logging import get_logger
from sentinel.retrieval.embeddings import Embedder
from sentinel.schemas import RetrievedDoc

log = get_logger(__name__)

DocKind = Literal["postmortem", "runbook"]


@dataclass
class _CorpusDoc:
    doc_id: str
    kind: DocKind
    title: str
    body: str
    metadata: dict


_TOKEN_RE = re.compile(r"\w+")


def _tokenize(s: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(s)]


def _normalize(scores: list[float]) -> list[float]:
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


class HybridRetriever:
    """Dense + BM25 retrieval over postmortems and runbooks.

    The BM25 index is rebuilt lazily and cached in process memory. For a
    multi-worker deployment you'd front this with a shared index (Redis,
    Elasticsearch, or persisted to disk), but for a single-process agent
    runtime this is sufficient and dependency-free.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.embedder = Embedder()
        self._bm25: BM25Okapi | None = None
        self._corpus: list[_CorpusDoc] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Index management
    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """Reload the BM25 corpus from Postgres."""
        with self._lock, session_scope() as s:
            corpus: list[_CorpusDoc] = []
            for row in s.execute(
                text(
                    "SELECT id, title, body, services, root_cause, resolution "
                    "FROM postmortems"
                )
            ):
                corpus.append(
                    _CorpusDoc(
                        doc_id=row.id,
                        kind="postmortem",
                        title=row.title,
                        body=f"{row.title}\n{row.root_cause}\n{row.resolution}\n{row.body}",
                        metadata={"services": list(row.services)},
                    )
                )
            for row in s.execute(
                text("SELECT id, title, steps, services, triggers FROM runbooks")
            ):
                corpus.append(
                    _CorpusDoc(
                        doc_id=row.id,
                        kind="runbook",
                        title=row.title,
                        body=f"{row.title}\n{row.steps}",
                        metadata={
                            "services": list(row.services),
                            "triggers": list(row.triggers or []),
                        },
                    )
                )
            self._corpus = corpus
            tokenized = [_tokenize(d.body) for d in corpus]
            self._bm25 = BM25Okapi(tokenized) if tokenized else None
            log.info("retrieval_index_refreshed", n_docs=len(corpus))

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        services_filter: list[str] | None = None,
    ) -> list[RetrievedDoc]:
        if self._bm25 is None:
            self.refresh()

        top_k = top_k or self.settings.retrieval_top_k
        dense = self._dense_search(query, top_k=top_k * 3, services_filter=services_filter)
        sparse = self._bm25_search(query, top_k=top_k * 3, services_filter=services_filter)
        return self._fuse(dense, sparse, top_k=top_k)

    # ------------------------------------------------------------------ #
    # Dense
    # ------------------------------------------------------------------ #
    def _dense_search(
        self,
        query: str,
        *,
        top_k: int,
        services_filter: list[str] | None,
    ) -> dict[tuple[str, str], tuple[RetrievedDoc, float]]:
        emb = self.embedder.embed_one(query)
        filter_clause = ""
        params: dict = {"emb": emb, "k": top_k}
        if services_filter:
            filter_clause = "WHERE services && CAST(:services AS TEXT[])"
            params["services"] = services_filter

        results: dict[tuple[str, str], tuple[RetrievedDoc, float]] = {}
        with session_scope() as s:
            for kind, table, snippet_col in (
                ("postmortem", "postmortems", "root_cause"),
                ("runbook", "runbooks", "steps"),
            ):
                sql = text(
                    f"""
                    SELECT id, title, {snippet_col} AS snippet, services,
                           1 - (embedding <=> CAST(:emb AS vector)) AS score
                    FROM {table}
                    {filter_clause}
                    ORDER BY embedding <=> CAST(:emb AS vector)
                    LIMIT :k
                    """
                )
                for row in s.execute(sql, params):
                    doc = RetrievedDoc(
                        doc_id=row.id,
                        kind=kind,  # type: ignore[arg-type]
                        title=row.title,
                        snippet=(row.snippet or "")[:500],
                        score=float(row.score),
                        dense_score=float(row.score),
                        metadata={"services": list(row.services)},
                    )
                    results[(kind, row.id)] = (doc, float(row.score))
        return results

    # ------------------------------------------------------------------ #
    # Sparse
    # ------------------------------------------------------------------ #
    def _bm25_search(
        self,
        query: str,
        *,
        top_k: int,
        services_filter: list[str] | None,
    ) -> dict[tuple[str, str], tuple[RetrievedDoc, float]]:
        if not self._bm25 or not self._corpus:
            return {}
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )

        results: dict[tuple[str, str], tuple[RetrievedDoc, float]] = {}
        for idx, raw_score in ranked:
            if len(results) >= top_k:
                break
            doc = self._corpus[idx]
            if services_filter:
                doc_services = set(doc.metadata.get("services", []))
                if not (doc_services & set(services_filter)):
                    continue
            results[(doc.kind, doc.doc_id)] = (
                RetrievedDoc(
                    doc_id=doc.doc_id,
                    kind=doc.kind,
                    title=doc.title,
                    snippet=doc.body[:500],
                    score=float(raw_score),
                    bm25_score=float(raw_score),
                    metadata=doc.metadata,
                ),
                float(raw_score),
            )
        return results

    # ------------------------------------------------------------------ #
    # Fusion
    # ------------------------------------------------------------------ #
    def _fuse(
        self,
        dense: dict[tuple[str, str], tuple[RetrievedDoc, float]],
        sparse: dict[tuple[str, str], tuple[RetrievedDoc, float]],
        *,
        top_k: int,
    ) -> list[RetrievedDoc]:
        dense_keys = list(dense.keys())
        sparse_keys = list(sparse.keys())
        dense_norm = dict(
            zip(dense_keys, _normalize([dense[k][1] for k in dense_keys]), strict=True)
        )
        sparse_norm = dict(
            zip(
                sparse_keys, _normalize([sparse[k][1] for k in sparse_keys]), strict=True
            )
        )

        all_keys = set(dense_keys) | set(sparse_keys)
        w_d = self.settings.retrieval_dense_weight
        w_b = self.settings.retrieval_bm25_weight

        fused: list[RetrievedDoc] = []
        for key in all_keys:
            base = (dense.get(key) or sparse.get(key))[0]  # type: ignore[index]
            d = dense_norm.get(key, 0.0)
            b = sparse_norm.get(key, 0.0)
            combined = w_d * d + w_b * b
            base.score = combined
            base.dense_score = dense.get(key, (None, 0.0))[1] if key in dense else None
            base.bm25_score = sparse.get(key, (None, 0.0))[1] if key in sparse else None
            fused.append(base)

        fused.sort(key=lambda d: d.score, reverse=True)
        return fused[:top_k]
