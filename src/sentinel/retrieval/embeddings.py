"""Embedding model wrapper.

Uses ``sentence-transformers`` with BGE-small (384-dim). The model is loaded
lazily and cached at module level so repeated instantiation is cheap.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

import numpy as np

from sentinel.config import get_settings
from sentinel.logging import get_logger

log = get_logger(__name__)

_model_lock = threading.Lock()
_model: Any = None


@lru_cache(maxsize=1)
def _load_model() -> Any:
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    log.info("loading_embedding_model", model=settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


class Embedder:
    """Thin wrapper that returns plain Python lists (pgvector-friendly)."""

    def __init__(self) -> None:
        with _model_lock:
            self._model = _load_model()

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        vecs: np.ndarray = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.astype(np.float32).tolist()

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
