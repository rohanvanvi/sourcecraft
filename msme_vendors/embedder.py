"""Lazy sentence-transformers wrapper used to embed vendors and queries."""

from __future__ import annotations

import threading
from typing import Protocol, Sequence

import numpy as np

from .config import MODEL_NAME


class TextEmbedder(Protocol):
    """Minimal interface required by the indexing and search pipeline."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    """Encode text with ``all-MiniLM-L6-v2`` using normalised embeddings.

    The model is loaded on first use so importing the package (for example to
    read CLI help or serve ``/health``) does not pay the PyTorch startup cost.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    def _load(self):
        if self._model is None:
            # A background warm-up may race with the first live search; the
            # double-checked lock makes both wait for a single model load.
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def warm_up(self) -> None:
        """Load the underlying model without encoding anything."""
        self._load()

    @property
    def dimension(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 matrix of L2-normalised embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)
