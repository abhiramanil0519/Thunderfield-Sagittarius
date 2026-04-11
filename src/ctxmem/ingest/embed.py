"""Embedders. Local only: disassembled code never leaves the machine."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..config import settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class LocalEmbedder:
    """sentence-transformers on CPU."""

    def __init__(self, model: str | None = None, batch: int | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model or settings.embed_model
        self.batch = batch or settings.embed_batch
        self._model = SentenceTransformer(self.name, device="cpu")
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts), batch_size=self.batch, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
