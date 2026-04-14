"""Embedders. Local only: decompiled/disassembled code never leaves the machine."""
from __future__ import annotations

import hashlib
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


class FakeEmbedder:
    """Deterministic bag-of-tokens hashing embedder for tests (no model download)."""

    def __init__(self, dim: int = 384):
        self.name = f"fake-{dim}"
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.replace(",", " ").split():
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out
