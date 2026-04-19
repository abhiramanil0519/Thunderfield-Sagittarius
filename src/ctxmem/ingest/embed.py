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

    def __init__(self, model: str | None = None, batch: int | None = None, max_chars: int | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = model or settings.embed_model
        self.batch = batch or settings.embed_batch
        self.max_chars = max_chars or settings.embed_max_chars
        self._model = SentenceTransformer(self.name, device="cpu")
        # Assembly tokenizes into many short tokens, so chunks hit the 512-token limit and
        # CPU embedding is compute-bound. The token cap is the real cost lever.
        self._model.max_seq_length = settings.embed_max_tokens
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        clipped = [t[: self.max_chars] for t in texts]
        return self._model.encode(
            clipped, batch_size=self.batch, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)


class FakeEmbedder:
    """Deterministic bag-of-tokens hashing embedder for tests (no model download).

    Similar texts get similar vectors, so retrieval tests are meaningful.
    """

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
