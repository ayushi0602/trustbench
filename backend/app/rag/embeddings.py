"""Embedding models.

* SentenceTransformerEmbedder - the real embedder (all-MiniLM-L6-v2, 384 dims, CPU/MPS friendly).
* HashingEmbedder - a deterministic bag-of-words embedder used ONLY to keep unit
  tests fast and offline. It is never used by the app unless explicitly configured.
"""
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.core.logging import get_logger

log = get_logger("embeddings")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model %s", model_name)
        # Force CPU: deterministic and avoids MPS edge-cases on M1 for small batches.
        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        return _normalize(vecs)


class HashingEmbedder:
    """Test-only embedder: hashed word unigrams + bigrams, L2-normalised."""

    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.name = f"hashing-{dim}"
        self._vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False, norm=None,
                                      stop_words="english")

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(self._vec.transform(texts).toarray())


@lru_cache(maxsize=4)
def build_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
