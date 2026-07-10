"""Embedding providers.

The default `OfflineEmbeddings` is a deterministic hashed word/char n-gram
representation. It is intentionally dependency-free and reproducible so the eval
harness and CI produce stable, honest numbers without any API keys or model
downloads. Swap in `OpenAIEmbeddings` via config for production-grade semantics.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Protocol

import numpy as np

from .config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class Embeddings(Protocol):
    dim: int

    def embed(self, texts: List[str]) -> np.ndarray: ...


class OfflineEmbeddings:
    """Hashed bag-of-(word + char-trigram) features, L2-normalized.

    Deterministic and fast. Good enough for lexical/semantic-ish retrieval over a
    curated corpus; strong enough to make the self-correction loop measurable.
    """

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or settings.embedding_dim

    def _hash(self, token: str) -> int:
        h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(h, "big") % self.dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokenize(text)
        for tok in tokens:
            vec[self._hash(tok)] += 1.0
            for i in range(len(tok) - 2):
                vec[self._hash("#" + tok[i : i + 3])] += 0.5
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts]).astype(np.float32)


class OpenAIEmbeddings:
    """Production embedding backend. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI  # imported lazily so offline mode needs no dep

        self._client = OpenAI()
        self._model = model
        self.dim = 1536

    def embed(self, texts: List[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def get_embeddings() -> Embeddings:
    if settings.embedding_backend == "openai":
        return OpenAIEmbeddings()
    return OfflineEmbeddings()
