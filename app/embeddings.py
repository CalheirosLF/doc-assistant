"""Embedding providers.

The rest of the app depends only on the :class:`Embedder` protocol, so the
real sentence-transformers model can be swapped for a deterministic fake in
tests (no model download, no infrastructure).
"""

import hashlib
import math
import re
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-z0-9à-ÿ]+")


class Embedder(Protocol):
    """Anything that turns texts into fixed-size vectors."""

    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...


class SentenceTransformerEmbedder:
    """Real embedder backed by sentence-transformers (lazy-loaded).

    The model is downloaded on first use and then runs fully locally —
    no paid API, no data leaves the machine. The default model is small
    and multilingual, so Portuguese and English documents both work.
    """

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        dimension: int = 384,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model = None  # loaded lazily on first embed() call

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]


class FakeEmbedder:
    """Deterministic bag-of-words embedder for tests.

    Each token is hashed into a bucket of the vector; texts that share
    words end up with similar vectors, which is enough to test ranking
    without downloading a real model.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]
