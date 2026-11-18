"""Embedding backends.

* ``FastEmbedEmbedder`` runs a multilingual model locally on CPU (ONNX), so indexing and
  search cost nothing per call and the corpus never leaves the machine.
* ``HashingEmbedder`` is a deterministic bag-of-n-grams embedder for tests and CI: no
  model download, same vectors on every machine.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

from .text import tr_lower, words

# Models that were trained with instruction prefixes (E5 family).
_PREFIXES: dict[str, tuple[str, str]] = {
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
}


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 16) -> None:
        from fastembed import TextEmbedding  # heavy import, only when a real model is used

        self.name = model_name
        self._model = TextEmbedding(model_name, cache_dir=cache_dir)
        self._batch_size = batch_size
        self._query_prefix, self._passage_prefix = _PREFIXES.get(model_name, ("", ""))
        self.dim = len(self.embed_query("boyut"))

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        items = [self._passage_prefix + t for t in texts]
        return [v.tolist() for v in self._model.embed(items, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self._query_prefix + text]))).tolist()


class HashingEmbedder:
    """Signed feature hashing of words and character trigrams, L2-normalised."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = words(text)
        grams = [g for w in tokens for g in _trigrams(w)]
        for feature in tokens + grams:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vec[bucket] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _trigrams(word: str) -> list[str]:
    padded = f"#{tr_lower(word)}#"
    return [padded[i : i + 3] for i in range(len(padded) - 2)]


def create_embedder(model_name: str, cache_dir: str | None = None) -> Embedder:
    if model_name.startswith("hashing"):
        dim = int(model_name.split("-", 1)[1]) if "-" in model_name else 256
        return HashingEmbedder(dim)
    return FastEmbedEmbedder(model_name, cache_dir=cache_dir)
