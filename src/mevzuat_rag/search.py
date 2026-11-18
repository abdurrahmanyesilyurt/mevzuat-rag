"""Retrieval: vector search, Turkish full-text search (BM25), explicit article references,
and rank fusion of all three."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from .embeddings import Embedder
from .models import Chunk, Hit
from .references import find_references
from .store import Store

Mode = Literal["vector", "keyword", "hybrid"]
MODES: tuple[Mode, ...] = ("keyword", "vector", "hybrid")


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]], k: int = 60, weights: Mapping[str, float] | None = None
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists of weight / (k + rank).

    RRF only looks at ranks, so cosine similarities and BM25 scores, which live on
    unrelated scales, never have to be calibrated against each other.
    """
    scores: dict[str, float] = {}
    for leg, ids in rankings.items():
        weight = (weights or {}).get(leg, 1.0)
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        candidates: int = 30,
        rrf_k: int = 60,
        keyword_ranking: str = "bm25",
        use_references: bool = True,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.keyword_ranking = keyword_ranking
        self.use_references = use_references
        self.weights = dict(weights or {})

    def vector(self, query: str, k: int) -> list[Hit]:
        rows = self.store.vector_search(
            self.embedder.name, self.embedder.dim, self.embedder.embed_query(query), k
        )
        return [
            Hit(chunk, score, {"vector": i}, similarity=score) for i, (chunk, score) in enumerate(rows, 1)
        ]

    def keyword(self, query: str, k: int) -> list[Hit]:
        rows = self.store.keyword_search(query, k, ranking=self.keyword_ranking)
        return [Hit(chunk, score, {"keyword": i}) for i, (chunk, score) in enumerate(rows, 1)]

    def reference(self, query: str) -> list[Hit]:
        chunks = [
            c for ref in find_references(query) for c in self.store.article_chunks(ref.doc_id, ref.article)
        ]
        return [Hit(chunk, 1.0, {"reference": i}) for i, chunk in enumerate(chunks, 1)]

    def hybrid(self, query: str, k: int) -> list[Hit]:
        legs = {
            "vector": self.vector(query, self.candidates),
            "keyword": self.keyword(query, self.candidates),
        }
        if self.use_references:
            legs["reference"] = self.reference(query)
        by_id: dict[str, Hit] = {}
        for leg, hits in legs.items():
            for hit in hits:
                merged = by_id.setdefault(hit.chunk.chunk_id, Hit(hit.chunk, 0.0))
                merged.ranks[leg] = hit.ranks[leg]
                if hit.similarity is not None:
                    merged.similarity = hit.similarity
        fused = reciprocal_rank_fusion(
            {leg: [h.chunk.chunk_id for h in hits] for leg, hits in legs.items()},
            k=self.rrf_k,
            weights=self.weights,
        )
        out = []
        for chunk_id, score in fused[:k]:
            hit = by_id[chunk_id]
            hit.score = score
            out.append(hit)
        return out

    def search(self, query: str, k: int = 6, mode: Mode = "hybrid") -> list[Hit]:
        if mode == "vector":
            return self.vector(query, k)
        if mode == "keyword":
            return self.keyword(query, k)
        return self.hybrid(query, k)


def article_keys(chunks: Sequence[Chunk]) -> list[str]:
    """Distinct article keys in rank order (several chunks can come from one article)."""
    seen: list[str] = []
    for c in chunks:
        if c.article_key not in seen:
            seen.append(c.article_key)
    return seen
