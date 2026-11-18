"""Ingestion pipeline: load -> chunk -> upsert changed chunks -> embed only what changed."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from .chunker import chunk_document
from .corpus import load_documents
from .embeddings import Embedder
from .store import IngestStats, Store

log = logging.getLogger(__name__)


def ingest(
    store: Store,
    embedder: Embedder,
    data_dir: Path,
    max_chars: int = 1400,
    batch_size: int = 32,
    progress: Callable[[int, int], None] | None = None,
) -> IngestStats:
    total = IngestStats()
    for doc in load_documents(data_dir):
        stats = store.upsert_document(doc, chunk_document(doc, max_chars=max_chars))
        log.info("%s: %s", doc.doc_id, stats)
        total += stats

    pending = store.chunks_needing_embedding(embedder.name)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        vectors = embedder.embed_passages([text for _, text, _ in batch])
        total.embedded += store.save_embeddings(
            embedder.name, ((cid, h, v) for (cid, _, h), v in zip(batch, vectors, strict=True))
        )
        if progress:
            progress(min(start + batch_size, len(pending)), len(pending))
    store.ensure_vector_index(embedder.name, embedder.dim)
    store.refresh_lexeme_stats()
    return total
