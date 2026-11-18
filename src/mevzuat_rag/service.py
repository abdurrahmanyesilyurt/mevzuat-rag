"""Wires settings into a ready-to-use pipeline (shared by the API, the CLI and the evals)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .answer import Answer, Answerer
from .config import Settings
from .embeddings import Embedder, create_embedder
from .search import Mode, Retriever
from .store import Store


@dataclass
class Rag:
    settings: Settings
    store: Store
    embedder: Embedder
    retriever: Retriever
    answerer: Answerer | None

    def ask(self, question: str, k: int | None = None, mode: Mode = "hybrid") -> Answer:
        if self.answerer is None:
            raise RuntimeError("This pipeline was built without an answerer (search only).")
        hits = self.retriever.search(question, k or self.settings.top_k, mode)
        return self.answerer.answer(question, hits)

    def close(self) -> None:
        self.store.close()


def build_rag(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    claude: Any | None = None,
    with_answerer: bool = True,
) -> Rag:
    settings = settings or Settings()
    store = Store(settings.database_url)
    embedder = embedder or create_embedder(settings.embedding_model, settings.embedding_cache_dir)
    retriever = Retriever(store, embedder, candidates=settings.candidates)
    answerer = None
    if with_answerer:
        if claude is None:
            claude = _anthropic_client()
        if claude is not None:
            answerer = Answerer(
                claude, settings.answer_model, settings.answer_max_tokens, settings.answer_effort
            )
    return Rag(settings, store, embedder, retriever, answerer)


def _anthropic_client() -> Any:
    import anthropic

    # Credentials (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile)
    # are resolved by the SDK on the first request; a missing key surfaces there.
    return anthropic.Anthropic()
