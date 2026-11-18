"""HTTP API: /search (free, local) and /ask (retrieval + Claude with citations)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import anthropic
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .answer import ClaudeNotConfigured
from .models import merge_article
from .service import Rag, build_rag


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=6, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"


def create_app(factory: Callable[[], Rag] = build_rag) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = factory()
        yield
        app.state.rag.close()

    app = FastAPI(
        title="mevzuat-rag",
        summary="Citation-first question answering over Turkish legislation",
        lifespan=lifespan,
    )

    def rag(request: Request) -> Rag:
        return request.app.state.rag

    @app.get("/health")
    def health(request: Request) -> dict:
        r = rag(request)
        return {
            "status": "ok",
            "embedding_model": r.embedder.name,
            "answer_model": r.answerer.model if r.answerer else None,
            **r.store.stats(),
        }

    @app.get("/search")
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=2, max_length=1000)],
        k: Annotated[int, Query(ge=1, le=50)] = 6,
        mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
    ) -> dict:
        hits = rag(request).retriever.search(q, k, mode)
        return {
            "query": q,
            "mode": mode,
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "citation": h.chunk.cite(),
                    "heading": h.chunk.heading,
                    "text": h.chunk.body,
                    "score": round(h.score, 4),
                    "similarity": None if h.similarity is None else round(h.similarity, 4),
                    "ranks": h.ranks,
                    "url": h.chunk.source_url,
                }
                for h in hits
            ],
        }

    @app.get("/articles/{doc_id}/{article}")
    def article(request: Request, doc_id: str, article: str) -> dict:
        """Full text of one article (all its chunks), e.g. /articles/6331/10 or /articles/4857/ek-2."""
        chunks = rag(request).store.article_chunks(doc_id, article)
        if not chunks:
            raise HTTPException(404, f"No article {article} in {doc_id}.")
        first = chunks[0]
        paragraphs = merge_article(chunks)
        return {
            "doc_id": doc_id,
            "article": article,
            "key": first.article_key,
            "law": f"{doc_id} sayılı {first.doc_title}",
            "title": first.article_title,
            "heading": first.heading,
            "citation": first.cite(paragraphs[0].number, paragraphs[-1].number),
            "paragraphs": [{"number": p.number, "text": p.text} for p in paragraphs],
            "text": "\n".join(p.text for p in paragraphs),
            "url": first.source_url,
        }

    @app.post("/ask")
    def ask(request: Request, body: AskRequest) -> dict:
        r = rag(request)
        if r.answerer is None:
            raise HTTPException(503, "Answers are disabled; /search still works.")
        try:
            return r.ask(body.question, body.k, body.mode).to_dict()
        except ClaudeNotConfigured as exc:
            raise HTTPException(503, str(exc)) from exc
        except anthropic.AuthenticationError as exc:
            raise HTTPException(
                503, "Claude credentials are missing or invalid (ANTHROPIC_API_KEY)."
            ) from exc
        except anthropic.RateLimitError as exc:
            raise HTTPException(429, "Claude rate limit reached, retry later.") from exc
        except anthropic.APIStatusError as exc:
            raise HTTPException(502, f"Claude API error {exc.status_code}.") from exc
        except anthropic.APIConnectionError as exc:
            raise HTTPException(502, "Could not reach the Claude API.") from exc
        except anthropic.AnthropicError as exc:
            raise HTTPException(503, "Claude is not configured (set ANTHROPIC_API_KEY).") from exc

    return app


app = create_app()
