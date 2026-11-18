"""PostgreSQL storage: documents, chunks (with a Turkish full-text index) and pgvector embeddings."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .models import Chunk, Document, Paragraph
from .text import tr_lower

_CHUNK_COLUMNS = """
    c.chunk_id, c.doc_id, c.article, c.article_title, c.section, c.part, c.paragraphs,
    d.title AS doc_title, d.kind AS doc_kind, d.source_url
"""


@dataclass
class IngestStats:
    documents: int = 0
    unchanged_documents: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    embedded: int = 0

    def __add__(self, other: IngestStats) -> IngestStats:
        return IngestStats(*(a + b for a, b in zip(vars(self).values(), vars(other).values(), strict=True)))


class Store:
    def __init__(self, dsn: str, max_connections: int = 4) -> None:
        self.dsn = dsn
        self.migrate()
        self.pool = ConnectionPool(
            dsn, min_size=1, max_size=max_connections, configure=register_vector, open=True
        )

    def close(self) -> None:
        self.pool.close()

    def migrate(self) -> None:
        schema = files("mevzuat_rag").joinpath("schema.sql").read_text(encoding="utf-8")
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(schema)

    # ------------------------------------------------------------------ indexing

    def upsert_document(self, doc: Document, chunks: Sequence[Chunk]) -> IngestStats:
        """Write one document's chunks, touching only what changed since the last run."""
        stats = IngestStats(documents=1)
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                "SELECT content_hash FROM documents WHERE doc_id = %s", (doc.doc_id,)
            ).fetchone()
            if row and row[0] == doc.content_hash:
                stats.unchanged_documents = 1
                stats.unchanged = conn.execute(
                    "SELECT count(*) FROM chunks WHERE doc_id = %s", (doc.doc_id,)
                ).fetchone()[0]
                return stats
            conn.execute(
                """
                INSERT INTO documents (doc_id, title, kind, source_url, content_hash)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET title = excluded.title, kind = excluded.kind,
                    source_url = excluded.source_url, content_hash = excluded.content_hash,
                    indexed_at = now()
                """,
                (doc.doc_id, doc.title, doc.kind, doc.source_url, doc.content_hash),
            )
            existing = dict(
                conn.execute(
                    "SELECT chunk_id, content_hash FROM chunks WHERE doc_id = %s", (doc.doc_id,)
                ).fetchall()
            )
            new_ids = {c.chunk_id for c in chunks}
            stale = [cid for cid in existing if cid not in new_ids]
            if stale:
                conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (stale,))
            stats.removed = len(stale)
            for c in chunks:
                old = existing.get(c.chunk_id)
                if old == c.content_hash:
                    stats.unchanged += 1
                    continue
                stats.added += old is None
                stats.updated += old is not None
                conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, article, article_title, section, part,
                                        paragraphs, heading, body, search_text, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        article = excluded.article, article_title = excluded.article_title,
                        section = excluded.section, part = excluded.part,
                        paragraphs = excluded.paragraphs, heading = excluded.heading,
                        body = excluded.body, search_text = excluded.search_text,
                        content_hash = excluded.content_hash
                    """,
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.article,
                        c.article_title,
                        c.section,
                        c.part,
                        json.dumps(
                            [{"number": p.number, "text": p.text} for p in c.paragraphs], ensure_ascii=False
                        ),
                        c.heading,
                        c.body,
                        tr_lower(f"{c.heading}\n{c.body}"),
                        c.content_hash,
                    ),
                )
        return stats

    def chunks_needing_embedding(self, model: str) -> list[tuple[str, str, str]]:
        """(chunk_id, text to embed, content_hash) for chunks with no or outdated vectors."""
        with self.pool.connection() as conn:
            return conn.execute(
                """
                SELECT c.chunk_id, c.heading || E'\n' || c.body, c.content_hash
                FROM chunks c
                LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id AND e.model = %s
                WHERE e.chunk_id IS NULL OR e.content_hash <> c.content_hash
                ORDER BY c.chunk_id
                """,
                (model,),
            ).fetchall()

    def save_embeddings(self, model: str, rows: Iterable[tuple[str, str, Sequence[float]]]) -> int:
        count = 0
        with self.pool.connection() as conn, conn.transaction():
            for chunk_id, content_hash, vector in rows:
                conn.execute(
                    """
                    INSERT INTO embeddings (chunk_id, model, content_hash, embedding)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (chunk_id, model) DO UPDATE
                        SET content_hash = excluded.content_hash, embedding = excluded.embedding
                    """,
                    (chunk_id, model, content_hash, np.asarray(vector, dtype=np.float32)),
                )
                count += 1
        return count

    def ensure_vector_index(self, model: str, dim: int) -> None:
        """A partial HNSW index per embedding model (the column itself has no fixed dimension)."""
        name = "embeddings_hnsw_" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")[:40]
        with self.pool.connection() as conn:
            conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {name} ON embeddings "
                    "USING hnsw ((embedding::vector({dim})) vector_cosine_ops) WHERE model = {model}"
                ).format(name=sql.Identifier(name), dim=sql.Literal(dim), model=sql.Literal(model))
            )

    # ------------------------------------------------------------------ search

    def vector_search(
        self, model: str, dim: int, query: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        # The model and dimension are inlined as literals so the planner can match the
        # partial expression index created in ensure_vector_index.
        query_sql = sql.SQL(
            """
            SELECT {cols}, 1 - (e.embedding::vector({dim}) <=> %(q)s::vector({dim})) AS score
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE e.model = {model}
            ORDER BY e.embedding::vector({dim}) <=> %(q)s::vector({dim})
            LIMIT %(k)s
            """
        ).format(cols=sql.SQL(_CHUNK_COLUMNS), dim=sql.Literal(dim), model=sql.Literal(model))
        with self.pool.connection() as conn:
            conn.execute("SET hnsw.ef_search = 100")
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(query_sql, {"q": np.asarray(query, dtype=np.float32), "k": k})
                .fetchall()
            )
        return [(_to_chunk(r), float(r["score"])) for r in rows]

    def refresh_lexeme_stats(self) -> None:
        """Document frequency per stemmed lexeme, for BM25's IDF (ts_rank has no IDF)."""
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("TRUNCATE lexeme_stats")
            conn.execute(
                "INSERT INTO lexeme_stats (word, ndoc) "
                "SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')"
            )

    def keyword_search(
        self, query: str, k: int, ranking: str = "bm25", k1: float = 1.2, b: float = 0.75
    ) -> list[tuple[Chunk, float]]:
        """Full-text search with PostgreSQL's Turkish snowball stemmer; query lexemes are OR-ed.

        ``ranking="bm25"`` scores matches with Okapi BM25 computed in SQL from the tsvector
        positions and the lexeme_stats document frequencies. ``ranking="ts_rank"`` uses
        PostgreSQL's built-in ts_rank_cd, which ignores how rare a word is: a question full
        of common words such as "işveren" and "işçi" then ranks generic chunks first.
        """
        lexemes = "SELECT DISTINCT lexeme FROM unnest(to_tsvector('turkish', %(text)s))"
        # Lexemes come from to_tsvector and are quoted with quote_literal before the cast,
        # so user input never reaches the tsquery parser directly.
        tsquery = f"(SELECT string_agg(quote_literal(lexeme), ' | ') FROM ({lexemes}) q)::tsquery"
        if ranking == "ts_rank":
            query_sql = f"""
                SELECT {_CHUNK_COLUMNS}, ts_rank_cd(c.tsv, {tsquery}, 32) AS score
                FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.tsv @@ {tsquery}
                ORDER BY score DESC, c.chunk_id
                LIMIT %(k)s
            """
        else:
            query_sql = f"""
                WITH q AS ({lexemes}),
                corpus AS (SELECT count(*)::float8 AS n, avg(length(tsv))::float8 AS avgdl FROM chunks),
                idf AS (
                    SELECT s.word, ln(1 + (corpus.n - s.ndoc + 0.5) / (s.ndoc + 0.5)) AS idf
                    FROM lexeme_stats s, corpus WHERE s.word IN (SELECT lexeme FROM q)
                ),
                scored AS (
                    SELECT c.chunk_id,
                           sum(idf.idf * cardinality(u.positions) * (%(k1)s + 1)
                               / (cardinality(u.positions)
                                  + %(k1)s * (1 - %(b)s + %(b)s * length(c.tsv) / corpus.avgdl))) AS score
                    FROM chunks c
                    CROSS JOIN corpus
                    CROSS JOIN LATERAL unnest(c.tsv) AS u(lexeme, positions, weights)
                    JOIN idf ON idf.word = u.lexeme
                    WHERE c.tsv @@ {tsquery}
                    GROUP BY c.chunk_id
                )
                SELECT {_CHUNK_COLUMNS}, scored.score
                FROM scored
                JOIN chunks c ON c.chunk_id = scored.chunk_id
                JOIN documents d ON d.doc_id = c.doc_id
                ORDER BY scored.score DESC, c.chunk_id
                LIMIT %(k)s
            """
        params = {"text": tr_lower(query), "k": k, "k1": k1, "b": b}
        with self.pool.connection() as conn:
            if not conn.execute(f"SELECT {tsquery} IS NOT NULL", params).fetchone()[0]:
                return []  # only stop words
            rows = conn.cursor(row_factory=dict_row).execute(query_sql, params).fetchall()
        return [(_to_chunk(r), float(r["score"])) for r in rows]

    def article_chunks(self, doc_id: str, article: str) -> list[Chunk]:
        with self.pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"""
                    SELECT {_CHUNK_COLUMNS} FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                    WHERE c.doc_id = %s AND c.article = %s ORDER BY c.chunk_id
                    """,
                    (doc_id, article),
                )
                .fetchall()
            )
        return [_to_chunk(r) for r in rows]

    def stats(self) -> dict[str, object]:
        with self.pool.connection() as conn:
            docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            models = dict(conn.execute("SELECT model, count(*) FROM embeddings GROUP BY model").fetchall())
        return {"documents": docs, "chunks": chunks, "embeddings": models}


def _to_chunk(row: dict) -> Chunk:
    paragraphs = row["paragraphs"]
    if isinstance(paragraphs, str):
        paragraphs = json.loads(paragraphs)
    return Chunk(
        doc_id=row["doc_id"],
        article=row["article"],
        article_title=row["article_title"],
        section=row["section"],
        doc_title=row["doc_title"],
        doc_kind=row["doc_kind"],
        source_url=row["source_url"],
        paragraphs=tuple(Paragraph(p["number"], p["text"]) for p in paragraphs),
        part=row["part"],
    )
