from __future__ import annotations

import os
from collections.abc import Iterator

import psycopg
import pytest

PGVECTOR_IMAGE = "pgvector/pgvector:pg18"


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """DATABASE_URL if set (CI service container), otherwise a throwaway Testcontainers database."""
    if url := os.environ.get("DATABASE_URL"):
        yield url
        return
    try:
        from testcontainers.community.postgres import PostgresContainer

        container = PostgresContainer(PGVECTOR_IMAGE, driver=None)
        container.start()
    except Exception as exc:  # Docker not available
        pytest.skip(f"PostgreSQL with pgvector is not available: {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture
def clean_db(database_url: str) -> str:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS embeddings, chunks, documents, lexeme_stats CASCADE")
    return database_url
