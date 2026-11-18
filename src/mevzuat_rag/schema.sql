CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       text PRIMARY KEY,
    title        text NOT NULL,
    kind         text NOT NULL,
    source_url   text NOT NULL,
    content_hash text NOT NULL,
    indexed_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      text PRIMARY KEY,
    doc_id        text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    article       text NOT NULL,
    article_title text NOT NULL,
    section       text NOT NULL,
    part          integer NOT NULL,
    paragraphs    jsonb NOT NULL,          -- [{"number": 1, "text": "(1) ..."}]
    heading       text NOT NULL,
    body          text NOT NULL,
    search_text   text NOT NULL,           -- Turkish-lowercased heading + body
    content_hash  text NOT NULL,
    -- The heading (law, section, article title) weighs more than the body.
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('turkish', split_part(search_text, E'\n', 1)), 'A')
        || setweight(to_tsvector('turkish', search_text), 'B')
    ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

-- Document frequency per stemmed lexeme, refreshed after each ingest; gives BM25 its IDF.
CREATE TABLE IF NOT EXISTS lexeme_stats (
    word text PRIMARY KEY,
    ndoc integer NOT NULL
);

-- One row per (chunk, embedding model). The column has no fixed dimension, so several
-- models can live side by side; each model gets its own partial HNSW index with a cast
-- to its dimension (see Store.ensure_vector_index).
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id     text NOT NULL REFERENCES chunks (chunk_id) ON DELETE CASCADE,
    model        text NOT NULL,
    content_hash text NOT NULL,
    embedding    vector NOT NULL,
    PRIMARY KEY (chunk_id, model)
);
