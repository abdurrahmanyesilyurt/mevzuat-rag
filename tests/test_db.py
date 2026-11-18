"""Integration tests against a real PostgreSQL + pgvector (Testcontainers, or DATABASE_URL in CI)."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from mevzuat_rag.answer import Answerer
from mevzuat_rag.api import create_app
from mevzuat_rag.config import Settings
from mevzuat_rag.embeddings import HashingEmbedder
from mevzuat_rag.indexer import ingest
from mevzuat_rag.search import Retriever
from mevzuat_rag.service import Rag
from mevzuat_rag.store import Store

pytestmark = pytest.mark.db
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def store(clean_db):
    s = Store(clean_db)
    yield s
    s.close()


@pytest.fixture
def small_data(tmp_path):
    """A copy of two documents so tests can edit files without touching data/."""
    (tmp_path / "raw").mkdir()
    sources = [
        s
        for s in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
        if s["doc_id"] in ("6331", "16925")
    ]
    for s in sources:
        shutil.copy(DATA / "raw" / s["file"], tmp_path / "raw" / s["file"])
    (tmp_path / "sources.json").write_text(json.dumps(sources, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_ingest_is_incremental(store, small_data):
    embedder = HashingEmbedder(128)
    first = ingest(store, embedder, small_data)
    assert first.added > 50 and first.embedded == first.added

    again = ingest(store, embedder, small_data)
    assert again.unchanged_documents == 2 and again.embedded == 0

    path = small_data / "raw" / "16925-isg-risk-degerlendirmesi-yonetmeligi.txt"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            "risk değerlendirmesinin usul ve esaslarını", "risk değerlendirmesinin USUL ve esaslarını"
        ),
        encoding="utf-8",
    )
    edited = ingest(store, embedder, small_data)
    assert edited.unchanged_documents == 1
    assert (edited.updated, edited.added, edited.removed, edited.embedded) == (1, 0, 0, 1)


def test_turkish_full_text_search_matches_inflected_forms(store, small_data):
    ingest(store, HashingEmbedder(128), small_data)
    retriever = Retriever(store, HashingEmbedder(128))
    # "çalışanlarına" (query) vs "çalışanların" / "çalışan" (text): the Turkish stemmer joins them
    hits = retriever.keyword("acil durum planlarını kim hazırlar", 5)
    assert hits, "keyword search returned nothing"
    assert any(h.chunk.article_key == "6331:11" for h in hits)


def test_bm25_and_ts_rank_both_work_and_stop_words_return_nothing(store, small_data):
    ingest(store, HashingEmbedder(128), small_data)
    for ranking in ("bm25", "ts_rank"):
        rows = store.keyword_search("işyerinde acil durum planı", 5, ranking=ranking)
        assert rows and all(score > 0 for _, score in rows)
    assert store.keyword_search("ve ile bu", 5) == []
    assert (
        store.keyword_search("'; DROP TABLE chunks; --", 5) == []
    )  # input never reaches SQL or tsquery syntax


def test_explicit_reference_puts_the_named_article_first(store, small_data):
    embedder = HashingEmbedder(128)
    ingest(store, embedder, small_data)
    hits = Retriever(store, embedder).hybrid("6331 sayılı Kanunun 11. maddesi ne der?", 5)
    assert hits[0].chunk.article_key == "6331:11"
    assert "reference" in hits[0].ranks


def test_hybrid_merges_ranks_from_both_legs(store, small_data):
    embedder = HashingEmbedder(128)
    ingest(store, embedder, small_data)
    retriever = Retriever(store, embedder, candidates=20)
    hits = retriever.hybrid("risk değerlendirmesi ekibi kimlerden oluşur", 5)
    assert len(hits) == 5
    assert all(h.ranks for h in hits)
    assert any(len(h.ranks) == 2 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_api_search_and_ask(clean_db, small_data):
    embedder = HashingEmbedder(128)
    store = Store(clean_db)
    ingest(store, embedder, small_data)
    store.close()

    reply = NS(
        content=[
            NS(
                type="text",
                text="Ekip işverenden ve uzmanlardan oluşur.",
                citations=[
                    NS(
                        type="search_result_location",
                        search_result_index=0,
                        start_block_index=0,
                        end_block_index=1,
                        cited_text="(1) ...",
                        source="s",
                        title="t",
                    )
                ],
            )
        ],
        model="claude-opus-5-5",
        stop_reason="end_turn",
        usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )
    fake = NS(beta=NS(messages=NS(create=lambda **_: reply)))

    def factory():
        settings = Settings(database_url=clean_db, embedding_model="hashing-128")
        s = Store(clean_db)
        return Rag(settings, s, embedder, Retriever(s, embedder), Answerer(fake, "claude-opus-5-5"))

    with TestClient(create_app(factory)) as client:
        health = client.get("/health").json()
        assert health["chunks"] > 50 and health["embedding_model"] == "hashing-128"

        found = client.get("/search", params={"q": "risk değerlendirmesi ekibi", "k": 3}).json()
        assert len(found["hits"]) == 3
        assert found["hits"][0]["citation"].startswith(("6331 sayılı", "16925 sayılı"))

        answer = client.post(
            "/ask", json={"question": "Risk değerlendirmesi ekibinde kimler bulunur?"}
        ).json()
        assert answer["grounded"] is True
        assert answer["text"].endswith("[1]")
        assert answer["citations"][0]["label"].endswith("/1")

        assert client.post("/ask", json={"question": "x"}).status_code == 422

        art = client.get("/articles/6331/10").json()
        assert art["key"] == "6331:10"
        assert art["title"] == "Risk değerlendirmesi, kontrol, ölçüm ve araştırma"
        assert [p["number"] for p in art["paragraphs"]][:2] == [1, 2]
        assert "risk değerlendirmesi yapmak veya yaptırmakla yükümlüdür" in art["text"]
        assert client.get("/articles/6331/999").status_code == 404
