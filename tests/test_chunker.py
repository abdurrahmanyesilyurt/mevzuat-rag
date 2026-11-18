from pathlib import Path

import pytest

from mevzuat_rag.chunker import chunk_document, parse_articles, split_paragraphs
from mevzuat_rag.corpus import load_documents
from mevzuat_rag.models import Document, merge_article

DATA = Path(__file__).resolve().parents[1] / "data"

SAMPLE = """ÖRNEK KANUNU

Kanun Numarası : 9999

BİRİNCİ BÖLÜM

Amaç ve Tanımlar

Amaç

MADDE 1 – (1) Bu Kanunun amacı örnek vermektir.[1]

(2) İkinci fıkra burada.

Tanımlar

MADDE 2 – (Değişik: 1/1/2020-1234/1 md.)

(1) Bu Kanunda geçen;

a) Bakanlık: Örnek Bakanlığını,

b) İşveren: Örnek işvereni,

ifade eder.

İKİNCİ BÖLÜM

Yükümlülükler

Eski usul madde:

Madde 3 - Birinci paragraf eski usulde numarasızdır.

İkinci paragraf da numarasızdır.

a) bent bir

GEÇİCİ MADDE 1 – (1) Geçiş hükmü.

[1] 1/1/2021 tarihli değişiklik notu.
"""


def make_doc(text: str = SAMPLE) -> Document:
    return Document("9999", "Örnek Kanunu", "Kanun", "https://example.test/9999", text)


def test_articles_keep_titles_sections_and_keys():
    arts = parse_articles(SAMPLE)
    assert [a.key for a in arts] == ["1", "2", "3", "gecici-1"]
    assert [a.title for a in arts] == ["Amaç", "Tanımlar", "Eski usul madde", ""]
    assert arts[0].section == "BİRİNCİ BÖLÜM – Amaç ve Tanımlar"
    assert arts[2].section == "İKİNCİ BÖLÜM – Yükümlülükler"


def test_footnotes_are_dropped():
    arts = parse_articles(SAMPLE)
    text = "\n".join(line for a in arts for line in a.lines)
    assert "[1]" not in text
    assert "değişiklik notu" not in text


def test_numbered_fikras_and_bentler():
    arts = {a.key: a for a in parse_articles(SAMPLE)}
    paragraphs = split_paragraphs(arts["2"].lines)
    assert [p.number for p in paragraphs] == [1]
    assert paragraphs[0].text.startswith("(Değişik: 1/1/2020-1234/1 md.) (1) Bu Kanunda geçen;")
    assert "b) İşveren" in paragraphs[0].text


def test_unnumbered_fikras_count_lines_and_keep_bentler_attached():
    arts = {a.key: a for a in parse_articles(SAMPLE)}
    paragraphs = split_paragraphs(arts["3"].lines)
    assert [p.number for p in paragraphs] == [1, 2]
    assert paragraphs[1].text.endswith("a) bent bir")


def test_chunks_never_cross_articles_and_cite_fikras():
    chunks = chunk_document(make_doc())
    assert [c.chunk_id for c in chunks] == ["9999:1:1-2", "9999:2:1", "9999:3:1-2", "9999:gecici-1:1"]
    assert chunks[0].cite() == "9999 sayılı Kanun md. 1/1-2"
    assert chunks[3].cite() == "9999 sayılı Kanun geçici md. 1/1"
    assert chunks[0].heading == "9999 sayılı Örnek Kanunu › BİRİNCİ BÖLÜM – Amaç ve Tanımlar › Madde 1 – Amaç"


def test_long_fikra_is_split_and_parts_repeat_the_lead_in():
    bentler = "\n".join(f"{chr(97 + i)}) " + "uzun bent metni " * 12 for i in range(10))
    text = f"Madde 1 – (1) Aşağıdaki işler yasaktır:\n{bentler}\n"
    chunks = chunk_document(make_doc(text), max_chars=400)
    assert len(chunks) > 1
    assert {c.paragraphs[0].number for c in chunks} == {1}
    assert all(c.body.startswith("(1) Aşağıdaki işler yasaktır:") for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.fixture(scope="module")
def corpus():
    return {d.doc_id: chunk_document(d) for d in load_documents(DATA)}


def test_real_corpus_parses_every_document(corpus):
    assert set(corpus) == {"6331", "4857", "6698", "2872", "16925"}
    all_ids = [c.chunk_id for chunks in corpus.values() for c in chunks]
    assert len(all_ids) == len(set(all_ids))
    assert len(all_ids) > 400


def test_real_corpus_known_articles(corpus):
    by_article = {c.article_key: c for chunks in corpus.values() for c in chunks}
    assert by_article["6331:10"].article_title == "Risk değerlendirmesi, kontrol, ölçüm ve araştırma"
    assert by_article["6698:11"].article_title == "İlgili kişinin hakları"
    assert by_article["4857:53"].article_title == "Yıllık ücretli izin hakkı ve izin süreleri"
    assert "6331:gecici-4" in by_article


def test_merge_article_rebuilds_split_fikras_exactly(corpus):
    chunks = [c for c in corpus["6331"] if c.article == "6"]
    assert any(c.part > 1 for c in chunks), "6331 md. 6/1 is long enough to be split"
    merged = merge_article(chunks)
    first = merged[0].text
    assert first.startswith("(1) Mesleki risklerin önlenmesi")
    assert "\nç) " in first and "\nd) " in first  # bentler from the later parts are kept
    assert first.count("(1) Mesleki risklerin önlenmesi") == 1  # the repeated lead-in is dropped
    source = next(d for d in load_documents(DATA) if d.doc_id == "6331").text
    for line in first.split("\n"):
        assert line in source.replace("\n\n", "\n")


def test_real_corpus_chunk_sizes(corpus):
    sizes = [len(c.body) for chunks in corpus.values() for c in chunks]
    assert max(sizes) <= 1400 + 310  # max_chars plus the repeated lead-in of a split fıkra
