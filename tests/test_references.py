import pytest

from mevzuat_rag.references import Reference, find_references


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("6698 sayılı Kanunun 11. maddesine göre haklarım neler?", [Reference("6698", "11")]),
        ("4857 sayılı Kanunun 32 nci maddesi", [Reference("4857", "32")]),
        ("İş Kanunu md. 53 ne diyor?", [Reference("4857", "53")]),
        ("KVKK madde 12", [Reference("6698", "12")]),
        ("6331 sayılı kanunun geçici 4 üncü maddesi", [Reference("6331", "gecici-4")]),
        ("Çevre Kanunu'nun ek 1 inci maddesi", [Reference("2872", "ek-1")]),
    ],
)
def test_finds_law_and_article(question, expected):
    assert find_references(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Yıllık izin kaç gün?",
        "11. maddeye göre ne yapmalıyım?",  # article without a law is ambiguous
        "6331 ve 4857 sayılı kanunların 5. maddeleri",  # two laws: ambiguous
        "6331 sayılı Kanun neyi düzenler?",  # law without an article
    ],
)
def test_ignores_ambiguous_or_missing_references(question):
    assert find_references(question) == []
