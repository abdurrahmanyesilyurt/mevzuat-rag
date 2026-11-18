"""Explicit legal references in a question: "6698 sayılı Kanunun 11. maddesi", "İş Kanunu md. 53".

Neither embeddings nor full-text search are good at "article 11 of law 6698": the
article number is a weak token in both. When a question names a law and an article,
the retriever fetches that article directly as its own ranked list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import tr_lower

LAW_ALIASES: dict[str, tuple[str, ...]] = {
    "6331": ("iş sağlığı ve güvenliği kanunu", "isg kanunu"),
    "4857": ("iş kanunu",),
    "6698": ("kişisel verilerin korunması kanunu", "kvkk", "kvk kanunu"),
    "2872": ("çevre kanunu",),
    "16925": ("risk değerlendirmesi yönetmeliği",),
}

_LAW_NUMBER = re.compile(r"\b(\d{4,5})\b")  # a known law number anywhere ("6331 ve 4857 sayılı")
_SUFFIX = r"(?:\s*['’]?\s*(?:\.|inci|ıncı|üncü|uncu|nci|ncı|ncü|ncu))?"
_ARTICLE = re.compile(
    rf"(?:\b(?P<kind>geçici|ek)\s+)?(?:(?P<num>\d+){_SUFFIX}\s*madde|madde\s*(?P<num2>\d+)|\bmd\.?\s*(?P<num3>\d+))"
)


@dataclass(frozen=True)
class Reference:
    doc_id: str
    article: str  # article key as stored: "11", "ek-1", "gecici-4"


def find_references(question: str, known_docs: set[str] | None = None) -> list[Reference]:
    text = tr_lower(question)
    known = known_docs or set(LAW_ALIASES)
    laws = [m.group(1) for m in _LAW_NUMBER.finditer(text) if m.group(1) in known]
    laws += [doc for doc, names in LAW_ALIASES.items() if doc in known and any(n in text for n in names)]
    laws = list(dict.fromkeys(laws))
    if len(laws) != 1:
        return []  # no law, or several: an article number alone would be ambiguous
    refs = []
    for m in _ARTICLE.finditer(text):
        num = m["num"] or m["num2"] or m["num3"]
        if num == laws[0]:
            continue  # "6331 sayılı" is the law number, not an article
        prefix = {"geçici": "gecici-", "ek": "ek-"}.get(m["kind"] or "", "")
        refs.append(Reference(laws[0], f"{prefix}{num}"))
    return list(dict.fromkeys(refs))
