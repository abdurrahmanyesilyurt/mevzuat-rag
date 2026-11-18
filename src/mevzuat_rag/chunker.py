"""Law-aware chunking for Turkish legislation.

Generic splitters cut text every N characters, so a chunk can start in the middle of
one article and end in the next one, and the answer can no longer cite "md. 10/2".
This chunker follows the structure of the text instead:

    BÖLÜM (section)  ->  MADDE (article, with its title)  ->  fıkra (paragraph)  ->  bent

* A chunk never crosses an article boundary.
* Consecutive fıkras of one article are packed together up to ``max_chars``.
* A fıkra longer than ``max_chars`` is split on bent/sentence boundaries, and every
  later part repeats the fıkra's lead-in sentence so a list item keeps its context.
* Footnote markers ("[16]") and the footnote block at the end of the file are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from .models import Chunk, Document, Paragraph

ARTICLE = re.compile(
    r"^(?P<prefix>EK|GEÇİCİ|Ek|Geçici)?\s*(?:MADDE|Madde)\s+(?P<num>\d+(?:/[A-Za-zÇĞİÖŞÜ])?)\s*[–-]\s*(?P<rest>.*)$"
)
SECTION = re.compile(r"^[A-ZÇĞİÖŞÜ]+(?:\s+[A-ZÇĞİÖŞÜ]+)*\s+(?:BÖLÜM|KISIM)$")
FOOTNOTE_LINE = re.compile(r"^\[\d+\]\s")
FOOTNOTE_MARK = re.compile(r"\[\d+\]")
NUMBERED_FIKRA = re.compile(r"^\((\d+)\)\s")
BENT = re.compile(r"^(?:[a-zçğıöşü]{1,2}|\d{1,2})\)\s")
# A first line that holds nothing but amendment notes, e.g. "(Değişik: 26/4/2006-5491/1 md.)"
ONLY_NOTES = re.compile(r"^(?:\((?:[^()]|\([^()]*\))*\)\s*)+$")
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


@dataclass
class _Article:
    key: str
    title: str
    section: str
    lines: list[str] = field(default_factory=list)


def _article_key(prefix: str | None, num: str) -> str:
    num = num.lower()
    if not prefix:
        return num
    return ("ek-" if prefix.lower() == "ek" else "gecici-") + num


def _looks_like_title(line: str) -> bool:
    return (
        0 < len(line) <= 120
        and not line.endswith((".", ";", ","))
        and not line.startswith("(")
        and not BENT.match(line)
        and not ARTICLE.match(line)
    )


def parse_articles(text: str) -> list[_Article]:
    """Split a law's text into articles with their title and section."""
    articles: list[_Article] = []
    section = ""
    pending: list[str] = []  # lines seen after the last article (title candidates)
    lines = [ln.strip() for ln in text.splitlines()]
    i = 0
    while i < len(lines):
        line = FOOTNOTE_MARK.sub("", lines[i]).strip()
        i += 1
        if not line:
            continue
        if FOOTNOTE_LINE.match(lines[i - 1]):
            break  # footnote block at the end of the file
        if SECTION.match(line):
            title = ""
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and not ARTICLE.match(lines[i].strip()):
                title = FOOTNOTE_MARK.sub("", lines[i]).strip()
                i += 1
            section = f"{line} – {title}" if title else line
            pending = []
            continue
        m = ARTICLE.match(line)
        if m:
            # The article title is the short line right before "MADDE N –". It was
            # appended to the previous article (or to `pending`), so take it back.
            owner = articles[-1].lines if articles and not pending else pending
            title = ""
            if owner and _looks_like_title(owner[-1]):
                title = owner.pop().rstrip(":").strip()
            articles.append(_Article(_article_key(m["prefix"], m["num"]), title, section))
            pending = []
            if m["rest"]:
                articles[-1].lines.append(m["rest"].strip())
            continue
        if articles and not pending:
            articles[-1].lines.append(line)
        else:
            pending.append(line)
    return articles


def split_paragraphs(lines: list[str]) -> list[Paragraph]:
    """Group an article's lines into fıkras (numbered "(1)" style or one fıkra per line)."""
    if not lines:
        return []
    preamble = ""
    if ONLY_NOTES.match(lines[0]) and len(lines) > 1:
        preamble, lines = lines[0], lines[1:]
    numbered = any(NUMBERED_FIKRA.match(ln) for ln in lines)
    groups: list[list[str]] = []
    for ln in lines:
        starts_new = bool(NUMBERED_FIKRA.match(ln)) if numbered else not BENT.match(ln)
        if starts_new or not groups:
            groups.append([ln])
        else:
            groups[-1].append(ln)
    paragraphs = []
    for idx, group in enumerate(groups, start=1):
        m = NUMBERED_FIKRA.match(group[0]) if numbered else None
        number = int(m.group(1)) if m else idx
        text = "\n".join(group)
        if idx == 1 and preamble:
            text = f"{preamble} {text}"
        paragraphs.append(Paragraph(number, text))
    return paragraphs


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split one long fıkra on line (bent) boundaries, then on sentence boundaries."""
    units: list[str] = []
    for ln in text.split("\n"):
        if len(ln) <= max_chars:
            units.append(ln)
        else:
            units.extend(s for s in SENTENCE_END.split(ln) if s)
    lead = units[0][:300] + (" […]" if len(units[0]) > 300 else "")
    parts: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 1 + len(unit) > max_chars:
            parts.append(current)
            current = f"{lead}\n{unit}"
        else:
            current = f"{current}\n{unit}" if current else unit
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: Document, max_chars: int = 1400) -> list[Chunk]:
    chunks: list[Chunk] = []
    for art in parse_articles(doc.text):
        paragraphs = split_paragraphs(art.lines)
        for group in _pack(paragraphs, max_chars):
            base = {
                "doc_id": doc.doc_id,
                "article": art.key,
                "article_title": art.title,
                "section": art.section,
                "doc_title": doc.title,
                "doc_kind": doc.kind,
                "source_url": doc.source_url,
            }
            if len(group) == 1 and len(group[0].text) > max_chars:
                for part, text in enumerate(_split_long(group[0].text, max_chars), start=1):
                    chunks.append(Chunk(**base, paragraphs=(Paragraph(group[0].number, text),), part=part))
            else:
                chunks.append(Chunk(**base, paragraphs=tuple(group)))
    return _dedupe_ids(chunks)


def _pack(paragraphs: list[Paragraph], max_chars: int) -> Iterator[list[Paragraph]]:
    group: list[Paragraph] = []
    size = 0
    for p in paragraphs:
        if group and size + len(p.text) > max_chars:
            yield group
            group, size = [], 0
        group.append(p)
        size += len(p.text) + 1
    if group:
        yield group


def _dedupe_ids(chunks: list[Chunk]) -> list[Chunk]:
    """Article keys can repeat in rare cases (e.g. two "Madde 6" lines); keep ids unique."""
    seen: dict[str, int] = {}
    out = []
    for c in chunks:
        n = seen.get(c.chunk_id, 0)
        seen[c.chunk_id] = n + 1
        if n:
            c = Chunk(**{**c.__dict__, "part": c.part + 100 * n})
        out.append(c)
    return out
