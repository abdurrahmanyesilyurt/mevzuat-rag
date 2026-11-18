from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """One piece of legislation as stored in data/raw."""

    doc_id: str  # "6331"
    title: str  # "İş Sağlığı ve Güvenliği Kanunu"
    kind: str  # "Kanun" | "Yönetmelik"
    source_url: str
    text: str

    @property
    def label(self) -> str:
        """Short form used in citations, e.g. "6331 sayılı Kanun"."""
        return f"{self.doc_id} sayılı {self.kind}"

    @property
    def content_hash(self) -> str:
        return sha256(self.text)


@dataclass(frozen=True)
class Paragraph:
    """A fıkra. Bentler (a), b), 1) ...) stay inside the fıkra they belong to."""

    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit: one or more consecutive fıkras of a single article.

    Chunks never cross article boundaries, so every hit can be cited as "md. 10/1-2".
    """

    doc_id: str
    article: str  # article key: "10", "ek-1", "gecici-4"
    article_title: str
    section: str  # "İKİNCİ BÖLÜM – İşverenin Yükümlülükleri" or ""
    doc_title: str
    doc_kind: str
    source_url: str
    paragraphs: tuple[Paragraph, ...]
    part: int = 1  # >1 when one long fıkra had to be split

    @property
    def chunk_id(self) -> str:
        first, last = self.paragraphs[0].number, self.paragraphs[-1].number
        span = f"{first}" if first == last else f"{first}-{last}"
        suffix = f"#{self.part}" if self.part > 1 else ""
        return f"{self.doc_id}:{self.article}:{span}{suffix}"

    @property
    def article_key(self) -> str:
        return f"{self.doc_id}:{self.article}"

    @property
    def article_label(self) -> str:
        if self.article.startswith("ek-"):
            return f"Ek Madde {self.article[3:]}"
        if self.article.startswith("gecici-"):
            return f"Geçici Madde {self.article[7:]}"
        return f"Madde {self.article}"

    @property
    def heading(self) -> str:
        """Context header prepended to the text before embedding and full-text indexing."""
        parts = [f"{self.doc_id} sayılı {self.doc_title}"]
        if self.section:
            parts.append(self.section)
        title = f" – {self.article_title}" if self.article_title else ""
        parts.append(f"{self.article_label}{title}")
        return " › ".join(parts)

    @property
    def body(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)

    @property
    def content_hash(self) -> str:
        return sha256(self.heading + "\n" + self.body)

    def cite(self, first: int | None = None, last: int | None = None) -> str:
        """Human citation, e.g. "6331 sayılı Kanun md. 10/1-2"."""
        first = first if first is not None else self.paragraphs[0].number
        last = last if last is not None else self.paragraphs[-1].number
        span = f"{first}" if first == last else f"{first}-{last}"
        article = self.article_label.replace("Madde ", "md. ").lower()
        return f"{self.doc_id} sayılı {self.doc_kind} {article}/{span}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # {"vector": 1, "keyword": 4}
    similarity: float | None = None  # cosine similarity when the vector leg found it


def merge_article(chunks: list[Chunk]) -> list[Paragraph]:
    """Rebuild an article's fıkras from its chunks.

    A long fıkra is stored as several parts, and every part after the first starts with a
    copy of the fıkra's lead-in line (see chunker._split_long). Drop that copy and join the
    parts, so the article reads exactly like the source.
    """
    merged: dict[int, str] = {}
    for chunk in sorted(chunks, key=lambda c: (c.paragraphs[0].number, c.part)):
        for p in chunk.paragraphs:
            if p.number not in merged:
                merged[p.number] = p.text
            elif chunk.part > 1 and "\n" in p.text:
                merged[p.number] += "\n" + p.text.split("\n", 1)[1]
    return [Paragraph(n, t) for n, t in sorted(merged.items())]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
