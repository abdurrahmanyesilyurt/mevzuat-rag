"""Load the legislation listed in data/sources.json."""

from __future__ import annotations

import json
from pathlib import Path

from .models import Document


def load_documents(data_dir: Path) -> list[Document]:
    sources = json.loads((data_dir / "sources.json").read_text(encoding="utf-8"))
    docs = []
    for src in sources:
        text = (data_dir / "raw" / src["file"]).read_text(encoding="utf-8")
        docs.append(
            Document(
                doc_id=src["doc_id"],
                title=src["title"],
                kind=src["kind"],
                source_url=src["url"],
                text=text,
            )
        )
    return docs
