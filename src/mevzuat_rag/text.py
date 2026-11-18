"""Turkish-aware text helpers."""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)


def tr_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i rules.

    Python's str.lower() turns "I" into "i" and "İ" into "i̇" (i + combining dot),
    which breaks matching for words such as "IŞIK" or "İŞVEREN".
    """
    text = text.replace("I", "ı").replace("İ", "i")
    return unicodedata.normalize("NFC", text.lower())


def words(text: str) -> list[str]:
    """Lowercased word tokens (letters and digits only, so they are safe in a tsquery)."""
    return _WORD.findall(tr_lower(text))
