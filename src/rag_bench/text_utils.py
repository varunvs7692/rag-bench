"""Shared text tokenization helper preserving identifiers and acronyms."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./-]+")


def tokenize(text: str) -> list[str]:
    """Normalize text preserving technical identifiers, flags, and underscores."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".-/")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if "_" in cleaned:
            tokens.extend(part for part in cleaned.split("_") if len(part) >= 2)
    return tokens
