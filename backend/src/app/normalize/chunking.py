"""Sentence-window chunking for long texts (mainly policy clauses / free-text documents)."""

from __future__ import annotations

import re


def chunk(text: str, max_words: int = 220, overlap_words: int = 40) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sents = re.split(r"(?<=[.!?;])\s+", text)
    chunks, cur = [], []
    for s in sents:
        sw = s.split()
        if cur and len(cur) + len(sw) > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_words:] if overlap_words else []
        cur.extend(sw)
        while len(cur) > max_words:  # a single huge sentence
            chunks.append(" ".join(cur[:max_words]))
            cur = cur[max_words - overlap_words :]
    if cur:
        chunks.append(" ".join(cur))
    return chunks
