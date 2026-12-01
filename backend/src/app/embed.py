"""Dense (BERT-family sentence embeddings) + sparse (BM25 term weights; IDF applied by Qdrant)."""

from __future__ import annotations

import math
import os
import re
import threading
import zlib
from collections import Counter

from .model_registry import EMBED

EMBED_MODEL, EMBED_REVISION = EMBED
QUERY_PREFIX = os.environ.get("EMBED_QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were with".split())
K1, B = 1.2, 0.75

_model = None
_lock = threading.Lock()


def dense_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
        return _model


def embed_docs(texts: list[str]) -> list[list[float]]:
    return dense_model().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_query(text: str) -> list[float]:
    return dense_model().encode([QUERY_PREFIX + text], normalize_embeddings=True)[0].tolist()


def dim() -> int:
    return dense_model().get_sentence_embedding_dimension()


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOP:
            continue
        out.append(t)
        if "-" in t or "_" in t or "." in t:  # SVC-026 -> also 'svc', '026' for partial matches
            out.extend(p for p in re.split(r"[-_.]", t) if p and p not in STOP)
    return out


def _idx(tok: str) -> int:
    return zlib.crc32(tok.encode()) & 0x7FFFFFFF


def sparse_docs(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    toks = [tokens(t) for t in texts]
    avgdl = sum(map(len, toks)) / max(1, len(toks))
    out = []
    for tt in toks:
        tf = Counter(tt)
        dl = len(tt)
        merged: dict[int, float] = {}
        for t, f in tf.items():
            merged[_idx(t)] = merged.get(_idx(t), 0) + f * (K1 + 1) / (f + K1 * (1 - B + B * dl / max(avgdl, 1)))
        out.append((list(merged), list(merged.values())))
    return out


def sparse_query(text: str) -> tuple[list[int], list[float]]:
    idx = sorted({_idx(t) for t in tokens(text)})
    return idx, [1.0] * len(idx)


def recency_decay(age_days: float, half_life_days: float) -> float:
    return math.pow(0.5, max(age_days, 0) / half_life_days)
