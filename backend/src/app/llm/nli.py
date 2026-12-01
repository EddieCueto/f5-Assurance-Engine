"""Pairwise NLI with the already-baked DeBERTa zero-shot model: P(premise entails hypothesis)."""

from __future__ import annotations

import threading

_lock = threading.Lock()
_scorer = None


def _get():
    global _scorer
    with _lock:
        if _scorer is None:
            from ..intensity import model as im

            cur = im._scorer
            _scorer = cur if isinstance(cur, im.ZeroShotScorer) else im.ZeroShotScorer()
        return _scorer


def entailment(premises: list[str], hypotheses: list[str], batch_size: int = 16) -> list[float]:
    import torch

    s = _get()
    out: list[float] = []
    with torch.inference_mode():
        for i in range(0, len(premises), batch_size):
            enc = s.tok(
                premises[i : i + batch_size],
                hypotheses[i : i + batch_size],
                truncation="only_first",
                max_length=320,
                padding=True,
                return_tensors="pt",
            )
            out.extend(s.model(**enc).logits.softmax(-1)[:, s.entail].tolist())
    return out
