"""Hybrid intensity = model_weight * model score + rules_weight * declarative rules (+ DQ boost).

Model score = the RF + neural ensemble (ensemble.py) when enabled: mean of both when they agree within
ENSEMBLE_THRESHOLD points, otherwise the higher one and the document is flagged `needs_review`.
With the ensemble off it is the raw neural score, as before.
"""

from __future__ import annotations

import os

from ..schema import Record
from ..state import get_state
from . import ensemble
from .rules import score_rules

USE_MODEL = os.environ.get("INTENSITY_MODEL", "on").lower() not in ("off", "0", "false")
# Off by default: every evaluation recomputes model scores (no results carried over between runs).
USE_CACHE = os.environ.get("INTENSITY_CACHE", "off").lower() in ("on", "1", "true")


def neural_scores(texts: list[str], hashes: list[str], log=print) -> tuple[list[float] | None, str | None]:
    if not (USE_MODEL and texts):
        return None, None
    from .model import get_scorer

    scorer = get_scorer()
    st = get_state()
    cached = st.cached_scores(list(set(hashes)), scorer.name) if USE_CACHE else {}
    todo = sorted({h: t for h, t in zip(hashes, texts) if h not in cached}.items())
    if todo:
        log(f"intensity model scoring {len(todo)} texts ({len(cached)} cached) with {scorer.name}")
        new = scorer.score([t for _, t in todo])
        fresh = {h: float(s) for (h, _), s in zip(todo, new)}
        if USE_CACHE:
            st.cache_scores(fresh, scorer.name)
        cached.update(fresh)
    return [cached[h] for h in hashes], scorer.name


def human_labels() -> dict[str, float]:
    return {fb["doc_id"]: float(fb["label"]) for fb in get_state().feedback()}


def ensemble_labels(docs: list, rule_scores: list[float], human: dict[str, float]) -> tuple[list[float], list[float]]:
    """Training target shared by RF and the NN calibration: rule score, overridden by human labels."""
    labels, weights = [], []
    for d, r in zip(docs, rule_scores):
        if d.id in human:
            labels.append(human[d.id])
            weights.append(ensemble.HUMAN_WEIGHT)
        else:
            labels.append(r)
            weights.append(1.0)
    return labels, weights


def score_records(recs: list[Record], docs: list, icfgs: list[dict], log=print, refit: bool = True) -> list[dict]:
    """`refit=True` on a full evaluation of the dataset (out-of-fold fit); uploads use the last fit."""
    rules = [score_rules(rec, icfg) for rec, icfg in zip(recs, icfgs)]
    nn, model_name = neural_scores([d.text for d in docs], [d.text_hash for d in docs], log=log)

    human = human_labels()
    ens = None
    if ensemble.ENABLED and docs:
        if refit:
            labels, weights = ensemble_labels(docs, [r for r, _ in rules], human)
            ens = ensemble.fit_and_score(docs, labels, weights, nn, [rec.source_ref for rec in recs], log=log)
        else:
            ens = ensemble.score(docs, nn)

    out = []
    for i, (rec, icfg) in enumerate(zip(recs, icfgs)):
        r, matched = rules[i]
        m = nn[i] if nn is not None else None
        e = ens[i] if ens is not None else None
        if e is not None:
            m = e["model_score"]
        if m is None:
            score, wm, wr = r, 0.0, 1.0
        else:
            wm, wr = float(icfg.get("model_weight", 0.35)), float(icfg.get("rules_weight", 0.65))
            score = (wm * m + wr * r) / (wm + wr)
        dq = float(icfg.get("dq_warn_boost", 0.05)) if any(f.severity == "warn" for f in rec.flags) else 0.0
        score = min(1.0, max(0.0, score + dq))
        h = human.get(docs[i].id)
        if e is not None and h is not None:
            # A human label resolves the document: it becomes its intensity and leaves the review queue. (Its own
            # out-of-fold model scores cannot move - by design they never see their own label - but the label
            # trains the models for every other document.)
            e = {**e, "human_label": h, "needs_review": False}
            score = h
        out.append(
            {
                "intensity": round(score, 4),
                "needs_review": bool(e and e["needs_review"]),
                "source": {
                    "rules": round(r, 4),
                    "rules_matched": matched,
                    "model": None if m is None else round(m, 4),
                    "model_name": ("ensemble(rf+" + model_name + ")" if e and model_name else "rf" if e else model_name),
                    "nn_raw": None if nn is None else round(nn[i], 4),
                    "ensemble": None if e is None else {k: v for k, v in e.items() if k != "model_score"},
                    "human_label": h,
                    "weights": {"model": wm, "rules": wr},
                    "dq_boost": dq,
                },
            }
        )
    return out
