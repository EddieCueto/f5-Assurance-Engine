"""Random Forest + neural ensemble with an agreement check.

Two independent views score every document on the same 0..1 scale:
  * RF  - RandomForestRegressor on structured features (features.py), never on text or neural outputs;
  * NN  - the neural text scorer (DeBERTa zero-shot or a fine-tune), mapped onto the same target with an
          isotonic calibration.
Both learn the same target: the declarative rule score, overridden (and up-weighted) by human feedback labels.
Every document's RF and calibrated-NN scores are out-of-fold (grouped by source record, so chunks of one record
never sit on both sides), i.e. no document is scored by a model that saw its own label.

Agreement: |RF - NN| * 100 <= ENSEMBLE_THRESHOLD (points)  -> accepted, model score = mean
           otherwise                                          -> model score = max (never under-rank), needs_review

Models are refitted in memory on every full evaluation (nothing persisted); uploads between evaluations are
scored with the last full-data fit.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

import numpy as np

from .features import FEATURE_SPEC_VERSION, features

ENABLED = os.environ.get("INTENSITY_ENSEMBLE", "on").lower() not in ("off", "0", "false")
DEFAULT_THRESHOLD = 15.0  # from reports/intensity_benchmark.md (sweep B): 91% accepted, accepted MAE 0.012 vs flagged 0.053
THRESHOLD = float(os.environ.get("ENSEMBLE_THRESHOLD") or DEFAULT_THRESHOLD)
MIN_ROWS = 50
FOLDS = 5
SEED = 13
TREES = int(os.environ.get("ENSEMBLE_TREES") or 200)
HUMAN_WEIGHT = 5.0

_lock = threading.Lock()
_fitted: Optional[dict[str, Any]] = None
stats: dict[str, Any] = {"enabled": ENABLED, "threshold_points": THRESHOLD, "fitted": False}


def _threads() -> int:
    return int(os.environ.get("TORCH_THREADS") or os.cpu_count() or 4)


def make_rf():
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=TREES, min_samples_leaf=2, max_features=0.33, n_jobs=_threads(), random_state=SEED)


def make_calibrator():
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")


def decide(rf: float, nn_cal: Optional[float], threshold_points: Optional[float] = None) -> dict[str, Any]:
    """Agreement rule on 0..1 scores; threshold in points of a 0..100 scale."""
    thr = THRESHOLD if threshold_points is None else float(threshold_points)
    if nn_cal is None:  # neural model disabled: RF only, nothing to compare
        return {
            "rf": round(rf, 4),
            "nn_cal": None,
            "diff": None,
            "threshold": thr,
            "agreed": None,
            "needs_review": False,
            "model_score": rf,
        }
    diff = abs(rf - nn_cal) * 100.0
    agreed = diff <= thr + 1e-9
    return {
        "rf": round(rf, 4),
        "nn_cal": round(nn_cal, 4),
        "diff": round(diff, 4),
        "threshold": thr,
        "agreed": agreed,
        "needs_review": not agreed,
        "model_score": (rf + nn_cal) / 2.0 if agreed else max(rf, nn_cal),
    }


def oof_scores(
    X, y: np.ndarray, w: np.ndarray, groups: list[str], nn_raw: Optional[np.ndarray], folds: int = FOLDS
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Out-of-fold RF predictions and calibrated NN scores."""
    from sklearn.model_selection import GroupKFold

    n_groups = len(set(groups))
    k = max(2, min(folds, n_groups))
    rf_oof = np.zeros(len(y))
    nn_oof = np.zeros(len(y)) if nn_raw is not None else None
    for tr, te in GroupKFold(n_splits=k, shuffle=True, random_state=SEED).split(X, y, groups):
        rf = make_rf().fit(X[tr], y[tr], sample_weight=w[tr])
        rf_oof[te] = rf.predict(X[te])
        if nn_raw is not None:
            nn_oof[te] = make_calibrator().fit(nn_raw[tr], y[tr], sample_weight=w[tr]).predict(nn_raw[te])
    return np.clip(rf_oof, 0, 1), (np.clip(nn_oof, 0, 1) if nn_oof is not None else None)


def fit_and_score(
    docs: list, labels: list[float], weights: list[float], nn_raw: Optional[list[float]], groups: list[str], log=print
) -> Optional[list[dict[str, Any]]]:
    """Full evaluation: out-of-fold scores for every doc, then refit on all rows for later uploads."""
    global _fitted
    if not ENABLED:
        return None
    if len(docs) < MIN_ROWS:
        stats.update(fitted=False, skipped=f"only {len(docs)} documents (< {MIN_ROWS}) - ensemble needs more data")
        log(f"intensity ensemble skipped: {stats['skipped']}")
        return None
    from sklearn.feature_extraction import DictVectorizer

    t0 = time.time()
    vec = DictVectorizer(sparse=True)
    X = vec.fit_transform([features(d) for d in docs]).tocsr()
    y = np.asarray(labels, dtype=float)
    w = np.asarray(weights, dtype=float)
    nn = np.asarray(nn_raw, dtype=float) if nn_raw is not None else None
    rf_oof, nn_oof = oof_scores(X, y, w, groups, nn)
    full_rf = make_rf().fit(X, y, sample_weight=w)
    full_cal = make_calibrator().fit(nn, y, sample_weight=w) if nn is not None else None
    out = [
        decide(float(r), None if nn_oof is None else float(c)) for r, c in zip(rf_oof, nn_oof if nn_oof is not None else [None] * len(y))
    ]
    for e, raw in zip(out, nn_raw if nn_raw is not None else [None] * len(out)):
        e["nn_raw"] = None if raw is None else round(float(raw), 4)
        e["oof"] = True
    flagged = sum(1 for e in out if e["needs_review"])
    importances = sorted(zip(vec.get_feature_names_out(), full_rf.feature_importances_), key=lambda t: -t[1])[:15]
    with _lock:
        _fitted = {"vec": vec, "rf": full_rf, "cal": full_cal}
        stats.clear()
        stats.update(
            enabled=True,
            fitted=True,
            fitted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            threshold_points=THRESHOLD,
            documents=len(docs),
            features=X.shape[1],
            feature_spec=FEATURE_SPEC_VERSION,
            label_source="rules + human feedback",
            feedback_labels=int(sum(1 for x in w if x > 1)),
            agreement_rate=round(1 - flagged / len(out), 4) if nn is not None else None,
            flagged=flagged,
            rf_oof_mae=round(float(np.average(np.abs(rf_oof - y), weights=w)), 4),
            nn_cal_oof_mae=round(float(np.average(np.abs(nn_oof - y), weights=w)), 4) if nn_oof is not None else None,
            nn_raw_mae=round(float(np.average(np.abs(nn - y), weights=w)), 4) if nn is not None else None,
            top_features=[{"feature": f, "importance": round(float(v), 4)} for f, v in importances],
            fit_seconds=round(time.time() - t0, 1),
        )
    log(
        f"intensity ensemble: RF+NN fitted on {len(docs)} docs in {stats['fit_seconds']}s, "
        f"agreement {stats['agreement_rate']} at {THRESHOLD} pts, {flagged} flagged for review"
    )
    return out


def score(docs: list, nn_raw: Optional[list[float]]) -> Optional[list[dict[str, Any]]]:
    """Score new documents (uploads) with the last full-data fit. None if never fitted."""
    with _lock:
        f = _fitted
    if not ENABLED or f is None:
        return None
    X = f["vec"].transform([features(d) for d in docs])
    rf = np.clip(f["rf"].predict(X), 0, 1)
    cal = np.clip(f["cal"].predict(np.asarray(nn_raw, dtype=float)), 0, 1) if (nn_raw is not None and f["cal"] is not None) else None
    out = []
    for i, r in enumerate(rf):
        e = decide(float(r), None if cal is None else float(cal[i]))
        e["nn_raw"] = None if nn_raw is None else round(float(nn_raw[i]), 4)
        e["oof"] = False
        out.append(e)
    return out
