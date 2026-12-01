"""Statistical forecast for weekly control telemetry (RS-9 table rows).

Model per (service, control): breach state follows a two-state Markov chain with
  p01 = P(breach this week | no breach last week),  p11 = P(breach this week | breach last week).
Why this model: ~26 points per series is far too little for ML; breaches are rare and persistent, which a Markov chain
captures with two numbers. Each series borrows strength from the same control on other services through Beta priors
fitted to the pooled transition counts (empirical Bayes, PRIOR_WEIGHT pseudo-observations), so a short or clean series
is not declared risk-free. P(a run of >= R consecutive breaches within H weeks) is computed exactly by dynamic
programming over run lengths, for posterior draws -> mean and 80% credible interval.
Second mechanism, slow drift: a bootstrapped linear trend per numeric series (see trend_risk); the reported probability
is the larger of the two. Undetermined weeks (missing or unparseable values) break the chain: transitions across them are not counted.
"""

from __future__ import annotations

import os
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np

DRAWS = int(os.environ.get("FORECAST_DRAWS") or 2000)
PRIOR_WEIGHT = float(os.environ.get("FORECAST_PRIOR_WEIGHT") or 8.0)
REPORT_MIN_P = float(os.environ.get("FORECAST_REPORT_MIN_P") or 0.10)
SEED = 13
RECORD_TYPE, KEY, CONTROL, WEEK, BREACH, RUN, VALUE = (
    "control_measurement",
    "service_id",
    "control_id",
    "week_ending",
    "derived.breach",
    "derived.consecutive_breaches",
    "value_num",
)


def series_from_docs(docs: list) -> dict[tuple[str, str], list[tuple[date, Optional[bool], Optional[float]]]]:
    s: dict[tuple[str, str], list] = defaultdict(list)
    for d in docs:
        f = d.fields or {}
        if d.record_type != RECORD_TYPE or d.doc_kind != "record" or not f.get(WEEK):
            continue
        s[(f.get(KEY), f.get(CONTROL))].append((date.fromisoformat(str(f[WEEK])[:10]), f.get(BREACH), f.get(VALUE)))
    return {k: sorted(v) for k, v in s.items()}


def transitions(points: list) -> np.ndarray:
    """[[n00, n01], [n10, n11]] over consecutive *weekly* pairs with known states."""
    n = np.zeros((2, 2))
    for (d0, b0, _), (d1, b1, _) in zip(points, points[1:]):
        if b0 is None or b1 is None or (d1 - d0).days != 7:
            continue
        n[int(b0), int(b1)] += 1
    return n


def prior(pooled: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Beta priors for p01 and p11 with PRIOR_WEIGHT pseudo-observations centred on the pooled rates."""

    def beta(succ, tot, fallback):
        m = (succ + 0.5) / (tot + 1.0) if tot else fallback
        return m * PRIOR_WEIGHT, (1 - m) * PRIOR_WEIGHT

    return beta(pooled[0, 1], pooled[0].sum(), 0.05), beta(pooled[1, 1], pooled[1].sum(), 0.3)


def p_run_within(p01: np.ndarray, p11: np.ndarray, start_run: int, run: int, horizon: int) -> np.ndarray:
    """Exact P(reach `run` consecutive breaches within `horizon` weeks), vectorised over parameter draws.
    State = current run length 0..run-1; reaching `run` is absorbing."""
    k = p01.shape[0]
    dist = np.zeros((k, run))
    dist[:, min(start_run, run - 1)] = 1.0
    hit = np.zeros(k)
    for _ in range(horizon):
        new = np.zeros_like(dist)
        p_b = np.where(np.arange(run)[None, :] == 0, p01[:, None], p11[:, None])  # breach prob by current run
        new[:, 0] = (dist * (1 - p_b)).sum(1)
        new[:, 1:] = (dist * p_b)[:, :-1]
        hit += (dist * p_b)[:, -1]
        dist = new
    return hit


def _fails(v: np.ndarray, th: dict) -> np.ndarray:
    x = float(th["value"])
    return {">=": v < x, ">": v <= x, "<=": v > x, "<": v >= x}.get(th.get("op"), np.zeros_like(v, dtype=bool))


def trend_risk(points: list, th: Optional[dict], run: int, horizon: int, rng, last_n: int = 12) -> Optional[dict]:
    """Drift model for numeric controls: linear trend over the last `last_n` weeks, uncertainty from a pairs bootstrap
    of the slope plus resampled residuals each future week. P = share of simulated paths with >= `run` consecutive
    failing weeks within `horizon`. Catches slow degradation that the breach-persistence model cannot see yet."""
    if not th or th.get("value") is None:
        return None
    # only values the preprocessing accepted (breach state known): out-of-range values such as 9850 "%" are excluded
    pts = [(i, v) for i, (_, b, v) in enumerate(points[-last_n:]) if v is not None and b is not None]
    if len(pts) < 8:
        return None
    x = np.array([i for i, _ in pts], float)
    y = np.array([v for _, v in pts], float)
    n = len(x)
    idx = rng.integers(0, n, (DRAWS, n))
    xs, ys = x[idx], y[idx]
    xm, ym = xs.mean(1, keepdims=True), ys.mean(1, keepdims=True)
    den = ((xs - xm) ** 2).sum(1)
    slope = np.where(den > 0, ((xs - xm) * (ys - ym)).sum(1) / np.where(den > 0, den, 1), 0.0)
    icpt = ym[:, 0] - slope * xm[:, 0]
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    fut = x[-1] + np.arange(1, horizon + 1)
    paths = icpt[:, None] + slope[:, None] * fut[None, :] + rng.choice(resid, (DRAWS, horizon))
    fail = _fails(paths, th)
    r = np.zeros(DRAWS, int)
    hit = np.zeros(DRAWS, bool)
    for k in range(horizon):
        r = np.where(fail[:, k], r + 1, 0)
        hit |= r >= run
    mid = a + b * fut
    end80 = (float(np.quantile(paths[:, -1], 0.1)), float(np.quantile(paths[:, -1], 0.9)))
    return {
        "p": float(hit.mean()),
        "watch": bool(_fails(np.array(end80), th).any()) and b != 0 and bool(_fails(np.array([a + b * (x[-1] + 52)]), th)[0]),
        "slope_per_week": round(float(b), 3),
        "slope_80": [round(float(np.quantile(slope, 0.1)), 3), round(float(np.quantile(slope, 0.9)), 3)],
        "last": float(y[-1]),
        "projected_end": round(float(mid[-1]), 2),
        "projected_end_80": [round(end80[0], 2), round(end80[1], 2)],
    }


def fit_predict(series: dict, cutoff: Optional[date], horizon: int, run: int, rng, thresholds: Optional[dict] = None) -> dict[tuple, dict]:
    """Fit on points <= cutoff (all if None); predict for every series not already in a finding at cutoff."""
    cut = {k: [p for p in v if cutoff is None or p[0] <= cutoff] for k, v in series.items()}
    pooled: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((2, 2)))
    for (_svc, ctl), pts in cut.items():
        pooled[ctl] += transitions(pts)
    out = {}
    for (svc, ctl), pts in cut.items():
        known = [p for p in pts if p[1] is not None]
        if not known:
            continue
        (a01, b01), (a11, b11) = prior(pooled[ctl])
        n = transitions(pts)
        draws01 = rng.beta(a01 + n[0, 1], b01 + n[0, 0], DRAWS)
        draws11 = rng.beta(a11 + n[1, 1], b11 + n[1, 0], DRAWS)
        r0 = 0
        for _, b, _ in reversed(pts):
            if b is True:
                r0 += 1
            else:
                break
        if r0 >= run:
            continue  # already a finding: not a forecast
        stale = (pts[-1][0] - known[-1][0]).days // 7 if cutoff is None else 0
        ps = p_run_within(draws01, draws11, r0, run, horizon + stale)
        tr = trend_risk(pts, (thresholds or {}).get(ctl), run, horizon, rng)
        p_tr = tr["p"] if tr else 0.0
        # combined: either mechanism can produce the finding; take the larger (conservative, no independence claim)
        out[(svc, ctl)] = {
            "p": max(float(ps.mean()), p_tr),
            "p_persistence": float(ps.mean()),
            "p_trend": p_tr,
            "trend": tr,
            "interval": [float(np.quantile(ps, 0.1)), float(np.quantile(ps, 0.9))],
            "start_run": r0,
            "weeks_observed": len(known),
            "breaches": sum(1 for p in known if p[1]),
            "p01": float(draws01.mean()),
            "p11": float(draws11.mean()),
            "last_week": pts[-1][0].isoformat(),
        }
    return out


def realised(series: dict, cutoff: date, horizon: int, run: int) -> dict[tuple, Optional[bool]]:
    out = {}
    end = cutoff + timedelta(weeks=horizon)
    for k, pts in series.items():
        fut = [p for p in pts if cutoff < p[0] <= end]
        if len(fut) < horizon // 2:
            out[k] = None  # too little future data to score
            continue
        r = best = 0
        for _, b, _ in fut:
            r = r + 1 if b else 0
            best = max(best, r)
        out[k] = best >= run
    return out


def backtest(series: dict, horizon: int, run: int, rng, thresholds: Optional[dict] = None) -> dict[str, Any]:
    weeks = sorted({p[0] for v in series.values() for p in v})
    if len(weeks) < horizon + 8:
        return {"note": "not enough history for a backtest"}
    cutoff = weeks[-horizon - 1]
    pred = fit_predict(series, cutoff, horizon, run, rng, thresholds)
    real = realised(series, cutoff, horizon, run)
    pairs = [(pred[k]["p"], real[k]) for k in pred if real.get(k) is not None]
    if not pairs:
        return {"note": "nothing to score"}
    p = np.array([a for a, _ in pairs])
    y = np.array([float(b) for _, b in pairs])
    # baseline: each control's pooled share of series that reached a run in the *training* period (no persistence)
    pooled_rate: dict[str, list] = defaultdict(list)
    for (_svc, ctl), pts in series.items():
        tr = [b for d, b, _ in pts if d <= cutoff and b is not None]
        r = best = 0
        for b in tr:
            r = r + 1 if b else 0
            best = max(best, r)
        pooled_rate[ctl].append(best >= run)
    base = np.array([np.mean(pooled_rate[k[1]]) for k in pred if real.get(k) is not None])
    brier = float(np.mean((p - y) ** 2))
    brier_base = float(np.mean((base - y) ** 2))
    buckets = []
    for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]:
        m = (p >= lo) & (p < hi)
        if m.any():
            buckets.append(
                {
                    "predicted": f"{lo:.0%}-{min(hi, 1):.0%}",
                    "series": int(m.sum()),
                    "mean_predicted": round(float(p[m].mean()), 3),
                    "observed": round(float(y[m].mean()), 3),
                }
            )
    return {
        "fit_until": cutoff.isoformat(),
        "scored_weeks": horizon,
        "series_scored": len(pairs),
        "events": int(y.sum()),
        "brier": round(brier, 4),
        "brier_baseline": round(brier_base, 4),
        "skill_vs_baseline": round(1 - brier / brier_base, 3) if brier_base else None,
        "calibration": buckets,
        "hits": [{"series": f"{k[0]}/{k[1]}", "predicted": round(pred[k]["p"], 3)} for k in pred if real.get(k)],
        "underpowered": int(y.sum()) < 10,
    }


def forecast(data_dir: Path, as_of: date, official: dict, weeks: int) -> dict[str, Any]:
    from .scheduled import load

    # the run length that makes a finding comes from the policy (RS-9.1), via the control_performance verdicts
    cp = [v for v in official["verdicts"] if v["check"] == "control_performance"]
    run = int(next((v["params"]["finding_run"]["value"] for v in cp if (v.get("params") or {}).get("finding_run")), 2))
    ctl_of = lambda v: v["binding"].split("[")[-1].rstrip("]")  # noqa: E731
    thresholds = {ctl_of(v): (v.get("params") or {}).get("threshold") for v in cp}
    status = {(v["entity"], ctl_of(v)): v for v in cp}
    docs, _ = load(data_dir, as_of)
    series = series_from_docs(docs)
    pred = fit_predict(series, None, weeks, run, np.random.default_rng(SEED), thresholds)
    rows = []
    for (svc, ctl), r in pred.items():
        v = status.get((svc, ctl))
        if v is None or v["status"] in ("not_applicable", "non_compliant"):
            continue  # out of scope, or already a finding (not a forecast)
        rows.append(
            {
                "id": f"{v['binding']}|{svc}",
                "binding": v["binding"],
                "clause": v["clause"],
                "entity": svc,
                "entity_name": v["entity_name"],
                "tier": v["entity_tier"],
                "control": ctl,
                "kind": "telemetry",
                "now": v["status"],
                "probability": round(r["p"], 3),
                "p_persistence": round(r["p_persistence"], 3),
                "p_trend": round(r["p_trend"], 3),
                "driver": "trend" if r["p_trend"] > r["p_persistence"] else "persistence",
                "interval": [round(x, 3) for x in r["interval"]] if r["p_trend"] <= r["p_persistence"] else None,
                "start_run": r["start_run"],
                "weeks_observed": r["weeks_observed"],
                "breaches_observed": r["breaches"],
                "p_breach_after_clean_week": round(r["p01"], 3),
                "p_breach_after_breach_week": round(r["p11"], 3),
                "trend": r["trend"],
                "threshold": thresholds.get(ctl),
                "last_week": r["last_week"],
                "why": (f"currently {r['start_run']} breach week in a row; " if r["start_run"] else "")
                + f"{r['breaches']} breach week(s) in {r['weeks_observed']} observed",
            }
        )
    rows.sort(key=lambda x: -x["probability"])
    return {
        "telemetry": [x for x in rows if x["probability"] >= REPORT_MIN_P or (x["trend"] or {}).get("watch")],
        "telemetry_all": len(rows),
        "finding_run": run,
        "report_min_probability": REPORT_MIN_P,
        "backtest": backtest(series, weeks, run, np.random.default_rng(SEED), thresholds),
        "method": __doc__,
    }
