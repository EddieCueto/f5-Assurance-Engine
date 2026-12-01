"""Stage 9: time-series completeness (explicit gap records), robust outliers, threshold breaches and
consecutive-breach run lengths."""

from __future__ import annotations

import statistics
from datetime import date, timedelta
from typing import Any

from ..schema import Record
from .conditions import compare


def series_key(rec: Record, keys: list[str]) -> tuple:
    return tuple(rec.values.get(k) for k in keys)


def find_gaps(records: list[Record], scfg: dict) -> tuple[list[dict], dict]:
    keys, pf, step = scfg["keys"], scfg["period_field"], timedelta(days=int(scfg.get("freq_days", 7)))
    periods = sorted({date.fromisoformat(r.values[pf][:10]) for r in records if r.values.get(pf)})
    if not periods:
        return [], {}
    grid, d = [], periods[0]
    while d <= periods[-1]:
        grid.append(d)
        d += step
    off_grid = sorted(set(periods) - set(grid))
    by_key: dict[tuple, set[date]] = {}
    for r in records:
        if r.values.get(pf):
            by_key.setdefault(series_key(r, keys), set()).add(date.fromisoformat(r.values[pf][:10]))
    gaps = []
    for key, have in sorted(by_key.items(), key=lambda kv: str(kv[0])):
        for p in grid:
            if p not in have:
                gaps.append({"key": dict(zip(keys, key)), "period": p.isoformat(), "series_len": len(have)})
    summary = {
        "periods": len(grid),
        "first": grid[0].isoformat(),
        "last": grid[-1].isoformat(),
        "series": len(by_key),
        "gaps": len(gaps),
        "off_grid_periods": [p.isoformat() for p in off_grid],
    }
    return gaps, summary


def robust_outliers(records: list[Record], keys: list[str], field: str, z: float) -> int:
    groups: dict[tuple, list[Record]] = {}
    for r in records:
        if isinstance(r.values.get(field), (int, float)) and not r.has_flag("out_of_range"):
            groups.setdefault(series_key(r, keys), []).append(r)
    n = 0
    for recs in groups.values():
        vals = [r.values[field] for r in recs]
        if len(vals) < 8:
            continue
        med = statistics.median(vals)
        mad = statistics.median(abs(v - med) for v in vals)
        if mad == 0:
            continue
        for r in recs:
            score = 0.6745 * (r.values[field] - med) / mad
            if abs(score) > z:
                r.flag("statistical_outlier", field, f"robust z={score:.1f} vs series median {med}")
                n += 1
    return n


def breaches(records: list[Record], scfg: dict, thresholds: dict[str, dict], threshold_key: str) -> dict[str, Any]:
    keys, pf = scfg["keys"], scfg["period_field"]
    step = timedelta(days=int(scfg.get("freq_days", 7)))
    groups: dict[tuple, list[Record]] = {}
    for r in records:
        groups.setdefault(series_key(r, keys), []).append(r)
    stats = {"breaches": 0, "max_run": 0, "series_with_run_ge_2": 0}
    for recs in groups.values():
        recs.sort(key=lambda r: r.values.get(pf) or "")
        run, prev = 0, None
        series_max = 0
        for r in recs:
            th = thresholds.get(r.values.get(threshold_key))
            der = r.extra.setdefault("derived", {})
            if th is None:
                continue
            val = r.values.get("value_num") if r.values.get("value_num") is not None else r.values.get("value_cat")
            ok = None if r.has_flag("out_of_range") or r.has_flag("type_mismatch") else compare(val, th["op"], th["value"])
            der["threshold"] = f"{th['op']} {th['value']}"
            cur = date.fromisoformat(r.values[pf][:10]) if r.values.get(pf) else None
            contiguous = prev is not None and cur is not None and cur - prev == step
            if ok is None:
                der["breach"] = None  # undetermined: invalid/missing value, NOT evidence of compliance
                run = 0
            elif not ok:
                run = run + 1 if contiguous else 1  # a missing period breaks the run
                der["breach"] = True
                stats["breaches"] += 1
            else:
                der["breach"] = False
                run = 0
            der["consecutive_breaches"] = run
            if r.has_flag("out_of_range") and r.values.get("suggested_value") is not None:
                alt = compare(r.values["suggested_value"], th["op"], th["value"])
                der["breach_if_suggested_value"] = alt is False
            series_max = max(series_max, run)
            prev = cur
        stats["max_run"] = max(stats["max_run"], series_max)
        stats["series_with_run_ge_2"] += series_max >= 2
    return stats
