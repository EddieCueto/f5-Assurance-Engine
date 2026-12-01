"""Stage 10: derived consistency facts, declared in config. Facts, not verdicts."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from ..schema import Record
from .conditions import _MISSING, compare, lookup
from .dates import _iso, as_date


def _d(v: Any) -> date | None:
    if isinstance(v, str):
        p = _iso(v)
        return as_date(p) if p else None
    return None


def compute(rec: Record, specs: list[dict], as_of: date) -> None:
    der = rec.extra.setdefault("derived", {})
    for s in specs or []:
        t, name = s["type"], s.get("name")
        if t == "count":
            v = rec.values.get(s["field"])
            der[name] = len(v) if isinstance(v, list) else (0 if v is None else 1)
        elif t == "compare":
            a, b = lookup(rec, s["left"]), lookup(rec, s["right"])
            a = None if a is _MISSING else a
            b = None if b is _MISSING else b
            der[name] = compare(a, s["op"], b)
        elif t == "contradiction":
            if rec.values.get(s["field"]) == s["equals"]:
                facts = [der.get(f) for f in s["requires_all"]]
                if any(f is False for f in facts):
                    der[name] = True
                    rec.flag(
                        name, s["field"], f"{s['field']}={s['equals']} but " + ", ".join(f"{f}={der.get(f)}" for f in s["requires_all"])
                    )
                else:
                    der[name] = False if all(f is True for f in facts) else None
            else:
                der[name] = False
        elif t == "not_null":
            der[name] = rec.values.get(s["field"]) not in (None, "", [])
        elif t == "date_before_as_of":
            d = _d(rec.values.get(s["field"]))
            der[name] = None if d is None else d < as_of
        elif t == "days_until":
            d = _d(rec.values.get(s["field"]))
            der[name] = None if d is None else (d - as_of).days
        elif t == "regex":
            v = rec.values.get(s["field"])
            m = re.search(s["pattern"], v) if isinstance(v, str) else None
            der[name] = bool(m)
            if m:
                rec.flag(name, s["field"], f"matched {m.group(0)!r}")
        elif t == "order":
            a, b = _d(rec.values.get(s["before"])), _d(rec.values.get(s["after"]))
            der[name] = None if a is None or b is None else a <= b
            if der[name] is False:
                rec.flag("date_order_violation", s["after"], f"{s['before']}={a} is after {s['after']}={b}")
        elif t == "child_agg":
            items = (rec.extra.get("child_items") or {}).get(s["child"], [])
            vals = [it.get(s["field"]) for it in items if it.get(s["field"]) is not None]
            fn = s["fn"]
            if fn == "unique":
                der[name] = sorted({str(v) for v in vals})
            elif fn in ("min", "max", "sum"):
                nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                if fn == "min" and items and not nums:
                    der[name] = None
                else:
                    der[name] = {"min": min, "max": max, "sum": sum}[fn](nums) if nums else (0 if fn == "sum" else None)
            elif fn == "min_days_from_observed":
                obs = _d(rec.times.get("observed_at")) or as_of
                days = [(d - obs).days for d in (_d(v) for v in vals) if d]
                der[name] = min(days) if days else None
        else:
            rec.flag("unknown_derivation", None, t)
    # sanity: future-dated events relative to as_of
    ev = rec.times.get("event_time")
    if isinstance(ev, str) and _d(ev) and _d(ev) > as_of and rec.times.get("_role_event_future_check", True):
        rec.flag("future_dated", None, f"event_time {ev} is after as_of {as_of}")
