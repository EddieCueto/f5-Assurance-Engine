"""Generic check templates. Each is parameterised by field names and policy-resolved values from a binding
(config/requirements.yaml); none knows about a particular standard.

A check gets one in-scope entity and returns a `Result`: status, human-readable reasons, the evidence records
(document id + source_ref + the exact values used) and what was measured.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

COMPLIANT, NON_COMPLIANT, OBSERVATION = "compliant", "non_compliant", "observation"
INSUFFICIENT, NOT_APPLICABLE, ACCEPTED_RISK = "insufficient_evidence", "not_applicable", "accepted_risk"
# worst first: used for roll-ups
SEVERITY = [NON_COMPLIANT, INSUFFICIENT, OBSERVATION, ACCEPTED_RISK, COMPLIANT, NOT_APPLICABLE]
FAILING = {NON_COMPLIANT, INSUFFICIENT}

OPS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass
class Result:
    status: str
    reasons: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ctx:
    as_of: date
    evidence_key: str
    entities: dict[str, Any]  # entity key -> registry document
    tier_field: str
    tier_rank: dict[str, int]  # T1 -> 0 (most critical)
    by_type: dict[str, list[Any]]  # record_type -> documents
    period_start: Optional[date] = None

    def docs(self, record_type: str, key: str) -> list[Any]:
        return [d for d in self.by_type.get(record_type, []) if (d.fields or {}).get(self.evidence_key) == key]

    def tier(self, key: str) -> Optional[str]:
        e = self.entities.get(key)
        return (e.fields or {}).get(self.tier_field) if e else None


def as_date(v: Any) -> Optional[date]:
    if v is None:
        return None
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def months_before(d: date, months: float) -> date:
    m = int(months)
    y, mo = divmod(d.month - 1 - m, 12)
    year, month = d.year + y, mo + 1
    from calendar import monthrange

    return date(year, month, min(d.day, monthrange(year, month)[1]))


def ev(doc: Any, fields: list[str] | None = None, note: str | None = None) -> dict:
    f = doc.fields or {}
    out = {"doc_id": doc.id, "source_ref": doc.source_ref, "record_type": doc.record_type, "values": {k: f.get(k) for k in (fields or [])}}
    if note:
        out["note"] = note
    return out


def fmt_th(th: dict) -> str:
    return f"{th['op']} {th['value']:g}" if isinstance(th["value"], (int, float)) else f"{th['op']} {th['value']}"


def _one(ctx: Ctx, rtype: str, key: str) -> tuple[Optional[Any], Optional[Result]]:
    docs = [d for d in ctx.docs(rtype, key) if d.doc_kind in ("record", "chunk")]
    if not docs:
        return None, Result(INSUFFICIENT, [f"no {rtype} record for {key}: the running configuration is unknown"])
    return docs[0], None


# ---------------------------------------------------------------- templates
def registered(ctx: Ctx, key: str, p: dict) -> Result:
    """Running workload must be in the inventory with the required attributes."""
    running = [d for d in ctx.docs(p["running_record_type"], key) if d.doc_kind == "record"]
    ent = ctx.entities.get(key)
    if ent is None:
        return Result(
            NON_COMPLIANT, [f"{key} is running but not registered in the service inventory"], [ev(d, [ctx.evidence_key]) for d in running]
        )
    missing = [f for f in p.get("required_fields", []) if not (ent.fields or {}).get(f)]
    if missing:
        return Result(NON_COMPLIANT, [f"registered without {', '.join(missing)}"], [ev(ent, p.get("required_fields"))])
    return Result(
        COMPLIANT,
        ["registered with " + ", ".join(f"{f}={ent.fields.get(f)}" for f in p.get("required_fields", []))],
        [ev(ent, p.get("required_fields"))],
    )


def record_value(ctx: Ctx, key: str, p: dict) -> Result:
    doc, miss = _one(ctx, p["record_type"], key)
    if miss:
        return miss
    raw = (doc.fields or {}).get(p["field"])
    val = len(raw) if (p.get("transform") == "count" and isinstance(raw, list)) else raw
    th = p["threshold"]
    e = [ev(doc, [p["field"]])]
    if val is None:
        return Result(INSUFFICIENT, [f"{p['field']} not available"], e)
    ok = OPS[th["op"]](val, th["value"])
    return Result(
        COMPLIANT if ok else NON_COMPLIANT,
        [f"{p['field']}{' (count)' if p.get('transform') == 'count' else ''} = {val} " f"({'meets' if ok else 'fails'} {fmt_th(th)})"],
        e,
        {"value": val},
    )


def recent_successful_event(ctx: Ctx, key: str, p: dict) -> Result:
    events = [d for d in ctx.docs(p["record_type"], key) if d.doc_kind == "record"]
    months = p["window"]["value"]
    cutoff = months_before(ctx.as_of, months)
    fields = [p["date_field"], *p["success_all_true"], p.get("recorded_result_field")]
    fields = [f for f in fields if f]
    if not events:
        return Result(INSUFFICIENT, [f"no {p['record_type']} recorded for {key}"])
    dated = sorted(((as_date((d.fields or {}).get(p["date_field"])), d) for d in events), key=lambda t: t[0] or date.min, reverse=True)
    succ = [(dt, d) for dt, d in dated if dt and all((d.fields or {}).get(f) is True for f in p["success_all_true"])]
    recent_ok = [(dt, d) for dt, d in succ if cutoff <= dt <= ctx.as_of]
    if recent_ok:
        dt, d = recent_ok[0]
        return Result(
            COMPLIANT,
            [f"successful test on {dt} (within {months:g} months, since {cutoff})"],
            [ev(d, fields)],
            {"last_success": dt.isoformat(), "cutoff": cutoff.isoformat()},
        )
    reasons, evid = [], []
    for dt, d in dated[:3]:
        f = d.fields or {}
        bad = [x.split(".")[-1] for x in p["success_all_true"] if f.get(x) is not True]
        rec = f.get(p.get("recorded_result_field")) if p.get("recorded_result_field") else None
        if dt is None:
            why = "date not determinable"
        elif bad:
            why = f"not successful ({', '.join(bad)} not met" + (f"; recorded result {rec} is overridden" if rec else "") + ")"
        elif dt < cutoff:
            why = f"successful but older than {months:g} months (before {cutoff})"
        else:
            why = "dated after as_of"
        reasons.append(f"{f.get('test_id') or d.source_ref} on {dt}: {why}")
        evid.append(ev(d, fields))
    last = succ[0][0].isoformat() if succ else None
    return Result(
        NON_COMPLIANT,
        [f"no successful test since {cutoff}" + (f" (last success {last})" if last else " (no successful test on record)")] + reasons,
        evid,
        {"last_success": last, "cutoff": cutoff.isoformat()},
    )


def record_conditions(ctx: Ctx, key: str, p: dict) -> Result:
    doc, miss = _one(ctx, p["record_type"], key)
    if miss:
        return miss
    f = doc.fields or {}
    fails, unknown, oks = [], [], []
    for c in p["conditions"]:
        v = f.get(c["field"])
        if "eq" in c:
            (oks if v == c["eq"] else fails).append(f"{c['field']} = {v} (required {c['eq']})")
        elif c.get("present"):
            (oks if v not in (None, "", []) else fails).append(f"{c['field']} = {v!r} (required: present)")
        elif "threshold" in c:
            th = c["threshold"]
            if v is None:
                unknown.append(f"{c['field']} unknown (required {fmt_th(th)})")
            else:
                (oks if OPS[th["op"]](v, th["value"]) else fails).append(f"{c['field']} = {v} (required {fmt_th(th)})")
        elif "max_age" in c:
            days = c["max_age"]["value"]
            d = as_date(v)
            if d is None:
                unknown.append(f"{c['field']} not recorded (required within {days:g} days)")
            else:
                age = (ctx.as_of - d).days
                (oks if age <= days else fails).append(f"{c['field']} = {d} ({age} days ago; required within {days:g} days)")
    e = [ev(doc, [c["field"] for c in p["conditions"]])]
    if fails:
        return Result(NON_COMPLIANT, fails + unknown, e)
    if unknown:
        return Result(INSUFFICIENT, unknown, e)
    return Result(COMPLIANT, oks, e)


def no_lower_tier_dependency(ctx: Ctx, key: str, p: dict) -> Result:
    graph = {
        (d.fields or {}).get(ctx.evidence_key): ((d.fields or {}).get(p["field"]) or [], d)
        for d in ctx.by_type.get(p["record_type"], [])
        if d.doc_kind == "record"
    }
    if key not in graph:
        return Result(INSUFFICIENT, [f"no {p['record_type']} record for {key}: dependencies unknown"])
    my_rank = ctx.tier_rank.get(ctx.tier(key) or "", None)
    if my_rank is None:
        return Result(INSUFFICIENT, [f"{key} has no valid tier"])
    bad, unknown, seen, on_path = [], [], {key}, []
    stack = [(key, [key])]
    while stack:
        node, path = stack.pop()
        for dep in graph.get(node, ([], None))[0]:
            if dep in path:
                continue
            npath = path + [dep]
            t = ctx.tier(dep)
            if t is None:
                unknown.append(" -> ".join(npath))
            elif ctx.tier_rank.get(t, -1) > my_rank:
                bad.append(f"{' -> '.join(npath)} ({ctx.tier(key)} depends on {t})")
                on_path += [n for n in npath if n not in on_path]
            if dep not in seen:
                seen.add(dep)
                stack.append((dep, npath))
    order = on_path + sorted(n for n in seen if n not in on_path)  # violating paths first
    evid = [ev(graph[n][1], [ctx.evidence_key, p["field"]], "on a violating path" if n in on_path else None) for n in order if n in graph]
    if bad:
        return Result(
            NON_COMPLIANT, sorted(bad) + ([f"unregistered dependency: {u}" for u in sorted(unknown)]), evid, {"violations": len(bad)}
        )
    if unknown:
        return Result(INSUFFICIENT, [f"dependency tier unknown (not in inventory): {u}" for u in sorted(unknown)], evid)
    deps = sorted(seen - {key})
    return Result(COMPLIANT, [f"no lower-tier dependency (transitive closure: {', '.join(deps) or 'none'})"], evid)


def child_min_days(ctx: Ctx, key: str, p: dict) -> Result:
    kids = [d for d in ctx.docs(p["record_type"], key) if d.doc_kind == "record"]
    th = p["threshold"]
    if not kids:
        return Result(p.get("none_status", INSUFFICIENT), [f"no {p['record_type']} recorded for {key}"])
    rows, fails, unknown = [], [], []
    for d in kids:
        dt = as_date((d.fields or {}).get(p["date_field"]))
        if dt is None:
            unknown.append(d)
            continue
        days = (dt - ctx.as_of).days
        rows.append((days, d))
        if not OPS[th["op"]](days, th["value"]):
            fails.append(f"{(d.fields or {}).get('domain') or d.source_ref}: {days} days remaining on {ctx.as_of} (required {fmt_th(th)})")
    e = [ev(d, [p["date_field"], "domain"]) for d in kids]
    if fails:
        return Result(NON_COMPLIANT, fails, e, {"min_days": min(r[0] for r in rows)})
    if unknown:
        return Result(INSUFFICIENT, [f"{len(unknown)} certificate(s) without a valid expiry date"], e)
    m = min(r[0] for r in rows)
    return Result(
        COMPLIANT, [f"all {len(rows)} certificate(s) valid; minimum {m} days remaining (required {fmt_th(th)})"], e, {"min_days": m}
    )


def control_performance(ctx: Ctx, key: str, p: dict) -> Result:
    """Weekly control series in the assessment period: run >= finding_run -> non_compliant; a single breach ->
    observation; missing weeks / undetermined values -> insufficient_evidence (missing telemetry is not evidence)."""
    ctl = p["control"]
    pf = p["period_field"]
    recs = [d for d in ctx.docs(p["record_type"], key) if (d.fields or {}).get(p["control_field"]) == ctl and d.doc_kind == "record"]
    start = ctx.period_start or date.min
    in_period = sorted(
        [d for d in recs if (as_date((d.fields or {}).get(pf)) or date.min) >= start and as_date((d.fields or {}).get(pf)) <= ctx.as_of],
        key=lambda d: d.fields.get(pf),
    )
    fields = [pf, "value_num", "value_cat", p["breach_field"], p["run_field"], p.get("threshold_source_field")]
    fields = [f for f in fields if f]
    if not recs:
        return Result(INSUFFICIENT, [f"{ctl} never reported for {key}"])
    # expected weeks: aligned on the series' own week-ending day, from period start to as_of
    anchor = as_date(recs[0].fields.get(pf))
    step = timedelta(days=int(p.get("freq_days", 7)))
    first = anchor
    while first - step >= start:
        first -= step
    while first < start:
        first += step
    # end of the period = the dataset's telemetry horizon (latest week reported by any series), capped at as_of,
    # so an export cut-off is not mistaken for missing telemetry
    horizon = max(
        (as_date((r.fields or {}).get(pf)) for r in ctx.by_type.get(p["record_type"], []) if as_date((r.fields or {}).get(pf))),
        default=ctx.as_of,
    )
    end = min(horizon, ctx.as_of)
    expected, d = [], first
    while d <= end:
        expected.append(d)
        d += step
    present = {as_date(r.fields.get(pf)) for r in in_period}
    missing = [w for w in expected if w not in present]
    gaps = [
        g
        for g in ctx.docs(p["record_type"] + "_gap", key)
        if (g.fields or {}).get(p["control_field"]) == ctl and as_date(g.fields.get(pf)) in set(missing)
    ]
    runs = [r for r in in_period if ((r.fields or {}).get(p["run_field"]) or 0) >= p["finding_run"]["value"]]
    breaches = [r for r in in_period if (r.fields or {}).get(p["breach_field"]) is True]
    undetermined = [r for r in in_period if (r.fields or {}).get(p["breach_field"]) is None]
    meas = {
        "period": [first.isoformat(), end.isoformat()],
        "weeks_expected": len(expected),
        "weeks_reported": len(in_period),
        "breaches": len(breaches),
        "max_run": max([(r.fields or {}).get(p["run_field"]) or 0 for r in in_period] or [0]),
        "missing_weeks": [w.isoformat() for w in missing],
        "undetermined": len(undetermined),
    }
    th = p["threshold"]
    reasons = [
        f"{ctl} ({fmt_th(th)}): {len(in_period)}/{len(expected)} weeks reported since {first}, {len(breaches)} breach(es), "
        f"longest run {meas['max_run']} week(s)"
    ]
    evid = [ev(r, fields) for r in (runs or breaches or undetermined)][:12] + [ev(g, [pf], "missing week") for g in gaps][:12]
    if runs:
        weeks = ", ".join(str(r.fields.get(pf)) for r in runs)
        return Result(
            NON_COMPLIANT,
            reasons
            + [f"{meas['max_run']} consecutive weeks in breach (finding at >= {p['finding_run']['value']:g}); run reaches it on {weeks}"],
            evid,
            meas,
        )
    if missing or undetermined:
        extra = []
        if missing:
            extra.append(
                f"{len(missing)} week(s) without telemetry: {', '.join(w.isoformat() for w in missing[:8])}{' …' if len(missing) > 8 else ''}"
            )
        if undetermined:
            extra.append(f"{len(undetermined)} week(s) with an invalid value (breach undetermined)")
        if breaches:
            extra.append(f"also {len(breaches)} single-week breach(es) (observation)")
        return Result(INSUFFICIENT, reasons + extra + ["missing telemetry is not evidence of compliance"], evid, meas)
    if breaches:
        return Result(OBSERVATION, reasons + ["single-week breach(es): an observation, not a finding"], evid, meas)
    return Result(COMPLIANT, reasons + ["no breach in the period"], [ev(in_period[-1], fields)] if in_period else [], meas)


TEMPLATES: dict[str, Callable[[Ctx, str, dict], Result]] = {
    "registered": registered,
    "record_value": record_value,
    "recent_successful_event": recent_successful_event,
    "record_conditions": record_conditions,
    "no_lower_tier_dependency": no_lower_tier_dependency,
    "child_min_days": child_min_days,
    "control_performance": control_performance,
}


# ---------------------------------------------------------------- specs (used by the B2 binding drafter)
# slot kinds: record_type | child_record_type | field:<type> | fields:<type> | unit | conditions
# field types: number, bool, date, list, string, any
TEMPLATE_SPECS: dict[str, dict] = {
    "registered": {
        "description": "Every running workload must be registered in the inventory with required attributes such as tier and owner.",
        "units": [],
        "slots": {"running_record_type": "record_type", "required_fields": "entity_fields"},
    },
    "record_value": {
        "description": "A number or count in the entity's running configuration must meet a minimum or maximum, e.g. number of regions or replicas.",
        "units": ["region", "replica", "node", "instance", "zone", "count"],
        "slots": {"record_type": "record_type", "field": "field:number|list", "threshold": "unit"},
    },
    "record_conditions": {
        "description": "The entity's configuration must satisfy conditions: features enabled or true, a value within a limit, a date recent enough, or a field present, e.g. backups enabled and encrypted, restore test within N days, on-call rotation present.",
        "units": ["hour", "day", "minute"],
        "slots": {"record_type": "record_type", "conditions": "conditions"},
    },
    "recent_successful_event": {
        "description": "The entity must have a successful event such as a test or exercise dated within the last N months; success is defined by outcome fields.",
        "units": ["month", "year", "day"],
        "slots": {
            "record_type": "record_type",
            "date_field": "field:date",
            "success_all_true": "fields:bool",
            "recorded_result_field": "field:string",
            "window": "unit",
        },
    },
    "no_lower_tier_dependency": {
        "description": "The entity must not depend, directly or transitively, on an entity of a lower criticality tier.",
        "units": [],
        "slots": {"record_type": "record_type", "field": "field:list"},
    },
    "child_min_days": {
        "description": "Every item in a list with an expiry date, such as TLS certificates, must have more than N days of remaining validity.",
        "units": ["day"],
        "slots": {"record_type": "child_record_type", "date_field": "field:date", "threshold": "unit"},
    },
    "control_performance": {
        "description": "A periodically measured control must not breach its threshold in N consecutive periods; missing periods are not evidence of compliance.",
        "units": ["%", "second", "category", "consecutive_week"],
        "slots": {
            "record_type": "record_type",
            "control_field": "field:string",
            "period_field": "field:date",
            "breach_field": "field:bool",
            "run_field": "field:number",
        },
    },
}
