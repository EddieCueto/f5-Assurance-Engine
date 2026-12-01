"""Render preprocessed records into retrieval-ready natural-language text."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from jinja2 import ChainableUndefined, Environment

from ..schema import Record

_env = Environment(undefined=ChainableUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True)


@lru_cache(maxsize=256)
def _compile(src: str):
    return _env.from_string(src)


def humanize(s: str) -> str:
    return re.sub(r"[_.]+", " ", s).strip()


def fmt(v: Any) -> str:
    if v is None:
        return "missing"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(fmt(x) for x in v) if v else "none"
    if isinstance(v, dict):
        return json.dumps(v, default=str)
    return str(v)


def _dq_sentence(rec: Record, limit: int = 4) -> str:
    notes = []
    for f in rec.flags:
        if f.severity != "warn" or f.code in ("missing_period", "registry_entry_missing_from_source"):
            continue
        if f.code == "missing_value":
            notes.append(f"{humanize(f.field or '')} not recorded")
        elif f.code in ("orphan_ref", "suspected_scale_error", "result_contradicts_targets", "statistical_outlier"):
            notes.append(f.detail or f.code)
        else:
            notes.append(f"{humanize(f.code)}" + (f" ({humanize(f.field)})" if f.field else ""))
    notes = list(dict.fromkeys(notes))
    if not notes:
        return ""
    more = f" (+{len(notes) - limit} more)" if len(notes) > limit else ""
    return " Data quality notes: " + "; ".join(notes[:limit]) + more + "."


def _generic(rec: Record, id_field: str | None) -> str:
    rid = rec.values.get(id_field) if id_field else None
    head = humanize(rec.record_type).capitalize() + (f" {rid}" if rid else "")
    parts = [f"{humanize(k)}: {fmt(v)}" for k, v in rec.values.items() if k != id_field and not k.startswith("_")]
    der = rec.extra.get("derived") or {}
    parts += [f"{humanize(k)}: {fmt(v)}" for k, v in der.items()]
    when = rec.times.get("observed_at") or rec.times.get("event_time")
    label = "snapshot " if rec.times.get("observed_at") else ""
    return f"{head}" + (f" ({label}{when})" if when else "") + ": " + "; ".join(parts) + "."


def _gap_text(rec: Record, scfg: dict) -> str:
    refs = rec.extra.get("refs", {})
    svc = next(iter(refs.values()), {}) or {}
    name = svc.get("name")
    keys = ", ".join(f"{humanize(k)} {v}" for k, v in rec.values.items())
    if rec.record_type.endswith("_missing_entity"):
        when = rec.times.get("observed_at")
        tier = f", {svc.get('tier')}" if svc.get("tier") else ""
        return (
            f"Coverage gap: {keys}"
            + (f" ({name}{tier})" if name else "")
            + f" is registered in the inventory but has no entry in {rec.source_file}"
            + (f" as of snapshot {when}" if when else "")
            + ". Its running configuration is unknown."
        )
    return (
        f"Missing data: no {humanize(rec.record_type[:-4])} recorded for {keys}"
        + (f" ({name})" if name else "")
        + ". The expected period has no measurement."
    )


def _pdf_text(rec: Record) -> str:
    ctx = rec.context
    head = f"{ctx.get('policy_doc_id') or ''} v{ctx.get('policy_version') or '?'}"
    eff = f" (effective {ctx['policy_effective']})" if ctx.get("policy_effective") else ""
    v = rec.values
    if rec.doc_kind == "policy_meta":
        bits = [
            f"Policy document '{v.get('title')}'",
            f"ID {v.get('doc_id', 'unknown')}",
            f"version {v.get('version', 'unknown')}",
            f"effective {v.get('effective_date') or v.get('effective') or 'unknown'}",
        ]
        if v.get("owner"):
            bits.append(f"owner {v['owner']}")
        txt = ", ".join(bits) + "."
        if v.get("applies_to"):
            txt += f" Applies to: {v['applies_to']}"
        if v.get("standards_referenced"):
            txt += f" References: {', '.join(v['standards_referenced'])}."
        pre = v.get("preamble") or ""
        if v.get("applies_to") and v["applies_to"] in pre:
            pre = pre.split(v["applies_to"], 1)[1]
        return txt + (f" {pre.strip()}" if pre.strip() else "")
    cid = f"clause {v['clause_id']} " if v.get("clause_id") else ""
    if rec.doc_kind == "policy_table":
        return f"{head}{eff} {cid}{v.get('title')} - table:\n{v.get('text')}"
    return f"{head}{eff} {cid}{v.get('title')}: {v.get('text')}"


def render(rec: Record, scfg: dict) -> str:
    if rec.source_type == "pdf":
        text = _pdf_text(rec)
    elif rec.doc_kind == "gap":
        text = _gap_text(rec, scfg)
    elif rec.parent_ref is None and (scfg.get("text") or {}).get("template"):
        tpl = _compile(scfg["text"]["template"])
        text = tpl.render(v=rec.values, d=rec.extra.get("derived", {}), r=rec.extra.get("refs", {}), t=rec.times, ctx=rec.context)
    else:
        text = _generic(rec, scfg.get("id_field"))
    if rec.doc_kind == "policy_table":
        text = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines() if ln.strip())
    else:
        text = re.sub(r"\s+", " ", text).strip()
    return text + _dq_sentence(rec)
