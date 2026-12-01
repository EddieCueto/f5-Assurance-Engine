"""Assessment: catalogue + bindings + checks -> one verdict per (requirement binding, entity), with exceptions
applied, coverage computed and posture rolled up. Pure function of the evaluated documents, the policy in force,
the bindings file and as_of.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any, Optional

import yaml

from ..loaders.base import SourceBatch
from . import catalogue as cat
from . import explain
from .checks import (
    ACCEPTED_RISK,
    FAILING,
    INSUFFICIENT,
    NON_COMPLIANT,
    NOT_APPLICABLE,
    OBSERVATION,
    SEVERITY,
    TEMPLATES,
    Ctx,
    Result,
    as_date,
)

BINDINGS_PATH = Path(os.environ.get("REQUIREMENTS_CONFIG", Path(__file__).resolve().parents[3] / "config" / "requirements.yaml"))


def load_bindings(path: Path | None = None) -> dict[str, Any]:
    with open(path or BINDINGS_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------- requirement / value resolution
def find_requirement(reqs: list[dict], m: dict) -> Optional[dict]:
    for q in reqs:
        if (
            q["clause"] == m.get("clause")
            and q["kind"] != "table_row"
            and m.get("contains", "").lower() in re.sub(r"\s+", " ", q["text"]).lower()
        ):
            return q
    return None


def resolve_value(spec: Any, req: dict, reqs: list[dict]) -> tuple[Optional[dict], Optional[str]]:
    """{from_policy: {unit, match?}} -> threshold dict with provenance, or (None, reason)."""
    if not (isinstance(spec, dict) and "from_policy" in spec):
        return None, "binding values must come from the policy (from_policy)"
    fp = spec["from_policy"] or {}
    src = find_requirement(reqs, fp["match"]) if fp.get("match") else req
    if src is None:
        return None, f"policy sentence not found: {fp['match']}"
    cands = [t for t in src["thresholds"] if not fp.get("unit") or t.get("unit") == fp["unit"]]
    if not cands:
        return None, f"no '{fp.get('unit')}' value in {src['id']}: \"{src['text']}\""
    t = cands[int(fp.get("index", 0))] if len(cands) > int(fp.get("index", 0)) else cands[0]
    return {
        "op": t["op"],
        "value": t["value"],
        "unit": t.get("unit"),
        "source": {
            "requirement": src["id"],
            "text": src["text"],
            "phrase": t.get("phrase"),
            "source_ref": src["source_ref"],
            "policy": f"{src['policy']['doc_id']} v{src['policy']['version']}",
        },
    }, None


def resolve_params(params: dict, req: dict, reqs: list[dict]) -> tuple[dict, dict, list[str]]:
    """Deep-resolve every from_policy reference. Returns (resolved params, provenance, problems)."""
    prov, problems = {}, []

    def walk(x, path):
        if isinstance(x, dict) and "from_policy" in x:
            v, err = resolve_value(x, req, reqs)
            if err:
                problems.append(f"{path}: {err}")
                return None
            prov[path] = v
            return v
        if isinstance(x, dict):
            return {k: walk(v, f"{path}.{k}" if path else k) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(x)]
        return x

    return walk(copy.deepcopy(params), ""), prov, problems


# ---------------------------------------------------------------- scope
def scope_for(binding: dict, req: dict, reqs: list[dict]) -> dict:
    s = binding.get("scope")
    if not s:
        return req["scope"] if req else {}
    if s.get("same_as"):
        other = find_requirement(reqs, s["same_as"])
        return other["scope"] if other else {}
    return s


def in_scope(entity: Any, scope: dict, base: dict) -> tuple[bool, str]:
    f = entity.fields or {}
    if base and f.get(base["field"]) != base["eq"]:
        return False, f"{base['field']} = {f.get(base['field'])} (standard applies to {base['eq']})"
    if scope.get("all"):
        return True, ""
    if scope.get("tiers") and f.get("tier") not in scope["tiers"]:
        return False, f"tier {f.get('tier')} not in scope ({', '.join(scope['tiers'])})"
    if scope.get("data_classification") and f.get("data_classification") not in scope["data_classification"]:
        return False, f"data classification {f.get('data_classification')} not in scope ({', '.join(scope['data_classification'])})"
    return True, ""


# ---------------------------------------------------------------- exceptions (RS-8 style validity)
def evaluate_exceptions(cfg: dict, ctx: Ctx, clauses: set[str]) -> list[dict]:
    out = []
    for d in ctx.by_type.get(cfg["record_type"], []):
        if d.doc_kind != "record":
            continue
        f = d.fields or {}
        problems = []
        ent = f.get(cfg["entity_field"])
        if ent not in ctx.entities:
            problems.append(f"{ent} is not in the inventory (void)")
        if not f.get(cfg["approver_field"]):
            problems.append("no named approver")
        if cfg.get("pending_field") and f.get(cfg["pending_field"]):
            problems.append("marked as pending approval")
        exp = as_date(f.get(cfg["expires_field"]))
        if exp is None:
            problems.append("no valid expiry date")
        elif exp < ctx.as_of:
            problems.append(f"expired on {exp}")
        clause = f.get(cfg["clause_field"])
        if clause not in clauses:
            problems.append(f"refers to unknown clause {clause!r}")
        out.append(
            {
                "id": f.get(cfg["id_field"]) or d.source_ref,
                "doc_id": d.id,
                "source_ref": d.source_ref,
                "entity": ent,
                "clause": clause,
                "approved_by": f.get(cfg["approver_field"]),
                "approved_on": f.get(cfg.get("approved_on_field", "")),
                "expires_on": f.get(cfg["expires_field"]),
                "valid": not problems,
                "problems": problems,
                "rule": cfg.get("clause"),
            }
        )
    return out


# ---------------------------------------------------------------- main
def assess(docs: list, batches: Iterable[SourceBatch], as_of: date, bindings: Optional[dict] = None) -> dict[str, Any]:
    batches = list(batches)
    catalogue = cat.build(batches, as_of)
    bindings = bindings if bindings is not None else load_bindings()
    by_type: dict[str, list] = {}
    for d in docs:
        by_type.setdefault(d.record_type, []).append(d)

    verdicts, req_status, exceptions, coverage, problems = [], {}, [], [], []
    for pol in catalogue["policies"]:
        std = next((s for s in bindings.get("standards", []) if s.get("policy") == pol["doc_id"]), None)
        reqs = [q for q in catalogue["requirements"] if q["policy"] == pol]
        for q in reqs:
            req_status[q["id"]] = {"status": "manual", "bindings": [], "cited_by": []}
        if std is None:
            problems.append(f"no bindings for policy {pol['doc_id']}: all its requirements are manual")
            continue
        ent_cfg = std["entities"]
        key = std.get("evidence_key", ent_cfg["key"])
        entities = {
            (d.fields or {}).get(ent_cfg["key"]): d
            for d in by_type.get(ent_cfg["record_type"], [])
            if d.doc_kind == "record" and (d.fields or {}).get(ent_cfg["key"])
        }
        period_start = as_date(pol["effective_date"]) if std.get("series_period_start") == "policy_effective" else None
        ctx = Ctx(
            as_of=as_of,
            evidence_key=key,
            entities=entities,
            tier_field=ent_cfg.get("tier_field", "tier"),
            tier_rank={t: i for i, t in enumerate(ent_cfg.get("tier_order", []))},
            by_type=by_type,
            period_start=period_start,
        )
        base = ent_cfg.get("in_scope")

        for bd in std.get("by_design", []):
            q = find_requirement(reqs, bd["match"])
            if q:
                req_status[q["id"]].update(status="by_design", note=bd.get("note"))

        # expand bindings (table-row bindings -> one per row)
        expanded = []
        for b in std.get("bindings", []):
            m = b["match"]
            if m.get("table_rows"):
                rows = [q for q in reqs if q["clause"] == m["clause"] and q["kind"] == "table_row"]
                if m.get("row"):  # a single row (drafted bindings)
                    rows = [q for q in rows if q["row_key"] == m["row"]]
                if not rows:
                    problems.append(f"{b['id']}: no table rows found in {m['clause']}")
                for q in rows:
                    expanded.append((f"{b['id']}[{q['row_key']}]", b, q))
            else:
                expanded.append((b["id"], b, find_requirement(reqs, m)))

        for bid, b, q in expanded:
            cites = [c for c in (find_requirement(reqs, cm) for cm in b.get("cites", [])) if c]
            for c in cites:
                if req_status[c["id"]]["status"] == "manual":
                    req_status[c["id"]]["status"] = "applied"
                req_status[c["id"]]["cited_by"].append(bid)
            unresolved = []
            if q is None:
                unresolved.append(f"requirement sentence not found in the policy in force: {b['match']}")
                params, prov = {}, {}
            else:
                params, prov, unresolved = resolve_params(b.get("params", {}), q, reqs)
                if b["match"].get("table_rows"):  # the row's own threshold + its key
                    params["control"] = q["row_key"]
                    params["threshold"] = {**q["thresholds"][0]}
                    prov["threshold"] = {
                        **q["thresholds"][0],
                        "source": {
                            "requirement": q["id"],
                            "text": q["text"],
                            "source_ref": q["source_ref"],
                            "policy": f"{pol['doc_id']} v{pol['version']}",
                        },
                    }
                rs = req_status[q["id"]]
                rs["bindings"].append(bid)
                rs["status"] = "unresolved" if unresolved else ("bound" if rs["status"] != "unresolved" else "unresolved")
                if unresolved:
                    rs["problems"] = unresolved
            scope = scope_for(b, q, reqs) if q else {"all": True}
            extra_scope = None
            if q is not None and b.get("scope_phrases"):
                for phrase, cond in b["scope_phrases"].items():
                    if phrase.lower() in q["text"].lower():
                        extra_scope = cond
            keys = list(entities)
            if b["check"] == "registered":
                keys += sorted(
                    {(d.fields or {}).get(key) for d in by_type.get(b["params"]["running_record_type"], []) if d.doc_kind == "record"}
                    - set(entities)
                    - {None}
                )
            cov = {"binding": bid, "requirement": q["id"] if q else None, "in_scope": 0, "with_evidence": 0, "missing": []}
            for k in keys:
                ent = entities.get(k)
                ok, why = (True, "") if ent is None else in_scope(ent, scope, base)
                if ok and extra_scope:
                    rdocs = [d for d in ctx.docs(extra_scope["record_type"], k) if d.doc_kind == "record"]
                    v = (rdocs[0].fields or {}).get(extra_scope["field"]) if rdocs else None
                    if v != extra_scope["eq"]:
                        ok, why = False, f"{extra_scope['field']} = {v} (scope: {q['row'].get('Scope') if q and q.get('row') else ''})"
                if not ok:
                    res = Result(NOT_APPLICABLE, [why])
                elif unresolved:
                    res = Result(INSUFFICIENT, ["cannot be assessed: " + "; ".join(unresolved)])
                else:
                    try:
                        res = TEMPLATES[b["check"]](ctx, k, params)
                    except Exception as e:  # a broken check must be visible, never silently compliant
                        res = Result(INSUFFICIENT, [f"check error: {type(e).__name__}: {e}"])
                if res.status != NOT_APPLICABLE:
                    cov["in_scope"] += 1
                    if res.evidence:
                        cov["with_evidence"] += 1
                    else:
                        cov["missing"].append({"entity": k, "reason": "; ".join(res.reasons)})
                verdicts.append(
                    {
                        "_binding": b,
                        "_entity": ent,
                        "id": f"{bid}|{k}",
                        "binding": bid,
                        "check": b["check"],
                        "entity": k,
                        "entity_tier": ctx.tier(k),
                        "entity_name": (ent.fields or {}).get("name") if ent else None,
                        "clause": q["clause"] if q else b["match"].get("clause"),
                        "requirement": {"id": q["id"], "text": q["text"], "source_ref": q["source_ref"]} if q else None,
                        "cites": [{"id": c["id"], "text": c["text"]} for c in cites],
                        "interpretation": b.get("interpretation"),
                        "status": res.status,
                        "reasons": res.reasons,
                        "evidence": res.evidence,
                        "measured": res.measured,
                        "params": prov,
                        "policy": {k2: pol[k2] for k2 in ("doc_id", "version", "effective_date")},
                        "exception": None,
                    }
                )
            coverage.append(cov)

        if std.get("exceptions"):
            ex_cfg = std["exceptions"]
            exs = evaluate_exceptions(ex_cfg, ctx, {q["clause"] for q in reqs})
            exceptions += exs
            for q in reqs:
                if q["clause"] == ex_cfg.get("clause") and req_status[q["id"]]["status"] == "manual":
                    req_status[q["id"]]["status"] = "applied"
                    req_status[q["id"]]["cited_by"].append("exceptions")
            for v in verdicts:
                if v["status"] not in ex_cfg.get("applies_to", [NON_COMPLIANT, OBSERVATION]):
                    continue
                for x in exs:
                    if x["entity"] == v["entity"] and x["clause"] == v["clause"]:
                        if x["valid"]:
                            v["exception"] = {**x, "applied": True}
                            v["underlying_status"], v["status"] = v["status"], ACCEPTED_RISK
                            v["reasons"] = v["reasons"] + [
                                f"accepted risk: exception {x['id']} approved by {x['approved_by']}, expires {x['expires_on']}"
                            ]
                            break
                        v.setdefault("exceptions_rejected", []).append(
                            {"id": x["id"], "problems": x["problems"], "source_ref": x["source_ref"]}
                        )

        for v in verdicts:  # after exceptions: severity + plain-English wording (both config-driven)
            if "_binding" in v:
                v["severity"], v["severity_basis"] = explain.severity(v, std.get("severity"))
                v["explanation"] = explain.explain(v, v.pop("_binding"), v.pop("_entity"))

    return {
        "catalogue": catalogue,
        "requirement_status": req_status,
        "verdicts": verdicts,
        "exceptions": exceptions,
        "coverage": coverage,
        "posture": posture(verdicts),
        "problems": problems,
    }


def worst(statuses: Iterable[str]) -> str:
    st = set(statuses)
    return next((s for s in SEVERITY if s in st), NOT_APPLICABLE)


def posture(verdicts: list[dict]) -> dict[str, Any]:
    counts = {s: 0 for s in SEVERITY}
    by_binding: dict[str, dict] = {}
    by_entity: dict[str, dict] = {}
    for v in verdicts:
        counts[v["status"]] += 1
        b = by_binding.setdefault(
            v["binding"],
            {
                "binding": v["binding"],
                "clause": v["clause"],
                "requirement": (v["requirement"] or {}).get("id"),
                "text": (v["requirement"] or {}).get("text"),
                "counts": {s: 0 for s in SEVERITY},
            },
        )
        b["counts"][v["status"]] += 1
        e = by_entity.setdefault(
            v["entity"], {"entity": v["entity"], "tier": v["entity_tier"], "name": v["entity_name"], "statuses": [], "failing": []}
        )
        e["statuses"].append(v["status"])
        if v["status"] in FAILING:
            e["failing"].append(
                {
                    "binding": v["binding"],
                    "status": v["status"],
                    "reason": v["reasons"][0] if v["reasons"] else "",
                    "severity": v.get("severity"),
                    "explanation": v.get("explanation"),
                }
            )
    for b in by_binding.values():
        b["status"] = worst(s for s, n in b["counts"].items() if n)
    ents = []
    for e in by_entity.values():
        e["status"] = worst(e.pop("statuses"))
        e["would_fail_audit"] = bool(e["failing"])
        ents.append(e)
    ents.sort(key=lambda e: (SEVERITY.index(e["status"]), e["tier"] or "T9", e["entity"]))
    failing = [e for e in ents if e["would_fail_audit"]]
    by_severity: dict[str, int] = {}
    for v in verdicts:
        if v.get("severity") and v["status"] != ACCEPTED_RISK:
            by_severity[v["severity"]] = by_severity.get(v["severity"], 0) + 1
    return {
        "counts": counts,
        "verdicts": len(verdicts),
        "by_severity": by_severity,
        "entities": len(ents),
        "entities_failing": len(failing),
        "by_tier": {
            t: {
                "entities": sum(1 for e in ents if (e["tier"] or "unregistered") == t),
                "failing": sum(1 for e in failing if (e["tier"] or "unregistered") == t),
            }
            for t in sorted({e["tier"] or "unregistered" for e in ents})
        },
        "by_requirement": sorted(by_binding.values(), key=lambda b: b["binding"]),
        "by_entity": ents,
    }
