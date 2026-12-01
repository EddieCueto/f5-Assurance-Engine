"""Assurance API: posture, requirement catalogue, findings with evidence, coverage, exceptions, assessments.
Always the assessment of the current evaluation (503 while an evaluation is running)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from . import assurance, store
from .state import get_state

router = APIRouter(prefix="/assurance", tags=["assurance"])
DEFAULT_FINDINGS = ["non_compliant", "insufficient_evidence", "observation", "accepted_risk"]


def _latest() -> dict[str, Any]:
    rec = assurance.latest
    if rec is None:
        raise HTTPException(503, "no assessment yet: the data is being evaluated")
    return rec


def _head(rec: dict) -> dict:
    return {
        "assessment_id": rec["assessment_id"],
        "as_of": rec["as_of"],
        "created_at": rec["created_at"],
        "policies": rec["inputs"]["policies"],
    }


@router.get("/posture")
def posture() -> dict:
    """Compliance posture: counts by status, per requirement (binding), per entity, per tier."""
    rec = _latest()
    return {**_head(rec), "summary": rec["summary"], **rec["posture"], "incident_links": incident_links(rec)}


def incident_links(rec: dict) -> dict[str, Any]:
    """Incident -> clause links a human accepted (Part B), with the rule verdicts they sit next to.
    Annotations only: they never change a verdict or the counts above."""
    from .llm import jobs

    sug = jobs.snapshot()
    acc = [s for s in sug if (s.get("review") or {}).get("decision") == "accept" and s.get("clause")]
    links = [
        {
            "id": s["id"],
            "incident": s["incident"],
            "entity": s["entity"],
            "clause": s["clause"],
            "text": s["text"],
            "state": s["state"],
            "weakness": (s.get("llm") or {}).get("weakness"),
            "rule_statuses": sorted({v["status"] for v in s.get("rule_verdicts") or []}),
            "weakness_candidate": s["weakness_candidate"],
            "review": s["review"],
        }
        for s in acc
    ]
    by_entity: dict[str, list] = {}
    by_clause: dict[str, int] = {}
    for x in links:
        by_entity.setdefault(x["entity"], []).append({"incident": x["incident"], "clause": x["clause"], "id": x["id"]})
        by_clause[x["clause"]] = by_clause.get(x["clause"], 0) + 1
    pending = sum(1 for s in sug if s.get("clause") and s.get("review") is None and s["state"] in ("corroborated", "needs_review"))
    return {
        "job": {k: jobs.status.get(k) for k in ("state", "done", "total")},
        "accepted": links,
        "by_entity": by_entity,
        "by_clause": by_clause,
        "awaiting_review": pending,
    }


@router.get("/matrix")
def matrix() -> dict:
    """Service x requirement grid: the status (and verdict id) of every (entity, binding) pair."""
    rec = _latest()
    bindings = sorted({v["binding"] for v in rec["verdicts"]})
    rows: dict[str, dict] = {}
    for v in rec["verdicts"]:
        r = rows.setdefault(v["entity"], {"entity": v["entity"], "name": v["entity_name"], "tier": v["entity_tier"], "cells": {}})
        r["cells"][v["binding"]] = {"status": v["status"], "id": v["id"]}
    order = {e["entity"]: i for i, e in enumerate(rec["posture"]["by_entity"])}
    return {**_head(rec), "bindings": bindings, "rows": sorted(rows.values(), key=lambda r: order.get(r["entity"], 1e9))}


@router.get("/requirements")
def requirements() -> dict:
    """Requirement catalogue of the policy in force, each with how it is tested (bound / applied / manual ...)."""
    rec = _latest()
    st = rec["requirement_status"]
    return {**_head(rec), "requirements": [{**q, **st.get(q["id"], {})} for q in rec["catalogue"]["requirements"]]}


def _brief(v: dict) -> dict:
    return {
        k: v.get(k)
        for k in (
            "id",
            "binding",
            "clause",
            "entity",
            "entity_name",
            "entity_tier",
            "status",
            "underlying_status",
            "severity",
            "severity_basis",
            "explanation",
        )
    } | {
        "requirement": (v.get("requirement") or {}).get("id"),
        "reason": (v.get("reasons") or [""])[0],
        "evidence_count": len(v.get("evidence") or []),
        "exception": (v.get("exception") or {}).get("id"),
    }


@router.get("/findings")
def findings(
    status: Optional[str] = Query(None, description="comma list; default: everything except compliant/not_applicable"),
    clause: Optional[str] = None,
    binding: Optional[str] = None,
    entity: Optional[str] = None,
    tier: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = 1000,
) -> dict:
    rec = _latest()
    want = status.split(",") if status else DEFAULT_FINDINGS
    out = [
        v
        for v in rec["verdicts"]
        if v["status"] in want
        and (not clause or v["clause"] == clause)
        and (not binding or v["binding"] == binding)
        and (not entity or v["entity"] == entity)
        and (not tier or v["entity_tier"] == tier)
        and (not severity or v.get("severity") in severity.split(","))
    ]
    order = ["non_compliant", "insufficient_evidence", "observation", "accepted_risk", "compliant", "not_applicable"]
    sev = ["critical", "high", "medium", "low"]
    out.sort(
        key=lambda v: (
            sev.index(v["severity"]) if v.get("severity") in sev else len(sev),
            order.index(v["status"]),
            v["entity_tier"] or "T9",
            v["binding"],
            v["entity"],
        )
    )
    return {**_head(rec), "total": len(out), "findings": [_brief(v) for v in out[: max(0, limit)]]}


@router.get("/findings/{finding_id:path}")
def finding(finding_id: str) -> dict:
    """One verdict with everything that explains it: requirement sentence, cited conditions, policy values and
    where they came from, interpretation, exception, and the evidence documents themselves."""
    rec = _latest()
    v = next((x for x in rec["verdicts"] if x["id"] == finding_id), None)
    if v is None:
        raise HTTPException(404, "unknown finding")
    docs = []
    for e in v.get("evidence") or []:
        d = store.get(e["doc_id"])
        docs.append(
            {
                **e,
                "document": None
                if d is None
                else {k: d.get(k) for k in ("doc_id", "text", "raw", "fields", "dq_flags", "event_time", "source_file", "intensity")},
            }
        )
    exc_doc = store.get(v["exception"]["doc_id"]) if v.get("exception") else None
    return {
        **_head(rec),
        "finding": {**v, "evidence": docs},
        "exception_document": exc_doc,
        "assessment": {"inputs_sha256": rec["inputs_sha256"], "verdicts_sha256": rec["verdicts_sha256"]},
    }


@router.get("/coverage")
def coverage() -> dict:
    rec = _latest()
    return {**_head(rec), "coverage": rec["coverage"]}


@router.get("/exceptions")
def exceptions() -> dict:
    rec = _latest()
    applied: dict[str, list[str]] = {}
    for v in rec["verdicts"]:
        if v.get("exception"):
            applied.setdefault(v["exception"]["id"], []).append(v["id"])
    return {**_head(rec), "exceptions": [{**x, "applied_to": applied.get(x["id"], [])} for x in rec["exceptions"]]}


@router.get("/forecast")
def forecast(weeks: int = Query(8, ge=1, le=26, description="horizon in weeks from the snapshot date")) -> dict:
    """Deep dive (Option 1): what is likely to breach in the next N weeks if nothing changes.
    `scheduled`: date-driven, certain unless someone acts (same rules re-run on future dates).
    `telemetry`: RS-9 controls, probability with uncertainty, plus the backtest that validates it."""
    from .forecast import service

    _latest()
    res = service.get(weeks)
    if res is None:
        raise HTTPException(503, "no assessment yet")
    return res


@router.get("/assessments")
def assessments() -> dict:
    cur = assurance.latest["assessment_id"] if assurance.latest else None
    return {"current": cur, "assessments": get_state().assessments()}


@router.get("/assessments/{aid}")
def assessment(aid: str) -> dict:
    """Full assessment record (inputs with hashes, catalogue, every verdict with evidence) - exportable as JSON."""
    rec = get_state().assessment(aid)
    if rec is None:
        raise HTTPException(404, "unknown assessment")
    return rec
