"""Part B (incident -> clause suggestions) and B2 (drafted rule bindings) API. Everything here is advisory:
AI suggestions and drafts never change verdicts or requirements.yaml."""

from __future__ import annotations

import copy
import threading
from collections import Counter
from datetime import UTC
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import assurance
from .llm import jobs
from .state import get_state

router = APIRouter(tags=["ai-assist"])


class Review(BaseModel):
    decision: str = Field(pattern="^(accept|reject)$")
    note: Optional[str] = Field(None, max_length=1000)


def _need_assessment() -> dict:
    if assurance.latest is None or assurance.context is None:
        raise HTTPException(503, "no assessment yet: the data is being evaluated")
    return assurance.latest


# ---------------------------------------------------------------- Part B
@router.post("/llm/classify", status_code=202)
def classify(incident: Optional[str] = None) -> dict:
    """(Re)start background classification of incidents against the clauses of the policy in force."""
    rec = _need_assessment()
    jobs.start(assurance.context["docs"], rec, only=incident)
    return dict(jobs.status)


@router.get("/llm/status")
def llm_status() -> dict:
    return dict(jobs.status)


@router.get("/llm/suggestions")
def suggestions(
    state: Optional[str] = None,
    clause: Optional[str] = None,
    weakness: Optional[bool] = None,
    reviewed: Optional[bool] = None,
    limit: int = Query(200, ge=1, le=2000),
) -> dict:
    rows = jobs.snapshot()
    counts = Counter(s["state"] for s in rows)
    if state:
        rows = [s for s in rows if s["state"] in state.split(",")]
    if clause:
        rows = [s for s in rows if s.get("clause") == clause]
    if weakness is not None:
        rows = [s for s in rows if s["weakness_candidate"] == weakness]
    if reviewed is not None:
        rows = [s for s in rows if (s.get("review") is not None) == reviewed]
    rows.sort(key=lambda s: -(s.get("intensity") or 0))
    return {"status": dict(jobs.status), "counts": dict(counts), "total": len(rows), "suggestions": rows[:limit]}


@router.post("/llm/suggestions/{sid:path}/review")
def review_suggestion(sid: str, body: Review) -> dict:
    with jobs._lock:
        s = jobs.results.get(sid)
    if s is None:
        raise HTTPException(404, f"no current suggestion {sid}")
    r = get_state().save_llm_review(s["review_key"], body.decision, body.note)
    with jobs._lock:
        s["review"] = r
    return s


@router.delete("/llm/suggestions/{sid:path}/review")
def clear_review(sid: str) -> dict:
    """Withdraw a review (the suggestion goes back to awaiting review)."""
    with jobs._lock:
        s = jobs.results.get(sid)
    if s is None:
        raise HTTPException(404, f"no current suggestion {sid}")
    get_state().delete_llm_review(s["review_key"])
    with jobs._lock:
        s["review"] = None
    return s


@router.get("/assurance/weaknesses")
def weaknesses(include_unreviewed: bool = True) -> dict:
    """Control weakness candidates: verified incident->clause links where the rule verdict for that service is
    compliant / accepted_risk. Rejected links are excluded; unreviewed ones are labelled."""
    rows = [s for s in jobs.snapshot() if s["weakness_candidate"] and (s.get("review") or {}).get("decision") != "reject"]
    if not include_unreviewed:
        rows = [s for s in rows if (s.get("review") or {}).get("decision") == "accept"]
    by_clause = Counter(s["clause"] for s in rows)
    return {
        "status": dict(jobs.status),
        "by_clause": dict(by_clause),
        "total": len(rows),
        "weaknesses": [
            {
                k: s[k]
                for k in (
                    "id",
                    "incident",
                    "entity",
                    "clause",
                    "text",
                    "intensity",
                    "llm",
                    "candidates",
                    "checks",
                    "rule_verdicts",
                    "review",
                    "label",
                )
            }
            for s in rows
        ],
    }


# ---------------------------------------------------------------- Part B2
_draft_jobs: dict[str, dict] = {}
_dlock = threading.Lock()


def _hand_standard(doc_id: str) -> Optional[dict]:
    from .assurance.engine import load_bindings

    return next((s for s in load_bindings().get("standards", []) if s.get("policy") == doc_id), None)


def _public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


@router.post("/drafts/bindings", status_code=202)
def start_draft(policy: str, compare: bool = False, only: Optional[str] = None) -> dict:
    """Draft a `standards:` entry for a policy in force (background). `compare=true` hides the hand-written
    bindings of that policy and scores the draft against them (leave-one-out). `only` = comma-separated
    requirement ids (to draft a subset)."""
    rec = _need_assessment()
    if not any(p["doc_id"] == policy for p in rec["catalogue"]["policies"]):
        raise HTTPException(404, f"policy {policy} is not in force in the current evaluation")
    with _dlock:
        if (_draft_jobs.get(policy) or {}).get("state") == "running":
            raise HTTPException(409, "a draft for this policy is already running")
        job = _draft_jobs[policy] = {"state": "running", "progress": "starting", "policy": policy, "compare": compare}
    ctx = dict(assurance.context)

    def work():
        from .config import load_config
        from .llm import draft as dr

        try:
            d = dr.draft(
                policy,
                ctx,
                rec["catalogue"],
                load_config(),
                only=only.split(",") if only else None,
                progress=lambda m: job.update(progress=m),
            )
            if compare:
                hand = _hand_standard(policy)
                if hand:
                    official = copy.deepcopy(rec)
                    if only:  # compare only on the subset that was drafted
                        ids = set(only.split(","))
                        official["verdicts"] = [v for v in official["verdicts"] if (v.get("requirement") or {}).get("id") in ids]
                        reqs = [q for q in rec["catalogue"]["requirements"] if q["id"] in ids]
                        from .assurance.engine import find_requirement

                        hand = {
                            **hand,
                            "bindings": [
                                b
                                for b in hand["bindings"]
                                if b["match"].get("table_rows")
                                and any(q["clause"] == b["match"]["clause"] and q["kind"] == "table_row" for q in reqs)
                                or (not b["match"].get("table_rows") and find_requirement(reqs, b["match"]))
                            ],
                        }
                    d["comparison"] = dr.compare(d, hand, ctx, official)
            get_state().save_draft(policy, d)
            job.update(state="done", progress="done")
        except Exception as e:
            import logging

            logging.getLogger("llm.draft").exception("draft failed")
            job.update(state="failed", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True, name=f"draft-{policy}").start()
    return job


@router.get("/drafts/bindings/{doc_id}")
def get_draft(doc_id: str) -> dict:
    d = get_state().draft(doc_id)
    job = _draft_jobs.get(doc_id)
    if d is None:
        if job:
            return {"job": job}
        raise HTTPException(404, f"no draft for {doc_id}")
    return {"job": job, **_public(d)}


@router.delete("/drafts/bindings/{doc_id}")
def discard_draft(doc_id: str) -> dict:
    if (_draft_jobs.get(doc_id) or {}).get("state") == "running":
        raise HTTPException(409, "a draft for this policy is still running")
    get_state().delete_draft(doc_id)
    _draft_jobs.pop(doc_id, None)
    return {"discarded": doc_id}


@router.post("/drafts/bindings/{doc_id}/{binding}/review")
def review_binding(doc_id: str, binding: str, body: Review) -> dict:
    st = get_state()
    d = st.draft(doc_id)
    if d is None:
        raise HTTPException(404, f"no draft for {doc_id}")
    b = next((x for x in d["bindings"] if x["binding"]["id"] == binding), None)
    if b is None:
        raise HTTPException(404, f"no drafted binding {binding}")
    from datetime import datetime

    b["review"] = {"decision": body.decision, "note": body.note, "at": datetime.now(UTC).isoformat(timespec="seconds")}
    st.save_draft(doc_id, d)
    return b


@router.get("/drafts/bindings/{doc_id}/export.yaml", response_class=PlainTextResponse)
def export(doc_id: str) -> str:
    from .llm import draft as dr

    d = get_state().draft(doc_id)
    if d is None:
        raise HTTPException(404, f"no draft for {doc_id}")
    return dr.export_yaml(d)
