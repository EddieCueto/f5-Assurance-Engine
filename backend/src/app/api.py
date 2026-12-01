from __future__ import annotations

import re
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import embed, jobs, store
from .config import DATA_DIR, STATE_DIR
from .loaders import supported_extensions
from .pipeline import discover
from .state import get_state

router = APIRouter()
ID_IN_QUERY = re.compile(r"\b[A-Za-z]{1,10}(?:-[A-Za-z]{1,10})*-\d+\b")
UPLOAD_DIR = STATE_DIR / "uploads"


def _ts(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.timestamp()


def _as_of(s: Optional[str]) -> date:
    from . import asof
    from .config import DATA_DIR

    return date.fromisoformat(s) if s else asof.resolve(DATA_DIR)[0]


@router.get("/health")
def health() -> JSONResponse:
    """200 only when the mounted dataset has been fully evaluated and Qdrant is reachable; 503 otherwise."""
    from . import bootstrap
    from .intensity import model as im

    bs = {k: v for k, v in bootstrap.status.items() if not k.startswith("_")}
    out: dict[str, Any] = {
        "status": "ok" if bs["ready"] else ("failed" if bs["phase"] == "failed" else "initializing"),
        "bootstrap": bs,
        "supported_extensions": supported_extensions(),
    }
    if bs.get("job_id"):
        j = get_state().job_get(bs["job_id"]) or {}
        out["progress"] = (j.get("log") or [])[-1:]
    try:
        out["qdrant_documents"] = store.count()
    except Exception as e:
        out["status"], out["qdrant_error"] = "degraded", str(e)
    out["intensity_model"] = im._scorer.name if im._scorer else "not loaded"
    from .intensity import ensemble

    out["intensity_ensemble"] = ensemble.stats
    from . import assurance

    a = assurance.latest
    out["assessment"] = (
        None
        if a is None
        else {"assessment_id": a["assessment_id"], "as_of": a["as_of"], "inputs_sha256": a["inputs_sha256"], **a["summary"]}
    )
    from .llm import jobs as llm_jobs

    out["llm"] = {k: llm_jobs.status.get(k) for k in ("state", "mode", "model", "done", "total")}  # informational only
    out["embedding_model"] = embed.EMBED_MODEL if embed._model else "not loaded"
    return JSONResponse(out, status_code=200 if out["status"] == "ok" else 503)


class PathIngest(BaseModel):
    path: str = Field(default=str(DATA_DIR), description="file or directory inside the mounted data dir")
    as_of: Optional[str] = Field(
        default=None, description="reference date (YYYY-MM-DD) for expiry/age facts; default: the data's snapshot date"
    )


@router.post("/ingest/path")
def ingest_path(req: PathIngest) -> dict[str, Any]:
    p = Path(req.path).resolve()
    roots = [DATA_DIR.resolve(), UPLOAD_DIR.resolve()]
    base = next((r for r in roots if p == r or r in p.parents), None)
    if base is None or not p.exists():
        raise HTTPException(400, f"path must exist inside {DATA_DIR} or the upload area")
    files = discover(p, base)
    if not files:
        raise HTTPException(400, "no files found")
    return {"job_id": jobs.submit(files, _as_of(req.as_of)), "files": [s for _, s in files]}


@router.post("/ingest")
async def ingest_upload(files: list[UploadFile] = File(...), as_of: Optional[str] = Form(None)) -> dict[str, Any]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = re.sub(r"[^\w.\-]+", "_", Path(f.filename or "upload").name)
        dest = UPLOAD_DIR / name
        dest.write_bytes(await f.read())
        saved.append((dest, f"uploads/{name}"))
    return {"job_id": jobs.submit(saved, _as_of(as_of)), "files": [s for _, s in saved]}


@router.get("/jobs")
def list_jobs() -> list[dict]:
    return get_state().jobs()


@router.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    j = get_state().job_get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return j


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    doc_kind: Optional[list[str]] = None
    source_file: Optional[list[str]] = None
    record_type: Optional[list[str]] = None
    entities: Optional[dict[str, list[str]]] = Field(default=None, description='e.g. {"service": ["SVC-026"]}')
    dq_codes: Optional[list[str]] = None
    policy_doc_id: Optional[str] = None
    policy_version: Optional[str] = None
    min_intensity: Optional[float] = None
    needs_review: Optional[bool] = Field(
        default=None, description="only documents whose RF and neural scores disagree (true) / agree (false)"
    )
    time_from: Optional[str] = None
    time_to: Optional[str] = None
    valid_at: Optional[str] = Field(default=None, description="only documents valid at this instant (exceptions, policy versions)")
    recency_half_life_days: Optional[float] = Field(default=None, description="apply exponential recency decay")
    as_of: Optional[str] = None
    intensity_weight: float = Field(default=0.3, ge=0, le=1, description="0 = pure relevance, 1 = fully intensity-scaled")
    include_fields: bool = False


@router.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    flt = store.build_filter(
        {
            "doc_kind": req.doc_kind,
            "source_file": req.source_file,
            "record_type": req.record_type,
            "entities": req.entities,
            "dq_codes": req.dq_codes,
            "policy_doc_id": req.policy_doc_id,
            "policy_version": req.policy_version,
            "min_intensity": req.min_intensity,
            "needs_review": req.needs_review,
            "time_from_ts": _ts(req.time_from),
            "time_to_ts": _ts(req.time_to),
            "valid_at_ts": _ts(req.valid_at),
        }
    )
    t0 = time.time()
    ids = sorted({m.upper() for m in ID_IN_QUERY.findall(req.query)})
    cand = store.hybrid_query(embed.embed_query(req.query), embed.sparse_query(req.query), flt, max(50, req.top_k * 5), ids)
    now_ts = _ts(req.as_of) or time.time()
    results = []
    for p in cand:
        pl = p.payload
        intensity = float(pl.get("intensity") or 0)
        decay = 1.0
        if req.recency_half_life_days and pl.get("event_ts"):
            decay = embed.recency_decay((now_ts - pl["event_ts"]) / 86400, req.recency_half_life_days)
        id_match = bool(ids) and bool(set(ids) & set((pl.get("entities") or {}).get("mentions", [])))
        final = p.score * ((1 - req.intensity_weight) + req.intensity_weight * intensity) * decay * (1.5 if id_match else 1.0)
        item = {
            "doc_id": pl["doc_id"],
            "score": round(final, 6),
            "relevance": round(p.score, 6),
            "intensity": intensity,
            "recency_decay": round(decay, 4),
            "text": pl["text"],
            "source_ref": pl["source_ref"],
            "doc_kind": pl["doc_kind"],
            "event_time": pl.get("event_time"),
            "time_confidence": pl.get("time_confidence"),
            "entities": pl.get("entities"),
            "dq_codes": pl.get("dq_codes"),
            "needs_review": bool(pl.get("needs_review")),
            "ensemble": (pl.get("intensity_source") or {}).get("ensemble"),
        }
        if req.include_fields:
            item["fields"] = pl.get("fields")
        results.append(item)
    results.sort(key=lambda r: r["score"], reverse=True)
    return {"query": req.query, "took_ms": int((time.time() - t0) * 1000), "results": results[: req.top_k]}


@router.get("/documents/{doc_id:path}")
def document(doc_id: str) -> dict:
    d = store.get(doc_id)
    if not d:
        raise HTTPException(404, "unknown document")
    return d


@router.get("/sources")
def sources() -> list[dict]:
    return get_state().sources()


@router.get("/sources/{source:path}/quality")
def quality(source: str) -> dict:
    r = get_state().report(source)
    if r is None:
        raise HTTPException(404, "unknown source")
    return r


@router.delete("/sources/{source:path}")
def delete_source(source: str) -> dict:
    store.delete_source(source)
    get_state().delete_source(source)
    return {"deleted": source}


@router.get("/registries/{name}")
def registry(name: str) -> dict:
    regs = get_state().registries()
    if name not in regs:
        raise HTTPException(404, "unknown registry")
    return regs[name]


class Feedback(BaseModel):
    doc_id: str
    label: float = Field(ge=0, le=1, description="human intensity/importance label 0..1")
    note: Optional[str] = None


@router.post("/intensity/feedback")
def feedback(fb: Feedback) -> dict:
    d = store.get(fb.doc_id)
    if not d:
        raise HTTPException(404, "unknown document")
    n = get_state().add_feedback(d["doc_id"], d["text"], fb.label, fb.note)
    return {"stored": True, "feedback_count": n}


@router.post("/evaluate")
def reevaluate() -> JSONResponse:
    """Full re-evaluation of the mounted data now (same as startup): refits the intensity ensemble with the
    latest human labels. /health returns 503 until it finishes."""
    from . import bootstrap

    started = bootstrap.request_reevaluation("requested via API")
    return JSONResponse(
        {"started": started, "detail": None if started else "an evaluation is already running"}, status_code=202 if started else 409
    )


@router.get("/intensity/review")
def review_queue(limit: int = 50) -> dict:
    """Documents whose Random Forest and neural scores disagree beyond ENSEMBLE_THRESHOLD, largest gap first.
    Label them via POST /intensity/feedback; labels are used on the next full evaluation."""
    from qdrant_client import models as qm

    from .intensity import ensemble

    flt = qm.Filter(must=[qm.FieldCondition(key="needs_review", match=qm.MatchValue(value=True))])
    docs = store.scroll(flt, limit=100_000)
    labelled = {fb["doc_id"]: fb["label"] for fb in get_state().feedback()}
    items = []
    for d in docs:
        e = (d.get("intensity_source") or {}).get("ensemble") or {}
        items.append(
            {
                "doc_id": d["doc_id"],
                "record_type": d["record_type"],
                "source_ref": d["source_ref"],
                "text": d["text"],
                "intensity": d.get("intensity"),
                "rf": e.get("rf"),
                "nn_cal": e.get("nn_cal"),
                "nn_raw": e.get("nn_raw"),
                "diff": e.get("diff"),
                "human_label": labelled.get(d["doc_id"]),
            }
        )
    items.sort(key=lambda x: -(x["diff"] or 0))
    return {"threshold_points": ensemble.THRESHOLD, "total": len(items), "items": items[: max(0, limit)]}


@router.post("/intensity/reload")
def reload_model() -> dict:
    from .intensity.model import get_scorer

    return {"model": get_scorer(reload=True).name}
