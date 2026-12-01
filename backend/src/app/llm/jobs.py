"""Background classification of incidents after each assessment (never blocks /health).
Most important incidents first; results are visible as they complete; a new evaluation cancels and restarts."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from datetime import UTC, datetime
from typing import Any, Optional

from . import classify as cl
from .runtime import ENABLED, get_runtime

log = logging.getLogger("llm.jobs")
AUTORUN = os.environ.get("LLM_AUTORUN", "on").lower() not in ("off", "0", "false")
MAX_INCIDENTS = int(os.environ.get("LLM_MAX_INCIDENTS") or 0)
INCIDENT_TYPES = [t.strip() for t in (os.environ.get("LLM_INCIDENT_TYPES") or "incident").split(",") if t.strip()]

_lock = threading.Lock()
_cancel = threading.Event()
_thread: Optional[threading.Thread] = None
status: dict[str, Any] = {"state": "idle", "enabled": ENABLED, "autorun": AUTORUN}
results: dict[str, dict] = {}  # suggestion id -> suggestion (current assessment only)


def review_key(s: dict) -> str:
    return f"{s['id']}|{s.get('clause') or 'none'}|{hashlib.sha256(s['text'].encode()).hexdigest()[:16]}"


def _attach_review(s: dict) -> dict:
    from ..state import get_state

    s["review_key"] = review_key(s)
    s["review"] = get_state().llm_review(s["review_key"])
    return s


def cancel() -> None:
    _cancel.set()
    t = _thread
    if t and t.is_alive():
        t.join(timeout=120)


def start(docs: list, assessment: dict, only: Optional[str] = None) -> bool:
    """Start (or restart) classification of the incident documents of this evaluation."""
    global _thread
    cancel()
    incidents = [d for d in docs if d.record_type in INCIDENT_TYPES and d.doc_kind == "record"]
    if only:
        incidents = [d for d in incidents if d.id == only or (d.fields or {}).get("incident_id") == only]
    incidents.sort(key=lambda d: -(d.intensity or 0))
    if MAX_INCIDENTS:
        incidents = incidents[:MAX_INCIDENTS]
    with _lock:
        _cancel.clear()
        if not only:
            results.clear()
        status.clear()
        status.update(
            state="running",
            enabled=ENABLED,
            autorun=AUTORUN,
            assessment_id=assessment["assessment_id"],
            total=len(incidents),
            done=0,
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
            model=get_runtime().name if ENABLED else None,
            nli_agreement=cl.NLI_AGREEMENT,
            agreement=cl.AGREEMENT,
            mode=f"llm+{cl.AGREEMENT}" if ENABLED else "nli_only",
        )
    ent_field = next((s.get("evidence_key") for s in _standards()), "service_id")

    def work():
        t0 = time.time()
        try:
            index = cl.ClauseIndex(assessment["catalogue"])
            for i, d in enumerate(incidents):
                if _cancel.is_set():
                    status["state"] = "cancelled"
                    return
                s = cl.classify(d, index, assessment, entity_field=ent_field, use_llm=ENABLED)
                s["assessment_id"] = assessment["assessment_id"]
                with _lock:
                    results[s["id"]] = _attach_review(s)
                status.update(done=i + 1, seconds_per_incident=round((time.time() - t0) / (i + 1), 2))
            status.update(state="done", finished_at=datetime.now(UTC).isoformat(timespec="seconds"), seconds=round(time.time() - t0, 1))
            log.info("incident classification done: %d incidents in %.0fs", len(incidents), time.time() - t0)
        except Exception as e:
            log.exception("incident classification failed")
            status.update(state="failed", error=f"{type(e).__name__}: {e}")

    _thread = threading.Thread(target=work, daemon=True, name="llm-classify")
    _thread.start()
    return True


def _standards() -> list[dict]:
    try:
        from ..assurance.engine import load_bindings

        return load_bindings().get("standards", [])
    except Exception:
        return []


def snapshot() -> list[dict]:
    with _lock:
        return [dict(s) for s in results.values()]
