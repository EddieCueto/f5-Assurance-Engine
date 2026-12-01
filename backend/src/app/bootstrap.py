"""Startup bootstrap + data watcher.

On every start the engine re-evaluates the mounted dataset from scratch: the Qdrant collection and all
data-derived state are dropped, then everything under DATA_DIR is ingested. While running, a poller
compares file hashes with the last ingest and re-ingests the whole dataset on any change (cross-source
checks such as orphan references depend on the full set, so partial re-ingest would be wrong).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from datetime import UTC, date, datetime
from typing import Any

from . import jobs, store
from .config import DATA_DIR
from .pipeline import discover
from .state import get_state

log = logging.getLogger("bootstrap")
POLL_SECONDS = float(os.environ.get("DATA_POLL_SECONDS", "30") or 0)

status: dict[str, Any] = {
    "phase": "starting",
    "ready": False,
    "job_id": None,
    "error": None,
    "last_ingest_at": None,
    "data_dir": str(DATA_DIR),
}
_lock = threading.Lock()


def as_of() -> date:
    from . import asof

    d, src = asof.resolve(DATA_DIR)
    status.update(as_of=d.isoformat(), as_of_source=src)
    return d


def data_files() -> list:
    from .loaders import loader_for

    if not DATA_DIR.exists():
        return []
    return [(p, sid) for p, sid in discover(DATA_DIR, DATA_DIR) if loader_for(p)]


def fingerprint() -> dict[str, str]:
    return {sid: hashlib.sha256(p.read_bytes()).hexdigest() for p, sid in data_files()}


def _wait(job_id: str) -> dict:
    st = get_state()
    while True:
        j = st.job_get(job_id)
        if j and j["status"] in ("done", "failed"):
            return j
        time.sleep(1)


def full_ingest(reason: str) -> None:
    with _lock:
        files = data_files()
        status["_fingerprint"] = fingerprint()
        status.update(phase=f"ingesting ({reason})", error=None, ready=False)  # /health -> 503 until done
        log.info("full ingest (%s): %d files", reason, len(files))
        store.drop_collection()
        get_state().reset_derived()
        from . import assurance

        assurance.clear()
        from .llm import jobs as llm_jobs

        llm_jobs.cancel()  # results of the previous data are no longer current
        if not files:
            status.update(phase="ready (no data files)", ready=True, job_id=None, last_ingest_at=datetime.now(UTC).isoformat())
            return
        job_id = jobs.submit(files, as_of(), full=True)
        status["job_id"] = job_id
        j = _wait(job_id)
        if j["status"] == "failed" or j.get("result", {}).get("errors"):
            status.update(phase="failed", ready=False, error=j.get("error") or j["result"]["errors"])
            log.error("ingest failed: %s", status["error"])
        else:
            status.update(phase="ready", ready=True, last_ingest_at=datetime.now(UTC).isoformat())
            log.info("ingest done: %s documents", j["result"].get("documents"))


def request_reevaluation(reason: str = "requested") -> bool:
    """Start a full re-evaluation in the background (e.g. after human labels). False if one is already running."""
    if _lock.locked():
        return False
    threading.Thread(target=full_ingest, args=(reason,), daemon=True, name="reevaluate").start()
    return True


def _watch() -> None:
    while True:
        time.sleep(POLL_SECONDS)
        try:
            if fingerprint() != status.get("_fingerprint"):
                full_ingest("data changed")
        except Exception:
            log.exception("watcher error")


def _run() -> None:
    try:
        status["phase"] = "loading models"
        from . import embed

        embed.dense_model()
        from .intensity.combine import USE_MODEL

        if USE_MODEL:
            from .intensity.model import get_scorer

            get_scorer()
        for _attempt in range(60):  # Qdrant is health-gated by compose, but be tolerant
            try:
                store.client().get_collections()
                break
            except Exception:
                status["phase"] = "waiting for qdrant"
                time.sleep(2)
        full_ingest("startup")
    except Exception as e:
        log.exception("bootstrap failed")
        status.update(phase="failed", ready=False, error=f"{type(e).__name__}: {e}")
    if POLL_SECONDS > 0:
        threading.Thread(target=_watch, daemon=True, name="data-watcher").start()


def start() -> None:
    threading.Thread(target=_run, daemon=True, name="bootstrap").start()
