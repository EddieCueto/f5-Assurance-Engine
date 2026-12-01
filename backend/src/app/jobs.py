"""Background ingest jobs (serialised: one ingest at a time keeps Qdrant/state consistent)."""

from __future__ import annotations

import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from .pipeline import run_ingest
from .state import get_state

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")


def submit(files: list[tuple[Path, str]], as_of: date, full: bool = False) -> str:
    job_id = uuid.uuid4().hex[:12]
    st = get_state()
    detail = {"files": [sid for _, sid in files], "as_of": as_of.isoformat(), "log": []}
    st.job_put(job_id, "queued", detail)

    def log(msg: str) -> None:
        detail["log"].append(msg)
        st.job_put(job_id, "running", detail)

    def work():
        try:
            st.job_put(job_id, "running", detail)
            detail["result"] = run_ingest(files, as_of, log=log, full=full)
            st.job_put(job_id, "done", detail)
        except Exception as e:
            detail["error"] = f"{type(e).__name__}: {e}"
            detail["traceback"] = traceback.format_exc()
            st.job_put(job_id, "failed", detail)

    _pool.submit(work)
    return job_id
