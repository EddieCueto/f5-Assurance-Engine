"""Assurance engine: requirement catalogue (from the policy PDF) + policy-bound checks -> verdicts per
requirement and entity, with coverage, exceptions and an immutable assessment record per evaluation."""

from __future__ import annotations

import threading
import time
from datetime import date
from typing import Any, Optional

_lock = threading.Lock()
latest: Optional[dict[str, Any]] = None  # the assessment of the current evaluation (never loaded from disk)
context: Optional[dict[str, Any]] = None  # docs + batches + as_of of the current evaluation (for B2 dry runs)


def run(docs: list, batches: list, as_of: date, file_hashes: dict[str, Optional[str]], models: dict, log=print) -> dict[str, Any]:
    global latest, context
    from ..state import get_state
    from . import engine, record

    t0 = time.time()
    result = engine.assess(docs, batches, as_of)
    rec = record.build(result, as_of, file_hashes, models)
    get_state().save_assessment(rec)
    with _lock:
        latest = rec
        context = {"docs": docs, "batches": batches, "as_of": as_of}
    s = rec["summary"]
    log(
        f"assessment {rec['assessment_id']}: {s['verdicts']} verdicts, {s['entities_failing']}/{s['entities']} entities "
        f"would fail an audit ({time.time() - t0:.1f}s)"
    )
    return rec


def clear() -> None:
    global latest, context
    with _lock:
        latest = None
        context = None
