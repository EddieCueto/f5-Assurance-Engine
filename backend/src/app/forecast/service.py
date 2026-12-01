"""Forecast cache: one result per (assessment, horizon), computed once (~10 s) and dropped when the data changes."""

from __future__ import annotations

import logging
import threading
from datetime import date
from typing import Any, Optional

from .. import assurance
from ..config import DATA_DIR
from . import HORIZON_WEEKS, run

log = logging.getLogger(__name__)
_lock = threading.Lock()
_cache: dict[tuple[str, int], dict] = {}


def get(weeks: int = HORIZON_WEEKS) -> Optional[dict[str, Any]]:
    rec = assurance.latest
    if rec is None:
        return None
    key = (rec["assessment_id"], weeks)
    with _lock:
        if key not in _cache:
            _cache.clear()  # only the current assessment is ever kept
            res = run(DATA_DIR, date.fromisoformat(rec["as_of"]), rec, weeks)
            _cache[key] = {"assessment_id": rec["assessment_id"], **res}
        return _cache[key]


def warm() -> None:
    def _go() -> None:
        try:
            get()
        except Exception:  # a forecast failure must never affect the assessment
            log.exception("forecast warm-up failed")

    threading.Thread(target=_go, name="forecast-warm", daemon=True).start()
