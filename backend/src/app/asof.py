"""The reference date ("today") for every date calculation.

Order: the AS_OF environment variable, else the data's own observation time (the latest `observed_at` context field
of any source that declares one in sources.yaml, e.g. infra_snapshot.json's snapshot_taken_at), else the wall clock.
Using the snapshot's date keeps results reproducible: the same data gives the same verdicts on any day."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)


def _parse(v: Any) -> Optional[date]:
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(v)[:10])
        except ValueError:
            return None


def from_data(data_dir: Path) -> tuple[Optional[date], Optional[str]]:
    from .config import load_config, source_config
    from .pipeline import discover

    cfg = load_config()
    best: tuple[Optional[date], Optional[str]] = (None, None)
    for path, sid in discover(data_dir, data_dir):
        key = source_config(sid, cfg).get("observed_at")
        if not key or path.suffix.lower() != ".json":
            continue
        try:
            d = _parse(json.loads(path.read_text()).get(key))
        except Exception as e:  # unreadable file: the loader reports it; never guess a date from it
            log.warning("as_of: cannot read %s from %s: %s", key, sid, e)
            continue
        if d and (best[0] is None or d > best[0]):
            best = (d, f"{sid}:{key}")
    return best


def resolve(data_dir: Path) -> tuple[date, str]:
    v = os.environ.get("AS_OF", "").strip()
    if v:
        return date.fromisoformat(v), "AS_OF environment variable"
    d, src = from_data(data_dir)
    if d:
        return d, f"data ({src})"
    return datetime.now(UTC).date(), "wall clock (no observation date in the data)"
