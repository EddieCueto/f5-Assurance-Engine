"""Structured features for the Random Forest half of the intensity ensemble.

Built only from a document's normalised fields, derived facts, joined registry values (refs) and data-quality
flags - never from the rendered text or any neural score - so the forest is an *independent* view of a record
that can be compared with the text model.

Works on a `Document` or on its stored payload (same keys), so training and scoring see identical features.
Generic: no column names are hard-coded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

FEATURE_SPEC_VERSION = 1
ID_RE = re.compile(r"^[A-Z]{1,10}(?:-[A-Z]{1,10})*-\d+$")  # identifiers carry no generalisable signal
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")  # absolute dates: time facts are in derived.*
MAX_CAT_LEN = 40  # longer strings are free text -> presence only
MAX_DEPTH = 3
SKIP_KEYS = {"as_of"}


def _get(item: Any, key: str, default=None):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _scalar_str(key: str, s: str, out: dict[str, float]) -> None:
    s = s.strip()
    if not s:
        out[f"{key}__missing"] = 1.0
        return
    if ID_RE.match(s) or DATE_RE.match(s) or "://" in s or "#" in s:  # ids, dates, links / source refs
        out[f"{key}__present"] = 1.0
        return
    if len(s) > MAX_CAT_LEN or s.count(" ") > 3 or "\n" in s:
        out[f"{key}__text"] = 1.0
        return
    try:  # mixed-type columns ("98.8" vs "pass"): numeric and categorical slots, never coercion
        x = float(s)
        if math.isfinite(x):
            out[f"{key}__num"] = x
            return
    except ValueError:
        pass
    out[f"{key}={s.lower()}"] = 1.0


def _walk(v: Any, key: str, out: dict[str, float], drop: tuple[str, ...], depth: int) -> None:
    if key in SKIP_KEYS or (drop and any(d in key for d in drop)):
        return
    if isinstance(v, dict):
        if depth >= MAX_DEPTH:
            out[f"{key}__present"] = 1.0
            return
        for k, x in v.items():
            _walk(x, f"{key}.{k}" if key else str(k), out, drop, depth + 1)
    elif v is None:
        out[f"{key}__missing"] = 1.0
    elif isinstance(v, bool):
        out[key] = float(v)
    elif isinstance(v, (int, float)):
        if math.isfinite(float(v)):
            out[key] = float(v)
        else:
            out[f"{key}__missing"] = 1.0
    elif isinstance(v, str):
        _scalar_str(key, v, out)
    elif isinstance(v, (list, tuple)):  # multi-value cells: count + one-hot per item
        out[f"{key}__len"] = float(len(v))
        for x in v:
            if isinstance(x, str) and x.strip() and len(x) <= MAX_CAT_LEN and not ID_RE.match(x.strip()):
                out[f"{key}[]={x.strip().lower()}"] = 1.0


def features(item: Any, drop: Iterable[str] = ()) -> dict[str, float]:
    """Feature dict for a Document / payload. `drop` removes any field path containing one of the substrings
    (used by the benchmark to hide the label column, e.g. "severity")."""
    out: dict[str, float] = {f"record_type={_get(item, 'record_type')}": 1.0, f"doc_kind={_get(item, 'doc_kind')}": 1.0}
    flags = _get(item, "dq_flags") or []
    for f in flags:
        code = f.get("code") if isinstance(f, dict) else f.code
        out[f"dq={code}"] = 1.0
    out["dq_warn_count"] = float(sum(1 for f in flags if (f.get("severity") if isinstance(f, dict) else f.severity) == "warn"))
    _walk(_get(item, "fields") or {}, "", out, tuple(drop), 0)
    return out
