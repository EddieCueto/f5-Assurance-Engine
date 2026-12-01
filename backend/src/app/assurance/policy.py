"""Which policy version is in force, and machine-readable values taken from it (with provenance)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from typing import Any

from ..loaders.base import SourceBatch


def _vkey(v: str | None) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "0"))


def current_policy_batches(batches: Iterable[SourceBatch], as_of: date) -> list[SourceBatch]:
    """Per policy doc_id, the latest version whose effective date is on/before as_of (if none is effective yet,
    the latest version, marked `not_yet_effective`)."""
    by_doc: dict[str, list[SourceBatch]] = {}
    for b in batches:
        if b.source_type != "pdf":
            continue
        pm = b.meta.get("policy_meta") or {}
        by_doc.setdefault(pm.get("doc_id") or b.source_file, []).append(b)
    out = []
    for versions in by_doc.values():

        def eff(b):
            e = (b.meta.get("policy_meta") or {}).get("effective_date")
            return date.fromisoformat(e) if e else None

        effective = [b for b in versions if eff(b) is None or eff(b) <= as_of]
        pool = effective or versions
        best = max(pool, key=lambda b: _vkey((b.meta.get("policy_meta") or {}).get("version")))
        best.meta["policy_status"] = "in_force" if effective else "not_yet_effective"
        out.append(best)
    return out


def policy_ref(b: SourceBatch) -> dict[str, Any]:
    pm = b.meta.get("policy_meta") or {}
    return {
        "doc_id": pm.get("doc_id"),
        "version": pm.get("version"),
        "effective_date": pm.get("effective_date"),
        "source_file": b.source_file,
        "sha256": b.meta.get("sha256"),
        "status": b.meta.get("policy_status"),
    }


def table_thresholds(batches: Iterable[SourceBatch], as_of: date, key_column: str) -> dict[str, dict[str, Any]]:
    """Thresholds from policy tables keyed by a row column (e.g. Control -> CT-BKP-01), with provenance."""
    out: dict[str, dict[str, Any]] = {}
    for b in current_policy_batches(batches, as_of):
        ref = policy_ref(b)
        for r in b.records:
            if r.doc_kind != "policy_table":
                continue
            for th in r.extra.get("thresholds") or []:
                row = th.get("row") or {}
                key = row.get(key_column)
                if key:
                    out[key] = {
                        "op": th["op"],
                        "value": th["value"],
                        "unit": th.get("unit"),
                        "source": {
                            **{k: ref[k] for k in ("doc_id", "version")},
                            "clause": r.values.get("clause_id"),
                            "source_ref": r.source_ref,
                            "column": th.get("column"),
                            "phrase": th.get("phrase"),
                            "row": row,
                        },
                    }
    return out
