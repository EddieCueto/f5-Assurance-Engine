"""Date-driven breaches: re-run the reviewed rules at each of the next N weekly dates on the same data."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ..assurance import engine
from ..assurance.checks import FAILING

SKIP_CHECKS = {"control_performance"}  # future telemetry does not exist yet: forecast statistically instead


def load(data_dir: Path, as_of: date) -> tuple[list, list]:
    """Read the mounted data and preprocess it for `as_of` (date-derived fields recomputed, nothing cached)."""
    from ..config import load_config, source_config
    from ..loaders import loader_for
    from ..pipeline import build_documents, discover
    from ..preprocess.run import preprocess

    cfg = load_config()
    batches = []
    for path, sid in discover(data_dir, data_dir):
        loader = loader_for(path)
        if loader:
            batches.append(loader.load(path, sid, source_config(sid, cfg)))
    pp = preprocess(batches, cfg, as_of, {})
    docs, _, _ = build_documents(batches, pp["configs"], as_of)
    return docs, batches


def _evaluate(data_dir: Path, as_of: date) -> dict:
    docs, batches = load(data_dir, as_of)
    return engine.assess(docs, batches, as_of)


def project(data_dir: Path, as_of: date, weeks: int) -> list[dict[str, Any]]:
    base = {v["id"]: v for v in _evaluate(data_dir, as_of)["verdicts"]}
    out: dict[str, dict] = {}
    for k in range(1, weeks + 1):
        d = as_of + timedelta(weeks=k)
        for v in _evaluate(data_dir, d)["verdicts"]:
            b = base.get(v["id"])
            if b is None or v["id"] in out or v["check"] in SKIP_CHECKS:
                continue
            if b["status"] not in FAILING and v["status"] in FAILING:
                out[v["id"]] = {
                    "id": v["id"],
                    "binding": v["binding"],
                    "clause": v["clause"],
                    "entity": v["entity"],
                    "entity_name": v["entity_name"],
                    "tier": v["entity_tier"],
                    "kind": "scheduled",
                    "now": b["status"],
                    "becomes": v["status"],
                    "week": k,
                    "by": d.isoformat(),
                    "probability": 1.0,
                    "interval": [1.0, 1.0],
                    "severity": v.get("severity"),
                    "explanation": v.get("explanation"),
                    "reasons": v["reasons"],
                    "why": "certain if nothing changes: the same rule, evaluated on " + d.isoformat() + ", fails",
                }
    return sorted(out.values(), key=lambda x: (x["week"], x["entity"]))
