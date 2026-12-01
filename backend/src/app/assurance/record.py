"""Assessment record: one immutable, self-explaining record per full evaluation.

It ties every verdict to exactly what produced it: the data files (sha256), the policy version and file, the
bindings file, the engine's assurance code and config, the models and as_of. `inputs_sha256` identifies the
inputs; `verdicts_sha256` the outcome - the same inputs must reproduce the same verdicts.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ..config import CONFIG_PATH
from .engine import BINDINGS_PATH

CODE_DIR = Path(__file__).resolve().parent


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_json(x: Any) -> str:
    return _sha_bytes(json.dumps(x, sort_keys=True, default=str).encode())


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(CODE_DIR.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def build(result: dict[str, Any], as_of: date, file_hashes: dict[str, str | None], models: dict[str, Any]) -> dict[str, Any]:
    inputs = {
        "as_of": as_of.isoformat(),
        "data_files": dict(sorted(file_hashes.items())),
        "data_fingerprint": _sha_json(sorted(file_hashes.items())),
        "policies": result["catalogue"]["policies"],
        "bindings": {"file": BINDINGS_PATH.name, "sha256": _sha_bytes(BINDINGS_PATH.read_bytes())},
        "engine_config": {"file": Path(CONFIG_PATH).name, "sha256": _sha_bytes(Path(CONFIG_PATH).read_bytes())},
        "assurance_code_sha256": code_sha(),
        "models": models,
    }
    verdicts = result["verdicts"]
    created = datetime.now(UTC)
    rid = f"A-{created.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    p = result["posture"]
    return {
        "assessment_id": rid,
        "created_at": created.isoformat(timespec="seconds"),
        "as_of": as_of.isoformat(),
        "inputs": inputs,
        "inputs_sha256": _sha_json({k: v for k, v in inputs.items() if k != "models"}),
        "verdicts_sha256": _sha_json([{k: v[k] for k in ("id", "status", "reasons")} for v in verdicts]),
        "summary": {
            "counts": p["counts"],
            "verdicts": p["verdicts"],
            "entities": p["entities"],
            "entities_failing": p["entities_failing"],
            "by_tier": p["by_tier"],
            "requirements": len(result["catalogue"]["requirements"]),
            "requirement_status": _count(v["status"] for v in result["requirement_status"].values()),
            "exceptions": {
                "valid": sum(x["valid"] for x in result["exceptions"]),
                "invalid": sum(not x["valid"] for x in result["exceptions"]),
            },
            "problems": result["problems"],
        },
        **result,
    }


def _count(xs) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out
