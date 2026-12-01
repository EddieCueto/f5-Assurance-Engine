"""Engine configuration: env settings + per-source YAML rules (config/sources.yaml)."""

from __future__ import annotations

import fnmatch
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
STATE_DIR = Path(os.environ.get("STATE_DIR", "/state"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
CONFIG_PATH = Path(os.environ.get("ENGINE_CONFIG", Path(__file__).resolve().parents[2] / "config" / "sources.yaml"))


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def source_config(filename: str, cfg: dict | None = None) -> dict[str, Any]:
    """Return defaults merged with the first `sources` entry whose `match` glob matches the file name."""
    cfg = cfg or load_config()
    defaults = cfg.get("defaults", {})
    name = Path(filename).name
    for entry in cfg.get("sources", []):
        if fnmatch.fnmatch(name, entry.get("match", "")):
            return deep_merge(defaults, entry)
    return deep_merge(defaults, {"match": name})
