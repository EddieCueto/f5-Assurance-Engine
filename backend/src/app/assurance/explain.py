"""Severity and plain-English explanation of each verdict, both driven by reviewable config:
severity from the standard's `severity:` block in requirements.yaml, wording from config/explanations.yaml
(or a binding's own `explain:`). Templates run in a Jinja2 sandbox; a template error never hides a verdict."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from jinja2.sandbox import SandboxedEnvironment

from .checks import ACCEPTED_RISK

CONFIG = Path(__file__).resolve().parents[3] / "config" / "explanations.yaml"
OPS = {">=": "at least", ">": "more than", "<=": "at most", "<": "less than", "==": "exactly"}


def need(th: Optional[dict]) -> str:
    if not th:
        return "the policy value"
    v = th.get("value")
    v = int(v) if isinstance(v, float) and v.is_integer() else v
    unit = th.get("unit") or ""
    unit = {"%": "%"}.get(unit, f" {unit}{'s' if unit and not unit.endswith('s') and v != 1 else ''}")
    return f"{OPS.get(th.get('op'), th.get('op'))} {v}{unit}".replace("consecutive_weeks", "consecutive weeks")


_env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
_env.filters["select_re"] = lambda xs, pat: [x for x in xs if re.search(pat, str(x))]
_env.tests["search"] = lambda x, pat: bool(re.search(pat, str(x)))


@lru_cache(maxsize=1)
def templates() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def severity(v: dict, cfg: Optional[dict]) -> tuple[Optional[str], Optional[str]]:
    """(level, basis). None for compliant / not applicable / excepted (the excepted one keeps the underlying level)."""
    if not cfg:
        return None, None
    status = v.get("underlying_status") if v["status"] == ACCEPTED_RISK else v["status"]
    if status not in cfg.get("status_shift", {}):
        return None, None
    levels = cfg["levels"]
    tier = v.get("entity_tier") or "unregistered"
    base = cfg["base_by_tier"].get(tier, cfg["base_by_tier"].get("unregistered", levels[0]))
    cs = cfg.get("clause_shift", {}).get(v["clause"], 0)
    ss = cfg["status_shift"][status]
    i = max(0, min(len(levels) - 1, levels.index(base) + cs + ss))
    basis = f"{tier} → {base}" + (f"; {v['clause']} {cs:+d}" if cs else "") + (f"; {status.replace('_', ' ')} {ss:+d}" if ss else "")
    return levels[i], f"{basis} = {levels[i]}"


def explain(v: dict, binding: dict, entity: Any) -> str:
    t = templates()
    status = v.get("underlying_status") if v["status"] == ACCEPTED_RISK else v["status"]
    tpl = binding.get("explain") if status not in ("compliant", "not_applicable") else None
    tpl = tpl or ((t["checks"].get(v["check"]) or {}).get(status)) or t["defaults"].get(status) or "{{ reasons | join('; ') }}"
    name = (entity.fields or {}).get("name") if entity is not None else None
    tier = v.get("entity_tier")
    params = {k.split(".")[-1] if "conditions[" not in k else k: p for k, p in (v.get("params") or {}).items()}
    m = re.search(r"\[([^\]]+)\]", v["binding"])
    ctx = {
        "e": f"{name} ({v['entity']})" if name else v["entity"],
        "tier": f"Tier {tier[1:]}" if tier else "unregistered",
        "clause": v["clause"],
        "req": (v.get("requirement") or {}).get("text", ""),
        "m": v.get("measured") or {},
        "p": params,
        "reasons": [r for r in v["reasons"] if not r.startswith("accepted risk:")] or [""],
        "control": m.group(1) if m else "",
        "need": need,
        "x": v.get("exception") or {},
    }
    try:
        out = _env.from_string(tpl).render(**ctx)
        if v["status"] == ACCEPTED_RISK and v.get("exception"):
            out += _env.from_string(t["defaults"]["excepted_suffix"]).render(**ctx)
    except Exception as e:  # wording must never hide a verdict: fall back to the technical reasons
        out = "; ".join(v["reasons"]) + f" [explanation template error: {type(e).__name__}]"
    return re.sub(r"\s+", " ", out).strip()
