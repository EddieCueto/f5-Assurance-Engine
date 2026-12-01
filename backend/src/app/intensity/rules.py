"""Declarative rule scoring (per-source YAML). Score rules take the max; boosts add; else_score is the fallback."""

from __future__ import annotations

from ..preprocess.conditions import evaluate
from ..schema import Record


def score_rules(rec: Record, icfg: dict) -> tuple[float, list[str]]:
    scores, boosts, matched = [], 0.0, []
    else_score = None
    for rule in icfg.get("rules", []) or []:
        if "else_score" in rule:
            else_score = float(rule["else_score"])
            continue
        if evaluate(rec, rule["if"]):
            label = f"{rule['if']['field']}"
            if "score" in rule:
                scores.append(float(rule["score"]))
                matched.append(f"{label}->score {rule['score']}")
            if "boost" in rule:
                boosts += float(rule["boost"])
                matched.append(f"{label}->boost {rule['boost']}")
    base = max(scores) if scores else (else_score if else_score is not None else float(icfg.get("base", 0.2)))
    for f in rec.flags:
        floor = (icfg.get("flag_scores") or {}).get(f.code)
        if floor is not None and floor > base:
            base = float(floor)
            matched.append(f"dq:{f.code}->score {floor}")
    return min(1.0, max(0.0, base + boosts)), matched
