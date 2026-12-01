"""Tiny condition language shared by derived facts, not-applicable rules and intensity rules."""

from __future__ import annotations

import re
from typing import Any

from ..schema import Record

_MISSING = object()


def lookup(rec: Record, name: str) -> Any:
    if name in rec.values:
        return rec.values[name]
    derived = rec.extra.get("derived", {})
    if name in derived:
        return derived[name]
    if name in rec.extra:
        return rec.extra[name]
    head, _, tail = name.partition(".")
    refs = rec.extra.get("refs", {})
    if tail and head in refs:
        return (refs[head] or {}).get(tail)
    return _MISSING


def evaluate(rec: Record, cond: dict) -> bool:
    v = lookup(rec, cond["field"])
    if v is _MISSING:
        v = None
    if "is_null" in cond:
        empty = v is None or v == [] or v == ""
        return empty == bool(cond["is_null"])
    if v is None:
        return False
    try:
        if "eq" in cond:
            return v == cond["eq"]
        if "ne" in cond:
            return v != cond["ne"]
        if "in" in cond:
            return v in cond["in"]
        if "gt" in cond:
            return v > cond["gt"]
        if "ge" in cond:
            return v >= cond["ge"]
        if "lt" in cond:
            return v < cond["lt"]
        if "le" in cond:
            return v <= cond["le"]
        if "regex" in cond:
            return bool(re.search(cond["regex"], str(v)))
    except TypeError:
        return False
    return False


OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def compare(a: Any, op: str, b: Any) -> bool | None:
    if a is None or b is None:
        return None
    try:
        if isinstance(b, str) and isinstance(a, str):
            return OPS[op](a.lower(), b.lower())
        return OPS[op](float(a), float(b))
    except (TypeError, ValueError):
        return None
