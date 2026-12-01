"""Stages 5, 7, 8: identifiers, enums/case, numerics, unit-typed mixed values, multi-value cells."""

from __future__ import annotations

import re
from typing import Any

from ..schema import Record

NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
LIST_TOKEN = re.compile(r"^[\w.:/-]+$")


def to_number(v: Any) -> float | int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        s = v.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", v) else v
        if NUM_RE.match(s):
            f = float(s)
            return int(f) if re.fullmatch(r"[+-]?\d+", s) else f
    return None


def canonical_ids(rec: Record, fields: list[str], pattern: re.Pattern) -> None:
    for f in fields:
        v = rec.values.get(f)
        items = v if isinstance(v, list) else [v]
        out = []
        for item in items:
            if isinstance(item, str) and pattern.match(item):
                up = item.upper()
                if up != item:
                    rec.flag("id_case_normalized", f, f"{item!r} -> {up!r}")
                out.append(up)
            else:
                if isinstance(item, str):
                    rec.flag("malformed_id", f, f"{item!r} does not match id pattern")
                out.append(item)
        rec.values[f] = out if isinstance(v, list) else out[0]


def apply_enums(rec: Record, enums: dict[str, list[str]], upper_fields: list[str]) -> None:
    for f in upper_fields:
        v = rec.values.get(f)
        if isinstance(v, str) and v != v.upper():
            rec.flag("case_normalized", f, f"{v!r} -> {v.upper()!r}")
            rec.values[f] = v.upper()
    for f, allowed in (enums or {}).items():
        v = rec.values.get(f)
        if v is None:
            continue
        if v in allowed:
            continue
        match = [a for a in allowed if str(a).lower() == str(v).lower()]
        if match:
            rec.flag("case_normalized", f, f"{v!r} -> {match[0]!r}")
            rec.values[f] = match[0]
        else:
            rec.flag("unexpected_enum_value", f, f"{v!r} not in {allowed}")


def apply_numeric(rec: Record, fields: list[str], as_int: bool) -> None:
    for f in fields:
        v = rec.values.get(f)
        if v is None or isinstance(v, (int, float)) and not isinstance(v, bool):
            if isinstance(v, (int, float)) and v < 0:
                rec.flag("negative_value", f, str(v))
            continue
        n = to_number(v)
        if n is None:
            rec.flag("invalid_number", f, f"{v!r} is not numeric")
            rec.values[f] = None
            rec.extra.setdefault("invalid_values", {})[f] = v
            continue
        if as_int and isinstance(n, float):
            if n.is_integer():
                n = int(n)
            else:
                rec.flag("non_integer_value", f, str(v))
        rec.values[f] = n
        if n < 0:
            rec.flag("negative_value", f, str(v))


def apply_lists(rec: Record, fields: list[str], sep: str) -> None:
    for f in fields:
        v = rec.values.get(f)
        if isinstance(v, str):
            parts = [p.strip() for p in v.split(sep) if p.strip()]
            rec.values[f] = parts
            if len(parts) > 1:
                rec.flag("list_split", f, f"{v!r} -> {parts}")
        elif v is None:
            rec.values[f] = []


def apply_typed_value(rec: Record, tcfg: dict) -> None:
    """Mixed-type value column typed by a unit column -> value_num / value_cat + range checks."""
    vf, uf = tcfg["value_field"], tcfg["unit_field"]
    raw, unit = rec.values.get(vf), rec.values.get(uf)
    spec = (tcfg.get("units") or {}).get(unit)
    if spec is None and isinstance(unit, str) and unit.startswith("pct"):
        spec = tcfg.get("default_pct")
    rec.values["value_num"] = None
    rec.values["value_cat"] = None
    if raw is None:
        return
    num = to_number(raw)
    if spec is None:
        rec.flag("unknown_unit", uf, f"unit {unit!r} has no type rule")
        if num is not None:
            rec.values["value_num"] = num
        else:
            rec.values["value_cat"] = str(raw).lower()
        return
    if spec["type"] == "enum":
        cat = str(raw).strip().lower()
        rec.values["value_cat"] = cat
        if cat != str(raw):
            rec.flag("case_normalized", vf, f"{raw!r} -> {cat!r}")
        if cat not in [str(x).lower() for x in spec.get("values", [])]:
            rec.flag("unexpected_enum_value", vf, f"{raw!r} not in {spec.get('values')} for unit {unit}")
        return
    if num is None:
        rec.flag("type_mismatch", vf, f"{raw!r} is not numeric but unit {unit!r} expects a number")
        rec.values["value_cat"] = str(raw)
        return
    rec.values["value_num"] = float(num)
    lo, hi = spec.get("min"), spec.get("max")
    if (lo is not None and num < lo) or (hi is not None and num > hi):
        rec.flag("out_of_range", vf, f"{raw} outside [{lo}, {hi}] for unit {unit}")
        for factor in (100, 1000, 10):
            cand = num / factor
            if (lo is None or cand >= lo) and (hi is None or cand <= hi):
                rec.values["suggested_value"] = round(cand, 4)
                rec.flag("suspected_scale_error", vf, f"{raw} looks like {cand} x{factor}; raw value kept, suggested_value={cand}")
                break


def detect_numeric(records: list[Record], fields: list[str], min_ratio: float, exclude: set[str]) -> list[str]:
    out = []
    for f in fields:
        if f in exclude:
            continue
        vals = [r.values.get(f) for r in records if r.values.get(f) is not None]
        if not vals or any(isinstance(v, (list, dict, bool)) for v in vals):
            continue
        ok = sum(1 for v in vals if to_number(v) is not None)
        if ok / len(vals) >= min_ratio:
            out.append(f)
    return out


def detect_lists(records: list[Record], fields: list[str], sep: str, exclude: set[str]) -> list[str]:
    out = []
    for f in fields:
        if f in exclude:
            continue
        vals = [r.values.get(f) for r in records if isinstance(r.values.get(f), str)]
        if not vals:
            continue
        multi = [v for v in vals if sep in v]
        if len(multi) / len(vals) >= 0.2 and all(all(LIST_TOKEN.match(p.strip()) for p in v.split(sep) if p.strip()) for v in vals):
            out.append(f)
    return out


def detect_ids(records: list[Record], fields: list[str], pattern: re.Pattern) -> list[str]:
    out = []
    for f in fields:
        vals = [r.values.get(f) for r in records if r.values.get(f) is not None]
        flat = [x for v in vals for x in (v if isinstance(v, list) else [v])]
        if not flat or not all(isinstance(x, str) for x in flat):
            continue
        if f.endswith("_id") or f == "id" or sum(bool(pattern.match(x)) for x in flat) / len(flat) >= 0.9:
            out.append(f)
    return out
