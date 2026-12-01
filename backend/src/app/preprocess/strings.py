"""Stage 2+3: string hygiene and null semantics."""

from __future__ import annotations

import unicodedata
from typing import Any

from ..schema import Record
from .pdf_clean import DASHES, QUOTES


def clean_scalar(value: Any, null_tokens: set[str]) -> tuple[Any, list[tuple[str, str]]]:
    """Return (clean_value, [(flag_code, detail)]). Never invents values; nulls stay null."""
    flags: list[tuple[str, str]] = []
    if value is None:
        return None, [("missing_value", "null")]
    if not isinstance(value, str):
        return value, flags
    v = value
    norm = unicodedata.normalize("NFKC", v)
    for a, b in {**DASHES, **QUOTES}.items():
        norm = norm.replace(a, b.strip() if b.strip() else b)
    norm = norm.replace(" ", " ")
    if norm != v:
        flags.append(("unicode_normalized", repr(v)))
    stripped = " ".join(norm.split())
    if stripped != norm:
        flags.append(("whitespace_trimmed", repr(v)))
    if stripped.lower() in null_tokens:
        return None, flags + [("missing_value", "empty" if stripped == "" else f"null token {stripped!r}")]
    return stripped, flags


def apply_not_applicable(rec: Record, rules: dict[str, dict], evaluate) -> None:
    """Re-label missing values that are legitimately not applicable (e.g. backup frequency when backups are off)."""
    for fld, cond in (rules or {}).items():
        if rec.values.get(fld) is None and evaluate(rec, cond):
            rec.flags = [f for f in rec.flags if not (f.code == "missing_value" and f.field == fld)]
            rec.flag("not_applicable", fld, f"null because {cond}")


def clean_record(rec: Record, null_tokens: set[str]) -> None:
    for k, raw in rec.raw.items():
        if isinstance(raw, list):
            vals = []
            for item in raw:
                v, fl = clean_scalar(item, null_tokens)
                for code, detail in fl:
                    if code != "missing_value":
                        rec.flag(code, k, detail)
                if v is not None:
                    vals.append(v)
            rec.values[k] = vals
            continue
        v, fl = clean_scalar(raw, null_tokens)
        for code, detail in fl:
            rec.flag(code, k, detail)
        rec.values[k] = v
