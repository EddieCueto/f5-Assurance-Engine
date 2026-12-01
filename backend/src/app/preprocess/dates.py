"""Stage 4: deterministic multi-format date parsing with per-column day/month inference and
cross-field corroboration. No free-form guessing: every accepted value matches an explicit format."""

from __future__ import annotations

import contextlib
import re
from datetime import UTC, date, datetime
from typing import Any

from ..schema import Record

ISO_DATE_IN_TEXT = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
DM_RE = re.compile(r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})$")
NAME_HINT = re.compile(r"(date|time|_at$|_on$|^at$|week_ending|timestamp|_ts$|expires|expiry|since|until|day$)", re.I)


def _iso(s: str) -> datetime | date | None:
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return date.fromisoformat(s)
        if re.match(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", s):
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None
    return None


def to_iso(d: datetime | date) -> str:
    return d.isoformat()


def to_ts(d: datetime | date) -> float:
    if isinstance(d, datetime):
        return d.timestamp()
    return datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()


def as_date(d: datetime | date) -> date:
    return d.date() if isinstance(d, datetime) else d


def interpretations(s: str, formats: list[str]) -> list[tuple[date | datetime, str]]:
    """All valid readings of a string under the configured formats (deduplicated by value)."""
    out: list[tuple[Any, str]] = []
    if "iso" in formats:
        v = _iso(s)
        if v is not None:
            return [(v, "iso")]
    for fmt in formats:
        if fmt == "iso":
            continue
        try:
            d = datetime.strptime(s, fmt).date()
        except ValueError:
            continue
        if all(d != o[0] for o in out):
            out.append((d, fmt))
    return out


def looks_like_date(s: Any, formats: list[str]) -> bool:
    return isinstance(s, str) and bool(interpretations(s, formats))


def infer_column_order(values: list[str]) -> dict[str, Any]:
    """Evidence for day-first vs month-first from values whose day/month parts are unambiguous."""
    dayfirst_ev = monthfirst_ev = 0
    for v in values:
        m = DM_RE.match(v or "")
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(3))
        if a > 12 >= b:
            dayfirst_ev += 1
        elif b > 12 >= a:
            monthfirst_ev += 1
    if dayfirst_ev and monthfirst_ev:
        order = "conflict"
    elif dayfirst_ev:
        order = "dayfirst"
    elif monthfirst_ev:
        order = "monthfirst"
    else:
        order = "unknown"
    return {"order": order, "dayfirst_evidence": dayfirst_ev, "monthfirst_evidence": monthfirst_ev}


def _is_dayfirst_fmt(fmt: str) -> bool:
    return fmt.startswith("%d")


def corroborating_dates(rec: Record, exclude: set[str]) -> set[date]:
    found: set[date] = set()
    for k, v in rec.values.items():
        if k in exclude or not isinstance(v, str):
            continue
        for m in ISO_DATE_IN_TEXT.findall(v):
            with contextlib.suppress(ValueError):  # a date-shaped string that is not a real date
                found.add(date.fromisoformat(m))
    return found


def normalize_date_field(records: list[Record], field: str, dcfg: dict, date_fields: set[str]) -> dict[str, Any]:
    """Parse one date column across a batch. Returns a column report."""
    formats = dcfg.get("formats", ["iso"])
    forced = dcfg.get("dayfirst")
    col_vals = [r.values.get(field) for r in records if isinstance(r.values.get(field), str)]
    inference = infer_column_order(col_vals)
    report = {
        "field": field,
        **inference,
        "formats_seen": {},
        "normalized": 0,
        "ambiguous": 0,
        "corroborated": 0,
        "unparseable": 0,
        "conflicts": 0,
    }
    for rec in records:
        raw = rec.values.get(field)
        if raw is None or not isinstance(raw, str):
            if isinstance(raw, (date, datetime)):
                continue
            rec.times.setdefault("_conf", {})[field] = "missing"
            continue
        cands = interpretations(raw, formats)
        if not cands:
            rec.flag("unparseable_date", field, f"{raw!r} matches no configured format")
            rec.values[field] = None
            rec.times.setdefault("_conf", {})[field] = "unparseable"
            report["unparseable"] += 1
            continue
        refs = corroborating_dates(rec, date_fields) if dcfg.get("corroborate", True) else set()
        chosen, fmt = cands[0]
        conf = "exact"
        if len(cands) > 1:  # genuinely ambiguous (e.g. 03/06/2026)
            match = [c for c in cands if as_date(c[0]) in refs]
            if len(match) == 1:
                chosen, fmt = match[0]
                conf = "corroborated"
                report["corroborated"] += 1
                rec.flag("ambiguous_date_resolved", field, f"{raw!r} -> {to_iso(chosen)} (corroborated by another field)")
            else:
                want_dayfirst = (
                    forced
                    if forced is not None
                    else (True if inference["order"] == "dayfirst" else False if inference["order"] == "monthfirst" else None)
                )
                if want_dayfirst is None:
                    want_dayfirst = True
                    conf = "ambiguous"
                    report["ambiguous"] += 1
                    rec.flag("ambiguous_date", field, f"{raw!r}: day/month order unknown; assumed day-first")
                else:
                    conf = "inferred"
                    rec.flag(
                        "ambiguous_date_resolved", field, f"{raw!r} read {'day' if want_dayfirst else 'month'}-first from column evidence"
                    )
                pick = [c for c in cands if _is_dayfirst_fmt(c[1]) == want_dayfirst]
                chosen, fmt = pick[0] if pick else cands[0]
        elif refs and fmt != "iso":
            if as_date(chosen) in refs:
                conf = "corroborated"
                report["corroborated"] += 1
        if refs and as_date(chosen) not in refs:
            rec.flag("date_conflicts_with_reference", field, f"{raw!r} parsed {to_iso(chosen)} but row references {sorted(map(str, refs))}")
            report["conflicts"] += 1
        if fmt != "iso":
            rec.flag("date_format_normalized", field, f"{raw!r} ({fmt}) -> {to_iso(chosen)}")
            report["normalized"] += 1
        report["formats_seen"][fmt] = report["formats_seen"].get(fmt, 0) + 1
        rec.values[field] = to_iso(chosen)
        rec.times.setdefault("_ts", {})[field] = to_ts(chosen)
        rec.times.setdefault("_conf", {})[field] = conf
    if inference["order"] == "conflict":
        report["warning"] = "column contains both day-first and month-first values"
    return report


def detect_date_fields(records: list[Record], fields: list[str], formats: list[str], exclude: set[str]) -> list[str]:
    out = []
    for f in fields:
        if f in exclude:
            continue
        vals = [r.values.get(f) for r in records if r.values.get(f) is not None]
        strs = [v for v in vals if isinstance(v, str)]
        if not strs or len(strs) < len(vals):
            continue
        ok = sum(1 for v in strs if looks_like_date(v, formats))
        if ok / len(strs) >= 0.8 or (NAME_HINT.search(f) and ok / len(strs) >= 0.5):
            out.append(f)
    return out
