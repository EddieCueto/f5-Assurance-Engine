"""Per-source data-quality report."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from ..schema import Record


def build_report(
    source: str,
    batch_meta: dict,
    records: list[Record],
    quarantine: list,
    source_flags: list,
    columns: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    counts: Counter = Counter()
    by_field: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list] = defaultdict(list)
    severities: dict[str, str] = {}
    for r in records:
        for f in r.flags:
            counts[f.code] += 1
            severities[f.code] = f.severity
            if f.field:
                by_field[f.code][f.field] += 1
            if len(examples[f.code]) < 5:
                examples[f.code].append({"ref": r.source_ref, "field": f.field, "detail": f.detail})
    kinds = Counter(r.doc_kind for r in records)
    return {
        "source": source,
        "records": len(records),
        "records_by_kind": dict(kinds),
        "records_with_warnings": sum(1 for r in records if any(f.severity == "warn" for f in r.flags)),
        "flags": {
            code: {"count": n, "severity": severities[code], "by_field": dict(by_field.get(code, {})), "examples": examples[code]}
            for code, n in counts.most_common()
        },
        "quarantine": quarantine,
        "source_flags": source_flags,
        "columns": columns,
        "meta": {k: v for k, v in batch_meta.items() if k not in ("context",)},
        **extra,
    }
