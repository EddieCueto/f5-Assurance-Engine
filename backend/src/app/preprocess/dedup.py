"""Stage 11: duplicate keys and repeated free text."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from ..schema import Record


def text_hash(s: str) -> str:
    return hashlib.sha1(" ".join(s.lower().split()).encode()).hexdigest()[:16]


def check(records: list[Record], id_field: str | None) -> dict:
    out = {"duplicate_keys": 0, "repeated_text_groups": 0}
    if id_field:
        groups = defaultdict(list)
        for r in records:
            if r.parent_ref is None and r.values.get(id_field) is not None:
                groups[r.values[id_field]].append(r)
        for key, recs in groups.items():
            if len(recs) > 1:
                out["duplicate_keys"] += 1
                identical = all(x.values == recs[0].values for x in recs)
                for r in recs:
                    r.flag(
                        "duplicate_key", id_field, f"{key} appears {len(recs)}x ({'identical rows' if identical else 'conflicting rows'})"
                    )
    # free-text fields: strings with >= 6 words
    texts = defaultdict(list)
    for r in records:
        for k, v in r.values.items():
            if isinstance(v, str) and len(v.split()) >= 6:
                texts[(k, text_hash(v))].append(r)
    for (k, h), recs in texts.items():
        if len(recs) > 1:
            out["repeated_text_groups"] += 1
            for r in recs:
                r.extra.setdefault("repeated_text", {})[k] = {"hash": h, "count": len(recs)}
                r.flag("repeated_text", k, f"same text appears in {len(recs)} records (kept as separate events)")
    return out
