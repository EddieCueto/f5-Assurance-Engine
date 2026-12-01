"""Stage 6: cross-source referential integrity + entity registry."""

from __future__ import annotations

from typing import Any

from ..schema import Record


def build_registries(all_records: list[Record], reg_cfg: dict, persisted: dict) -> dict[str, dict[str, dict]]:
    """registry name -> key -> selected fields. Falls back to the last persisted registry when the
    defining source is not part of the current batch (e.g. a single uploaded file)."""
    regs: dict[str, dict[str, dict]] = {}
    for name, rc in (reg_cfg or {}).items():
        rows = [r for r in all_records if r.source_file.split("/")[-1] == rc["source"] and r.parent_ref is None]
        if rows:
            reg: dict[str, dict] = {}
            for r in rows:
                key = r.values.get(rc["key"])
                if key is not None:
                    reg[key] = {f: r.values.get(f) for f in [rc["key"], *rc.get("fields", [])]}
                    reg[key]["_ref"] = r.source_ref
            regs[name] = reg
        elif name in persisted:
            regs[name] = persisted[name]
    return regs


def check_foreign_keys(rec: Record, fks: list[dict], regs: dict[str, dict]) -> None:
    for fk in fks or []:
        reg = regs.get(fk["registry"])
        if reg is None:
            continue
        v = rec.values.get(fk["field"])
        items = v if isinstance(v, list) else [v]
        for item in items:
            if item is None:
                continue
            if item not in reg:
                rec.flag("orphan_ref", fk["field"], f"{item} not found in {fk['registry']} registry")
        if not isinstance(v, list) and v in reg:
            rec.extra.setdefault("refs", {})[fk["registry"]] = reg[v]
        elif not isinstance(v, list):
            rec.extra.setdefault("refs", {}).setdefault(fk["registry"], {})


def reverse_coverage(records: list[Record], rc: list[dict], regs: dict[str, dict]) -> list[dict[str, Any]]:
    """Registry entries absent from this source (e.g. a registered service missing from the infra snapshot)."""
    missing = []
    for cov in rc or []:
        reg = regs.get(cov["registry"], {})
        present = {r.values.get(cov["field"]) for r in records if r.parent_ref is None}
        for key in sorted(set(reg) - present):
            missing.append({"registry": cov["registry"], "field": cov["field"], "key": key, "entry": reg[key]})
    return missing
