"""Preprocessing orchestrator: per-source stages, then cross-source stages.

Order: strings/nulls -> lists -> ids -> enums -> numerics -> typed values -> dates -> times ->
not-applicable -> required -> schema drift   (per source)
then registries -> foreign keys -> derived facts -> series (gaps/outliers/breaches) -> dedup -> coverage.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from typing import Any

from ..assurance.policy import table_thresholds as policy_thresholds
from ..config import source_config
from ..loaders.base import SourceBatch
from ..schema import Record
from . import dedup, derived, refs, series
from .conditions import evaluate
from .dates import _iso, detect_date_fields, normalize_date_field, to_ts
from .report import build_report
from .strings import apply_not_applicable, clean_record
from .values import apply_enums, apply_lists, apply_numeric, apply_typed_value, canonical_ids, detect_ids, detect_lists, detect_numeric

TIME_ROLES = ("event_time", "valid_from", "valid_to")


def _preprocess_tabular(batch: SourceBatch, scfg: dict) -> dict[str, Any]:
    recs = batch.records
    null_tokens = {t.lower() for t in scfg.get("null_tokens", [""])}
    id_pat = re.compile(scfg.get("id_pattern", r"^[A-Za-z]{1,10}(-[A-Za-z]{1,10})*-\d+$"), re.I)
    auto = scfg.get("auto_detect", True)
    for r in recs:
        clean_record(r, null_tokens)

    parents = [r for r in recs if r.parent_ref is None]
    fields = list(dict.fromkeys(k for r in parents for k in r.values))

    # identifiers
    id_fields = (
        set(filter(None, [scfg.get("id_field")]))
        | set(scfg.get("entity_fields", {}))
        | {fk["field"] for fk in scfg.get("foreign_keys", [])}
    )
    typed = scfg.get("typed_value") or {}
    reserved = {typed.get("value_field"), typed.get("unit_field")} - {None}

    list_fields = list(scfg.get("list_fields", []))
    if auto and batch.source_type == "csv":
        list_fields += detect_lists(parents, fields, scfg.get("list_separator", ","), set(list_fields) | id_fields | reserved)
    for r in recs:
        apply_lists(r, [f for f in list_fields if f in r.values], scfg.get("list_separator", ","))

    if auto:
        id_fields |= set(detect_ids(parents, [f for f in fields if f not in reserved], id_pat))
    for r in recs:
        canonical_ids(r, [f for f in id_fields if f in r.values], id_pat)

    # JSON children inherit the parent's identifiers (e.g. service_id) so they stay linked
    by_ref = {r.source_ref: r for r in parents}
    pid = scfg.get("id_field")
    for r in recs:
        if r.parent_ref and pid and pid not in r.values and r.parent_ref in by_ref:
            r.values[pid] = by_ref[r.parent_ref].values.get(pid)

    enums = scfg.get("enums", {})
    for r in recs:
        apply_enums(r, enums, scfg.get("upper_fields", []))

    date_cfg = scfg.get("dates", {})
    role_fields = {scfg[k] for k in TIME_ROLES if scfg.get(k)}
    date_fields = set(role_fields)
    if auto:
        date_fields |= set(detect_date_fields(parents, fields, date_cfg.get("formats", ["iso"]), id_fields | reserved | set(list_fields)))
        child_fields = list(dict.fromkeys(k for r in recs if r.parent_ref for k in r.values))
        child_recs = [r for r in recs if r.parent_ref]
        date_fields |= set(detect_date_fields(child_recs, child_fields, date_cfg.get("formats", ["iso"]), id_fields))

    int_fields = list(scfg.get("int_fields", []))
    num_fields = []
    if auto:
        num_fields = detect_numeric(
            parents,
            fields,
            scfg.get("numeric_min_ratio", 0.95),
            id_fields | date_fields | reserved | set(enums) | set(int_fields) | set(list_fields),
        )
    for r in recs:
        apply_numeric(r, [f for f in int_fields if f in r.values], as_int=True)
        apply_numeric(r, [f for f in num_fields if f in r.values], as_int=False)
        if typed:
            apply_typed_value(r, typed)

    date_reports = []
    for f in sorted(date_fields):
        targets = [r for r in recs if f in r.values]
        date_reports.append(normalize_date_field(targets, f, date_cfg, date_fields))

    # time roles
    obs_key = scfg.get("observed_at")
    for r in recs:
        for role in TIME_ROLES:
            fld = scfg.get(role)
            if fld and r.values.get(fld):
                r.times[role] = r.values[fld]
                r.times[role + "_ts"] = r.times.get("_ts", {}).get(fld)
        if obs_key and r.context.get(obs_key):
            p = _iso(str(r.context[obs_key]))
            if p:
                r.times["observed_at"] = p.isoformat()
                r.times["observed_at_ts"] = to_ts(p)
        conf = r.times.get("_conf", {})
        main = scfg.get("event_time") or scfg.get("valid_from")
        r.time_confidence = conf.get(main, "missing" if main else ("snapshot" if r.times.get("observed_at") else "none"))
        if not r.times.get("event_time") and r.times.get("observed_at"):
            r.times["event_time"] = r.times["observed_at"]
            r.times["event_time_ts"] = r.times["observed_at_ts"]

    for r in recs:
        apply_not_applicable(r, scfg.get("not_applicable", {}), evaluate)
        for f in scfg.get("required", []):
            if r.parent_ref is None and r.values.get(f) in (None, "", []):
                r.flag("missing_required", f, "required field is empty")

    # schema drift: keys present in < 50% of sibling records of the same type
    drift = {}
    by_type: dict[str, list[Record]] = {}
    for r in recs:
        by_type.setdefault(r.record_type, []).append(r)
    for rtype, group in by_type.items():
        if len(group) < 4:
            continue
        keys_of = {id(r): set(r.raw) | set(r.extra.get("children", {})) for r in group}
        freq = Counter(k for r in group for k in keys_of[id(r)])
        rare = {k for k, c in freq.items() if c / len(group) < 0.5}
        missing_common = {k for k, c in freq.items() if 0.5 <= c / len(group) < 1}
        for r in group:
            for k in rare & keys_of[id(r)]:
                r.flag("schema_drift", k, f"field present in only {freq[k]}/{len(group)} {rtype} records")
            for k in missing_common - keys_of[id(r)]:
                r.flag("missing_field", k, f"field absent here but present in {freq[k]}/{len(group)} records")
        if rare:
            drift[rtype] = sorted(rare)

    columns = {
        "id_fields": sorted(id_fields),
        "date_fields": sorted(date_fields),
        "int_fields": int_fields,
        "numeric_fields": num_fields,
        "list_fields": list_fields,
        "typed_value": typed or None,
        "date_columns": date_reports,
        "schema_drift": drift,
    }
    return columns


def _preprocess_pdf(batch: SourceBatch) -> dict[str, Any]:
    for r in batch.records:
        r.values = dict(r.raw)
        eff = r.context.get("policy_effective")
        if eff:
            r.times["valid_from"] = eff
            r.times["valid_from_ts"] = to_ts(date.fromisoformat(eff))
            r.times["event_time"] = eff
            r.times["event_time_ts"] = r.times["valid_from_ts"]
            r.time_confidence = "document_effective_date"
        terms = {t.lower() for t in r.extra.get("obligation_terms", [])}
        r.extra["obligation_strength"] = (
            2 if terms & {"must", "must not", "shall", "shall not", "required"} else 1 if terms & {"should"} else 0
        )
        if r.doc_kind == "policy_table":
            r.extra["obligation_strength"] = 2 if r.extra.get("thresholds") else 0
        for k in ("policy_doc_id", "policy_version"):
            if not r.context.get(k):
                r.flag("missing_policy_metadata", k, "not found in document header")
    return {"policy_meta": batch.meta.get("policy_meta")}


def preprocess(batches: list[SourceBatch], cfg: dict, as_of: date, persisted_registries: dict) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    scfgs = {b.source_file: source_config(b.source_file, cfg) for b in batches}
    for b in batches:
        if b.source_type == "pdf":
            columns[b.source_file] = _preprocess_pdf(b)
        else:
            columns[b.source_file] = _preprocess_tabular(b, scfgs[b.source_file])

    all_recs = [r for b in batches for r in b.records]
    regs = refs.build_registries(all_recs, cfg.get("registries", {}), persisted_registries)

    extras: dict[str, dict] = {}
    for b in batches:
        if b.source_type == "pdf":
            extras[b.source_file] = {}
            continue
        scfg = scfgs[b.source_file]
        ex: dict[str, Any] = {}
        for r in b.records:
            if r.parent_ref is None:
                refs.check_foreign_keys(r, scfg.get("foreign_keys", []), regs)
            derived.compute(r, scfg.get("derived", []) if r.parent_ref is None else [], as_of)
        if scfg.get("series"):
            scfg_s = scfg["series"]
            gaps, summary = series.find_gaps(b.records, scfg_s)
            for g in gaps:
                key_txt = ",".join(f"{k}={v}" for k, v in g["key"].items())
                gr = Record(
                    b.source_file,
                    b.source_type,
                    f"{b.source_file}#gap:{key_txt}@{g['period']}",
                    f"{b.records[0].record_type}_gap",
                    raw={},
                    values={**g["key"], scfg_s["period_field"]: g["period"]},
                    doc_kind="gap",
                )
                gr.times["event_time"] = g["period"]
                gr.times["event_time_ts"] = to_ts(date.fromisoformat(g["period"]))
                gr.time_confidence = "expected_period"
                gr.flag(
                    "missing_period",
                    scfg_s["period_field"],
                    f"no measurement for {key_txt} in period {g['period']} (series has {g['series_len']}/{summary['periods']})",
                )
                refs.check_foreign_keys(gr, scfg.get("foreign_keys", []), regs)
                b.records.append(gr)
            ex["series"] = summary
            if (scfg.get("typed_value") or {}).get("value_field"):
                ex["series"]["statistical_outliers"] = series.robust_outliers(
                    [r for r in b.records if r.doc_kind == "record"],
                    scfg_s["keys"],
                    "value_num",
                    float(scfg.get("outliers", {}).get("mad_z", 8.0)),
                )
            tfp = scfg.get("thresholds_from_policy")
            if tfp:
                # Thresholds come from the policy in force (never typed into config): if the PDF changes,
                # the breach facts change with it. Provenance is kept on every derived fact.
                tkey = tfp.get("record_key") or next((k for k in scfg_s["keys"] if k.startswith("control")), scfg_s["keys"][-1])
                pol = policy_thresholds(batches, as_of, tfp.get("key_column", "Control"))
                recs_t = [r for r in b.records if r.doc_kind == "record"]
                ex["series"]["threshold_facts"] = series.breaches(recs_t, scfg_s, pol, tkey)
                ex["series"]["threshold_source"] = {k: v["source"] for k, v in pol.items()}
                for r in recs_t:
                    th = pol.get(r.values.get(tkey))
                    if th is None:
                        r.flag(
                            "threshold_unavailable",
                            tkey,
                            f"no threshold for {r.values.get(tkey)} in the policy in force (breach undetermined)",
                        )
                    else:
                        s_ = th["source"]
                        r.extra.setdefault("derived", {})["threshold_source"] = (
                            f"{s_['doc_id']} v{s_['version']} {s_['clause']} table ({s_['phrase']})"
                        )
        ex["dedup"] = dedup.check([r for r in b.records if r.doc_kind == "record"], scfg.get("id_field"))
        missing = refs.reverse_coverage(b.records, scfg.get("reverse_coverage", []), regs)
        for m in missing:
            mr = Record(
                b.source_file,
                b.source_type,
                f"{b.source_file}#missing:{m['field']}={m['key']}",
                f"{b.records[0].record_type if b.records else 'record'}_missing_entity",
                raw={},
                values={m["field"]: m["key"]},
                doc_kind="gap",
                context=dict(b.meta.get("context", {})),
            )
            mr.extra.setdefault("refs", {})[m["registry"]] = m["entry"]
            mr.flag(
                "registry_entry_missing_from_source",
                m["field"],
                f"{m['key']} is in the {m['registry']} registry but absent from {b.source_file}",
            )
            obs = scfg.get("observed_at")
            if obs and mr.context.get(obs):
                p = _iso(str(mr.context[obs]))
                if p:
                    mr.times.update(observed_at=p.isoformat(), observed_at_ts=to_ts(p), event_time=p.isoformat(), event_time_ts=to_ts(p))
                    mr.time_confidence = "snapshot"
            b.records.append(mr)
        ex["registry_coverage_missing"] = [m["key"] for m in missing]
        extras[b.source_file] = ex

    reports = {
        b.source_file: build_report(
            b.source_file, b.meta, b.records, b.quarantine, b.source_flags, columns[b.source_file], extras.get(b.source_file, {})
        )
        for b in batches
    }
    return {"reports": reports, "registries": regs, "configs": scfgs}
