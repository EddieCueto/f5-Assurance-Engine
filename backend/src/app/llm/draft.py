"""Part B2: draft `standards:` bindings (config/requirements.yaml) for a policy from its own text, for human review.

  1. data schema summary   - record types, fields, types, null rates, sample values of the current evaluation
  2. shortlist             - templates ranked by the units in the sentence + NLI(sentence, template description);
                             candidate fields by bge similarity (sentence <-> "record type field: samples")
  3. LLM, two calls        - choose a template (enum: top-3 + manual); fill its slots (enums: shortlisted record
                             types / fields; units only from that sentence). No numeric slots exist: every value is
                             emitted as {from_policy: {unit}} - the same rule as hand-written bindings.
  4. standard-level blocks - entities / exceptions / period drafted deterministically, marked for review
  5. validation + dry run  - from_policy resolves, fields exist, then engine.assess() with the draft (non-official)
The engine never writes requirements.yaml: accepted bindings are exported as YAML for a human to commit.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Optional

import numpy as np
import yaml

from ..assurance import engine
from ..assurance.checks import INSUFFICIENT, NON_COMPLIANT, NOT_APPLICABLE, SEVERITY, TEMPLATE_SPECS
from . import nli
from .runtime import Disabled, get_runtime

BIND_MODALITIES = {"obligation", "prohibition"}
CITE_MODALITIES = {"condition", "finding_rule"}
SKIP_FIELDS = {"as_of", "refs"}
MAX_FIELDS = 14


# ---------------------------------------------------------------- 1. data schema
def ftype(vals: list) -> str:
    vs = [v for v in vals if v is not None]
    if not vs:
        return "unknown"
    if all(isinstance(v, bool) for v in vs):
        return "bool"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vs):
        return "number"
    if all(isinstance(v, list) for v in vs):
        return "list"
    if all(isinstance(v, str) and re.match(r"^\d{4}-\d{2}-\d{2}", v) for v in vs):
        return "date"
    if all(isinstance(v, str) for v in vs):
        return "string"
    return "mixed"


def data_schema(docs: list, evidence_key: str) -> dict[str, dict]:
    by_type: dict[str, list] = defaultdict(list)
    for d in docs:
        if d.doc_kind == "record" and d.source_type != "pdf":
            by_type[d.record_type].append(d.fields or {})
    out = {}
    for rt, rows in by_type.items():
        if not any(evidence_key in r for r in rows):
            continue
        fields = {}
        for k in sorted({k for r in rows for k in r}):
            if k in SKIP_FIELDS or isinstance(rows[0].get(k), dict):
                continue
            vals = [r.get(k) for r in rows]
            t = ftype(vals)
            samples = [v for v in dict.fromkeys(json.dumps(v, default=str) for v in vals if v is not None)][:3]
            fields[k] = {"type": t, "null_rate": round(sum(v is None for v in vals) / len(vals), 2), "samples": samples}
        out[rt] = {"rows": len(rows), "fields": fields}
    return out


# ---------------------------------------------------------------- helpers
def unique_phrase(q: dict, reqs: list[dict]) -> str:
    words = q["text"].split()
    others = [r["text"].lower() for r in reqs if r["clause"] == q["clause"] and r["id"] != q["id"]]
    for n in range(4, len(words) + 1):
        p = " ".join(words[:n]).rstrip(",;:")
        if not any(p.lower() in o for o in others):
            return p
    return q["text"]


def units_of(q: dict) -> list[str]:
    return list(dict.fromkeys(t["unit"] for t in q["thresholds"] if t.get("unit")))


def _sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Shortlister:
    def __init__(self, schema: dict[str, dict]):
        from .. import embed

        self.schema = schema
        self.items = [(rt, f, meta) for rt, s in schema.items() for f, meta in s["fields"].items()]
        texts = [
            f"{rt.replace('_', ' ').replace('.', ' ')} {f.replace('_', ' ').replace('.', ' ')}: {', '.join(m['samples'])}"
            for rt, f, m in self.items
        ]
        self.vec = np.asarray(embed.embed_docs(texts)) if texts else np.zeros((0, 1))
        descs = {t: s["description"] for t, s in TEMPLATE_SPECS.items()}
        self.tdesc = descs

    def fields(self, sentence: str, k: int = MAX_FIELDS) -> list[tuple[str, str, dict, float]]:
        from .. import embed

        sims = self.vec @ np.asarray(embed.embed_query(sentence))
        order = np.argsort(-sims)[:k]
        return [(*self.items[i], float(sims[i])) for i in order]

    def templates(self, q: dict, k: int = 3) -> list[dict]:
        units = set(units_of(q))
        names = list(TEMPLATE_SPECS)
        probs = nli.entailment([q["text"]] * len(names), [f"This requirement is about the following: {self.tdesc[n]}" for n in names])
        scored = []
        for n, p in zip(names, probs):
            tu = set(TEMPLATE_SPECS[n]["units"])
            unit_score = 1.0 if (units and units & tu) else (0.5 if not units and not tu else 0.0)
            if q.get("kind") == "table_row":
                unit_score = 1.0 if n == "control_performance" else 0.0
            scored.append({"template": n, "score": round(0.6 * unit_score + 0.4 * float(p), 4), "nli": round(float(p), 4)})
        return sorted(scored, key=lambda s: -s["score"])[:k]


# ---------------------------------------------------------------- 3. LLM prompts / schemas
SYSTEM = (
    "You map requirements of an operational-resilience standard to automated checks over the available data. "
    "Only use the record types and fields offered. Never invent numbers: thresholds always come from the "
    "requirement text. If no check fits, answer manual."
)


def choose_schema(cands: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"template": {"type": "string", "enum": cands + ["manual"]}, "reason": {"type": "string", "maxLength": 200}},
        "required": ["template", "reason"],
    }


def _slot_enum(kind: str, fields: list[tuple], schema: dict, entity_rt: Optional[str]) -> list[str]:
    if kind in ("record_type", "child_record_type"):
        rts = list(dict.fromkeys(rt for rt, *_ in fields))
        if kind == "child_record_type":
            rts = [r for r in rts if "." in r] or rts
        return rts or list(schema)
    if kind.startswith("field") or kind.startswith("fields"):
        want = set(kind.split(":")[1].split("|")) if ":" in kind else {"any"}
        out = [f"{rt}::{f}" for rt, f, m, _ in fields if "any" in want or m["type"] in want]
        if not out:  # widen to the whole schema for this type
            out = [f"{rt}::{f}" for rt, s in schema.items() for f, m in s["fields"].items() if "any" in want or m["type"] in want][:30]
        return out or ["none"]
    if kind == "entity_fields":
        return [f for f in (schema.get(entity_rt, {}).get("fields") or {})] or ["none"]
    return []


def fill_schema(template: str, q: dict, fields: list[tuple], schema: dict, entity_rt: str, tiers: list[str]) -> dict:
    props: dict[str, Any] = {}
    for slot, kind in TEMPLATE_SPECS[template]["slots"].items():
        if kind == "unit":
            props[slot] = {"type": "string", "enum": units_of(q) or ["none"]}
        elif kind == "conditions":
            fe = _slot_enum("field:any", fields, schema, entity_rt)
            props[slot] = {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "field": {"type": "string", "enum": fe},
                        "kind": {"type": "string", "enum": ["is_true", "present", "threshold", "max_age"]},
                        "unit": {"type": "string", "enum": units_of(q) or ["none"]},
                    },
                    "required": ["field", "kind", "unit"],
                },
            }
        elif kind.startswith("fields") or kind == "entity_fields":
            props[slot] = {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "string", "enum": _slot_enum(kind, fields, schema, entity_rt)},
            }
        else:
            props[slot] = {"type": "string", "enum": _slot_enum(kind, fields, schema, entity_rt)}
    props["scope"] = {"type": "string", "enum": ["as_parsed", "all", "tiers"]}
    props["tiers"] = {"type": "array", "maxItems": len(tiers), "items": {"type": "string", "enum": tiers or ["none"]}}
    props["interpretation"] = {"type": "string", "maxLength": 200}
    props["confidence"] = {"type": "string", "enum": ["low", "medium", "high"]}
    return {"type": "object", "additionalProperties": False, "properties": props, "required": list(props)}


def _fields_text(fields: list[tuple]) -> str:
    return "\n".join(f"- {rt}::{f} ({m['type']}; e.g. {', '.join(m['samples'])})" for rt, f, m, _ in fields)


def to_params(template: str, filled: dict, q: dict) -> tuple[dict, list[str]]:
    """LLM slot values -> binding params. Values only ever as from_policy references."""
    problems, p = [], {}
    strip = lambda x: x.split("::", 1)[1] if isinstance(x, str) and "::" in x else x
    for slot, kind in TEMPLATE_SPECS[template]["slots"].items():
        v = filled.get(slot)
        if kind == "unit":
            if v in (None, "none"):
                problems.append(f"{slot}: no value of the needed kind in the requirement text")
            else:
                p[slot] = {"from_policy": {"unit": v}}
        elif kind == "conditions":
            conds = []
            for c in v or []:
                f = strip(c["field"])
                if c["kind"] == "is_true":
                    conds.append({"field": f, "eq": True})
                elif c["kind"] == "present":
                    conds.append({"field": f, "present": True})
                elif c["unit"] == "none":
                    problems.append(f"condition on {f}: {c['kind']} needs a value from the text, none available")
                else:
                    conds.append(
                        {"field": f, ("threshold" if c["kind"] == "threshold" else "max_age"): {"from_policy": {"unit": c["unit"]}}}
                    )
            p[slot] = conds
        elif isinstance(v, list):
            p[slot] = [strip(x) for x in v if x != "none"]
        else:
            p[slot] = strip(v)
    if template == "record_value" and isinstance(p.get("field"), str):
        p["transform"] = "count" if filled.get("_field_type") == "list" else None
    return p, problems


# ---------------------------------------------------------------- 4. standard-level blocks (deterministic)
def standard_blocks(doc_id: str, docs: list, reqs: list[dict], cfg_registries: dict, applies_to: str) -> dict:
    name, reg = next(iter((cfg_registries or {}).items()), (None, {}))
    ent_rows = [d for d in docs if d.doc_kind == "record" and d.source_file.split("/")[-1] == reg.get("source")]
    key = reg.get("key", "id")
    rt = ent_rows[0].record_type if ent_rows else None
    tiers_seen = sorted({t for q in reqs for t in (q["scope"].get("tiers") or [])})
    tier_field, in_scope = None, None
    for f in sorted({k for d in ent_rows for k in (d.fields or {})}):
        vals = {str((d.fields or {}).get(f)) for d in ent_rows}
        if tiers_seen and set(tiers_seen) <= vals and all(re.fullmatch(r"T\d", v) for v in vals if v != "None"):
            tier_field = f
        common = Counter(str((d.fields or {}).get(f)) for d in ent_rows).most_common(1)
        if (
            common
            and common[0][0] not in ("None", "")
            and re.search(rf"\b{re.escape(common[0][0])}\b", applies_to or "", re.I)
            and len(common[0][0]) > 3
            and in_scope is None
        ):
            in_scope = {"field": f, "eq": common[0][0]}
    clause_ids = {q["clause"] for q in reqs}
    exc = None
    for rtype in sorted({d.record_type for d in docs if d.doc_kind == "record"}):
        rows = [d.fields or {} for d in docs if d.record_type == rtype and d.doc_kind == "record"]
        cf = next((f for f in rows[0] if rows and sum(str(r.get(f)) in clause_ids for r in rows) >= max(1, len(rows) // 2)), None)
        if cf and any(key in r for r in rows):
            fl = list(rows[0])
            pick = lambda pat, date=None, fl=fl, rows=rows: next(
                (f for f in fl if re.search(pat, f) and (date is None or (ftype([r.get(f) for r in rows]) == "date") == date)), None
            )
            exc = {
                "clause": next(
                    (q["clause"] for q in reqs if re.search(r"\bexceptions?\b", q["text"], re.I) and q["modality"] == "condition"), None
                ),
                "record_type": rtype,
                "id_field": pick(r"(^|_)id$") or pick(r"_id$"),
                "entity_field": key,
                "clause_field": cf,
                "approver_field": pick(r"approv", False),
                "approved_on_field": pick(r"approv", True),
                "expires_field": pick(r"expir", True),
                "pending_field": pick(r"pending"),
                "applies_to": [NON_COMPLIANT, "observation", INSUFFICIENT],
            }
            break
    return {
        "entities": {
            "record_type": rt,
            "key": key,
            "tier_field": tier_field or "tier",
            "tier_order": tiers_seen,
            **({"in_scope": in_scope} if in_scope else {}),
        },
        "evidence_key": key,
        "series_period_start": "policy_effective",
        **({"exceptions": exc} if exc else {}),
        "by_design": [],
    }


# ---------------------------------------------------------------- main
def draft(
    doc_id: str, ctx: dict, catalogue: dict, cfg: dict, only: Optional[list[str]] = None, progress: Callable[[str], None] = lambda m: None
) -> dict[str, Any]:
    t0 = time.time()
    pol = next((p for p in catalogue["policies"] if p["doc_id"] == doc_id), None)
    if pol is None:
        raise ValueError(f"policy {doc_id} is not in force in the current evaluation")
    reqs = [q for q in catalogue["requirements"] if q["policy"]["doc_id"] == doc_id]
    docs = ctx["docs"]
    pm = next(((b.meta.get("policy_meta") or {}) for b in ctx["batches"] if (b.meta.get("policy_meta") or {}).get("doc_id") == doc_id), {})
    blocks = standard_blocks(doc_id, docs, reqs, cfg.get("registries", {}), json.dumps(pm))
    key = blocks["evidence_key"]
    schema = data_schema(docs, key)
    sl = Shortlister(schema)
    rt = get_runtime()
    tiers = blocks["entities"]["tier_order"]
    targets = [q for q in reqs if (q["modality"] in BIND_MODALITIES or q["kind"] == "table_row") and (not only or q["id"] in only)]
    bindings, manual, calls = [], [], []
    for i, q in enumerate(targets):
        progress(f"{i + 1}/{len(targets)} {q['id']}")
        temps = sl.templates(q)
        fields = sl.fields(q["text"])
        cites = [
            {"clause": c["clause"], "contains": unique_phrase(c, reqs)}
            for c in reqs
            if c["clause"] == q["clause"] and c["modality"] in CITE_MODALITIES
        ]
        base = {
            "requirement": q["id"],
            "text": q["text"],
            "source_ref": q["source_ref"],
            "shortlist": {"templates": temps, "fields": [f"{a}::{b}" for a, b, *_ in fields]},
        }
        try:
            ch, prov1 = rt.generate_json(
                [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": f"REQUIREMENT ({q['id']}): {q['text']}\n\nCANDIDATE CHECKS:\n"
                        + "\n".join(f"- {t['template']}: {TEMPLATE_SPECS[t['template']]['description']}" for t in temps)
                        + "\n\nWhich check tests this requirement? JSON: template, reason.",
                    },
                ],
                choose_schema([t["template"] for t in temps]),
                max_tokens=120,
            )
        except Disabled:
            manual.append({**base, "reason": "LLM disabled"})
            continue
        calls.append(prov1)
        tpl = ch.get("template")
        if tpl in (None, "manual"):
            manual.append({**base, "reason": ch.get("reason") or "no automated check fits"})
            continue
        unit_runs = units_of(q) if tpl == "record_value" and len(units_of(q)) > 1 else [None]
        for u in unit_runs:
            q_u = {**q, "thresholds": [t for t in q["thresholds"] if u is None or t.get("unit") == u]}
            fs = fill_schema(tpl, q_u, fields, schema, blocks["entities"]["record_type"], tiers)
            user = (
                f"REQUIREMENT ({q['id']}): {q['text']}\nCHECK: {tpl} - {TEMPLATE_SPECS[tpl]['description']}\n"
                + (f"Fill it for the '{u}' value only.\n" if u else "")
                + f"Parsed scope: {json.dumps({k: v for k, v in q['scope'].items() if v})}\n"
                f"AVAILABLE FIELDS (record_type::field):\n{_fields_text(fields)}\n\n"
                "Fill every slot. scope: as_parsed unless the parsed scope is wrong; explain any change in interpretation."
            )
            filled, prov2 = rt.generate_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], fs, max_tokens=320)
            calls.append(prov2)
            if "_invalid_json" in filled:
                manual.append({**base, "reason": "model output was not valid JSON"})
                continue
            fmeta = {f"{a}::{b}": m for a, b, m, _ in fields}
            if tpl == "record_value":
                filled["_field_type"] = (fmeta.get(filled.get("field")) or {}).get("type")
            params, problems = to_params(tpl, filled, q_u)
            if q["kind"] == "table_row":
                fr = next(
                    (c for c in reqs if c["clause"] == q["clause"] and any(t.get("unit") == "consecutive_week" for t in c["thresholds"])),
                    None,
                )
                if fr:
                    params["finding_run"] = {
                        "from_policy": {"match": {"clause": fr["clause"], "contains": unique_phrase(fr, reqs)}, "unit": "consecutive_week"}
                    }
                else:
                    problems.append("no 'consecutive' run length found in this clause")
            b = {
                "id": f"{q['id']}.{tpl}" + (f".{u}" if u else ""),
                "check": tpl,
                "match": (
                    {"clause": q["clause"], "table_row": q["row_key"]}
                    if q["kind"] == "table_row"
                    else {"clause": q["clause"], "contains": unique_phrase(q, reqs)}
                ),
                "params": params,
                "cites": cites,
            }
            if filled.get("scope") == "all":
                b["scope"] = {"all": True}
            elif filled.get("scope") == "tiers" and filled.get("tiers"):
                b["scope"] = {"tiers": [t for t in filled["tiers"] if t != "none"]}
            if b.get("scope") or (filled.get("interpretation") or "").strip():
                b["interpretation"] = (filled.get("interpretation") or "").strip() or "scope changed by the drafter"
            bindings.append(
                {
                    **base,
                    "binding": b,
                    "rationale": ch.get("reason"),
                    "confidence": filled.get("confidence"),
                    "problems": problems,
                    "review": None,
                    "llm": {"choose": ch, "fill": filled},
                }
            )

    draft_obj = {
        "doc_id": doc_id,
        "policy": pol,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "standard": blocks,
        "bindings": bindings,
        "manual": manual,
        "schema_summary": {k: {"rows": v["rows"], "fields": len(v["fields"])} for k, v in schema.items()},
        "provenance": {
            "model": rt.name if hasattr(rt, "name") else str(rt),
            "calls": len(calls),
            "llm_seconds": round(sum(c["seconds"] for c in calls), 1),
            "prompt_shas": sorted({c["prompt_sha"] for c in calls})[:3],
            "catalogue_sha": _sha([q["text"] for q in reqs]),
            "data_sha": _sha(sorted(schema)),
            "seconds": None,
        },
    }
    validate(draft_obj, ctx)
    draft_obj["provenance"]["seconds"] = round(time.time() - t0, 1)
    return draft_obj


# ---------------------------------------------------------------- 5. validation + dry run
def to_standard(d: dict, only_accepted: bool = False) -> dict:
    std = {"policy": d["doc_id"], **copy.deepcopy(d["standard"]), "bindings": []}
    for b in d["bindings"]:
        if only_accepted and (b.get("review") or {}).get("decision") != "accept":
            continue
        bb = copy.deepcopy(b["binding"])
        m = bb["match"]
        if "table_row" in m:  # engine expands table rows by clause; keep this one row only
            bb["match"] = {"clause": m["clause"], "table_rows": True, "row": m["table_row"]}
        std["bindings"].append(bb)
    return std


def validate(d: dict, ctx: dict) -> None:
    schema = data_schema(ctx["docs"], d["standard"]["evidence_key"])
    known = {(rt, f) for rt, s in schema.items() for f in s["fields"]}
    for b in d["bindings"]:
        p = b["binding"]["params"]
        rtype = p.get("record_type") or p.get("running_record_type")
        probs = list(b.get("problems") or [])
        if rtype and rtype not in schema:
            probs.append(f"record type {rtype} not in the data")
        slots = TEMPLATE_SPECS.get(b["binding"]["check"], {}).get("slots", {})
        if b["binding"]["check"] not in TEMPLATE_SPECS:
            probs.append(f"unknown check template {b['binding']['check']}")
        for k, kind in slots.items():
            if not (kind.startswith("field") or kind == "conditions") or k not in p:
                continue
            vals = p[k] if isinstance(p[k], list) else [p[k]]
            for x in vals:
                x = x.get("field") if isinstance(x, dict) else x
                if isinstance(x, str) and rtype and (rtype, x) not in known:
                    probs.append(f"field {x} not found in {rtype}")
        if re.search(r'"(threshold|window|max_age|value)":\s*-?\d', json.dumps(p)):
            probs.append("literal number in params (values must come from the policy)")
        b["validation"] = {"ok": not probs, "problems": probs}
    # dry run (non-official): assess with the draft only
    std = to_standard(d)
    res = engine.assess(ctx["docs"], ctx["batches"], ctx["as_of"], bindings={"standards": [std]})
    by_b: dict[str, Counter] = defaultdict(Counter)
    for v in res["verdicts"]:
        by_b[v["binding"].split("[")[0]][v["status"]] += 1
    for b in d["bindings"]:
        c = by_b.get(b["binding"]["id"], Counter())
        n = sum(c.values())
        flags = []
        if n == 0:
            flags.append("produced no verdicts")
        elif c[INSUFFICIENT] == n:
            flags.append("every verdict is insufficient_evidence (wrong field or record type?)")
        elif c[NOT_APPLICABLE] == n:
            flags.append("every verdict is not_applicable (wrong scope?)")
        errs = [
            v
            for v in res["verdicts"]
            if v["binding"].split("[")[0] == b["binding"]["id"]
            and any("check error" in r or "cannot be assessed" in r for r in v["reasons"])
        ]
        if errs:
            flags.append(f"{len(errs)} verdict(s) could not be evaluated: {errs[0]['reasons'][0][:160]}")
        b["dry_run"] = {"counts": {s: c[s] for s in SEVERITY if c[s]}, "flags": flags}
        if flags:
            b["validation"]["ok"] = False
            b["validation"]["problems"] = b["validation"]["problems"] + flags
    d["dry_run"] = {
        "verdicts": len(res["verdicts"]),
        "counts": res["posture"]["counts"],
        "requirement_status": dict(Counter(v["status"] for v in res["requirement_status"].values())),
    }
    d["_dry_verdicts"] = {f"{(v['requirement'] or {}).get('id')}|{v['entity']}|{v['binding']}": v["status"] for v in res["verdicts"]}


def export_yaml(d: dict) -> str:
    std = to_standard(d, only_accepted=True)
    head = (
        f"# Draft bindings for {d['doc_id']} v{d['policy']['version']} - generated {d['created_at']} by {d['provenance']['model']}\n"
        "# Only bindings accepted by a reviewer are included. Review entities/exceptions blocks before committing.\n"
    )
    return head + yaml.safe_dump({"standards": [std]}, sort_keys=False, allow_unicode=True, width=120)


# ---------------------------------------------------------------- leave-one-out comparison
def compare(d: dict, hand_std: dict, ctx: dict, official: dict) -> dict[str, Any]:
    reqs = [q for q in official["catalogue"]["requirements"] if q["policy"]["doc_id"] == d["doc_id"]]
    hand = []
    for b in hand_std.get("bindings", []):
        if b["match"].get("table_rows"):
            for q in reqs:
                if q["clause"] == b["match"]["clause"] and q["kind"] == "table_row":
                    hand.append((q["id"], b))
        else:
            q = engine.find_requirement(reqs, b["match"])
            if q:
                hand.append((q["id"], b))
    drafted = defaultdict(list)
    for x in d["bindings"]:
        drafted[x["requirement"]].append(x["binding"])

    def fields_of(p):
        out = set()
        for k, v in (p or {}).items():
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, dict) and "field" in x:
                    out.add(x["field"])
                elif isinstance(x, str) and k.endswith(("field", "fields", "_true")) or k == "field":
                    out.add(x)
        return {f for f in out if isinstance(f, str)}

    def units_in(p):
        return set(re.findall(r'"unit":\s*"([^"]+)"', json.dumps(p or {})))

    def scope_of(b):
        s = b.get("scope") or {}
        return "all" if s.get("all") else (",".join(s["tiers"]) if s.get("tiers") else "as_parsed")

    rows = []
    for rid, hb in hand:
        cands = drafted.get(rid, [])
        best = max(
            cands, key=lambda db: (db["check"] == hb["check"]) * 4 + len(fields_of(db["params"]) & fields_of(hb["params"])), default=None
        )
        if best is None:
            rows.append({"requirement": rid, "hand": hb["id"], "drafted": None})
            continue
        hp, dp = hb.get("params", {}), best["params"]
        rows.append(
            {
                "requirement": rid,
                "hand": hb["id"],
                "drafted": best["id"],
                "template": best["check"] == hb["check"],
                "record_type": (dp.get("record_type") or dp.get("running_record_type"))
                == (hp.get("record_type") or hp.get("running_record_type")),
                "fields": fields_of(dp) == fields_of(hp),
                "fields_overlap": round(len(fields_of(dp) & fields_of(hp)) / max(1, len(fields_of(hp))), 2),
                "units": units_in(dp) == units_in(hp),
                "scope": scope_of(best) == scope_of(hb),
            }
        )
    n = len(rows)
    rate = lambda k: round(sum(1 for r in rows if r.get(k)) / n, 3) if n else None

    # dry-run verdict agreement per (requirement, entity): worst status across that requirement's bindings
    def worst_map(verdicts):
        m: dict[tuple, list] = defaultdict(list)
        for v in verdicts:
            if v.get("requirement"):
                m[(v["requirement"]["id"], v["entity"])].append(v["status"])
        return {k: engine.worst(s) for k, s in m.items()}

    off = worst_map(official["verdicts"])
    dry = defaultdict(list)
    for k, s in d.get("_dry_verdicts", {}).items():
        rid, ent, _ = k.split("|", 2)
        dry[(rid, ent)].append(s)
    dry = {k: engine.worst(v) for k, v in dry.items()}
    common = [k for k in off if k in dry]
    return {
        "hand_bindings": n,
        "drafted_for": sum(1 for r in rows if r.get("drafted")),
        "rates": {k: rate(k) for k in ("template", "record_type", "fields", "units", "scope")},
        "verdict_agreement": round(sum(off[k] == dry[k] for k in common) / len(common), 3) if common else None,
        "verdicts_compared": len(common),
        "rows": rows,
    }
