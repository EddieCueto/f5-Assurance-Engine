"""Requirement catalogue: turns any policy/standard PDF (already parsed into clause and table records) into a list
of atomic, citable requirements. Generic - nothing here knows about a particular standard.

* one requirement per normative sentence of a clause (must / shall / required / "is a finding" / definitions
  such as "is only considered successful if" that constrain how other requirements are tested);
* one requirement per row of a policy table that carries a threshold.

Each requirement keeps its exact sentence, clause, page reference, policy version, parsed scope (tiers, data
classifications, production/critical) and the thresholds extracted from that sentence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from typing import Any

from ..loaders.base import SourceBatch
from ..preprocess.pdf_clean import extract_thresholds
from .policy import current_policy_batches, policy_ref

SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")
OBLIGATION = re.compile(r"\b(must|shall|required to|is required|are required)\b", re.I)
PROHIBITION = re.compile(r"\b(must not|shall not|may not)\b", re.I)
FINDING = re.compile(r"\bis an? (finding|observation)\b", re.I)
CONDITION = re.compile(
    r"\b(only (?:be )?(?:considered|valid|counts?)|does not count|is not evidence|" r"does not cover|are void|is void|unless)\b", re.I
)
TIER = re.compile(r"\b(?:tier\s*([1-4])|T([1-4]))\b", re.I)
CLASSIFICATIONS = ["Public", "Internal", "Confidential", "Restricted"]


def modality(sentence: str) -> str | None:
    if PROHIBITION.search(sentence):
        return "prohibition"
    if FINDING.search(sentence):
        return "finding_rule"
    if OBLIGATION.search(sentence):
        return "obligation"
    if CONDITION.search(sentence):
        return "condition"
    return None


def parse_scope(text: str) -> dict[str, Any]:
    tiers = sorted({f"T{a or b}" for a, b in TIER.findall(text)})
    low = text.lower()
    return {
        "tiers": tiers or None,
        "data_classification": [c for c in CLASSIFICATIONS if c.lower() in low] or None,
        "production": "production" in low or None,
        "critical": bool(re.search(r"\bcritical\b", low)) or None,
        "all": bool(re.search(r"\ball (services|production)\b", low)) or None,
    }


ABBREV = re.compile(r"\b(e\.g|i\.e|etc|cf|vs|incl|approx)\.", re.I)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    protected = ABBREV.sub(lambda m: m.group(0).replace(".", "\x00"), text)  # "(e.g. T1 ...)" is not a break
    return [s.replace("\x00", ".").strip() for s in SENT_SPLIT.split(protected) if s.strip()]


def _clause_text(rec) -> str:
    return rec.values.get("text") or rec.raw.get("text") or ""


def build(batches: Iterable[SourceBatch], as_of: date) -> dict[str, Any]:
    """Catalogue of the policies in force at `as_of`."""
    policies, reqs = [], []
    for b in current_policy_batches(batches, as_of):
        ref = policy_ref(b)
        policies.append(ref)
        clauses: dict[str, dict] = {}
        for r in b.records:
            cid = r.values.get("clause_id")
            if r.doc_kind == "policy_clause" and cid:
                clauses[cid] = {
                    "clause": cid,
                    "title": r.values.get("title"),
                    "source_ref": r.source_ref,
                    "text": _clause_text(r),
                    "policy": ref,
                }
                n = 0
                for sent in split_sentences(_clause_text(r)):
                    mod = modality(sent)
                    if not mod:
                        continue
                    n += 1
                    reqs.append(
                        {
                            "id": f"{cid}.{n}",
                            "clause": cid,
                            "clause_title": r.values.get("title"),
                            "kind": "sentence",
                            "text": sent,
                            "modality": mod,
                            "scope": parse_scope(sent),
                            "thresholds": [{k: v for k, v in t.items() if k != "sentence"} for t in extract_thresholds(sent)],
                            "source_ref": r.source_ref,
                            "policy": ref,
                        }
                    )
            elif r.doc_kind == "policy_table" and cid:
                for th in r.extra.get("thresholds") or []:
                    row = th.get("row") or {}
                    key = next((v for v in row.values() if re.fullmatch(r"[A-Z]{1,10}(-[A-Z0-9]{1,10})+", str(v or ""))), None)
                    if not key:
                        continue
                    text = "; ".join(f"{k}: {v}" for k, v in row.items())
                    reqs.append(
                        {
                            "id": f"{cid}.{key}",
                            "clause": cid,
                            "clause_title": clauses.get(cid, {}).get("title"),
                            "kind": "table_row",
                            "row_key": key,
                            "text": text,
                            "modality": "obligation",
                            "scope": parse_scope(" ".join(str(v) for k, v in row.items() if k.lower() == "scope") or text),
                            "thresholds": [{k: v for k, v in th.items() if k not in ("row", "sentence")}],
                            "row": row,
                            "source_ref": r.source_ref,
                            "policy": ref,
                        }
                    )
        for c in clauses.values():
            c["requirements"] = [q["id"] for q in reqs if q["clause"] == c["clause"] and q["policy"] == ref]
            if not c["requirements"]:  # nothing normative detected: still listed, never dropped
                reqs.append(
                    {
                        "id": f"{c['clause']}.0",
                        "clause": c["clause"],
                        "clause_title": c["title"],
                        "kind": "clause",
                        "text": c["text"],
                        "modality": "informative",
                        "scope": parse_scope(c["text"]),
                        "thresholds": [],
                        "source_ref": c["source_ref"],
                        "policy": ref,
                    }
                )
                c["requirements"] = [f"{c['clause']}.0"]
    return {
        "policies": policies,
        "requirements": reqs,
        "clauses": sorted({q["clause"] for q in reqs}, key=lambda c: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", c)]),
    }
