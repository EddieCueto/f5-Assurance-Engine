"""End-to-end ingest: load -> preprocess/DQ -> render text -> chunk -> intensity -> embed -> Qdrant."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from qdrant_client import models

from . import embed, store
from .config import load_config, source_config
from .intensity.combine import score_records
from .loaders import loader_for
from .loaders.base import SourceBatch
from .normalize.chunking import chunk
from .normalize.text import render
from .preprocess.dedup import text_hash
from .preprocess.run import preprocess
from .schema import Document, Record
from .state import get_state

MENTION_RE = re.compile(r"\b[A-Z]{1,10}(?:-[A-Z]{1,10})*-\d+\b")


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, float) and v != v:
        return None
    return v


def _entities(rec: Record, scfg: dict, text: str) -> dict[str, list[str]]:
    ents: dict[str, list[str]] = {}
    for fld, etype in (scfg.get("entity_fields") or {}).items():
        v = rec.values.get(fld)
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, str) and x:
                ents.setdefault(etype, []).append(x)
    if rec.source_type == "pdf":
        if rec.values.get("clause_id"):
            ents["clause"] = [rec.values["clause_id"]]
        if rec.context.get("policy_doc_id"):
            ents["policy"] = [rec.context["policy_doc_id"]]
        for row in rec.extra.get("table_rows", []) or []:
            for cell in row.values():
                for m in MENTION_RE.findall(cell or ""):
                    if m.startswith("CT-"):
                        ents.setdefault("control", []).append(m)
    ents["mentions"] = sorted(set(MENTION_RE.findall(text)))
    return {k: sorted(set(v)) for k, v in ents.items() if v}


def build_documents(batches: list[SourceBatch], configs: dict[str, dict], as_of: date) -> tuple[list[Document], list[Record], list[dict]]:
    now = datetime.now(UTC).isoformat()
    docs, recs, icfgs = [], [], []
    for b in batches:
        scfg = configs[b.source_file]
        pmeta = b.meta.get("policy_meta")
        for rec in b.records:
            text = render(rec, scfg)
            parts = chunk(text) if (rec.source_type == "pdf" or len(text.split()) > 220) else [text]
            for i, part in enumerate(parts):
                doc_id = rec.source_ref + (f"&chunk={i}" if len(parts) > 1 else "")
                derived = rec.extra.get("derived", {})
                fields = {**rec.values, **{f"derived.{k}": v for k, v in derived.items()}}
                extra = {
                    k: v
                    for k, v in rec.extra.items()
                    if k in ("thresholds", "obligation_strength", "obligation_terms", "table_rows", "repeated_text", "invalid_values")
                }
                fields.update(extra)
                fields["refs"] = rec.extra.get("refs", {})
                fields["as_of"] = as_of.isoformat()
                t = rec.times
                doc = Document(
                    id=doc_id,
                    source_file=rec.source_file,
                    source_type=rec.source_type,
                    source_ref=rec.source_ref,
                    record_type=rec.record_type,
                    doc_kind=rec.doc_kind if len(parts) == 1 or rec.doc_kind != "record" else "chunk",
                    parent_ref=rec.parent_ref,
                    entities=_entities(rec, scfg, part),
                    text=part,
                    text_hash=text_hash(part),
                    fields=_jsonable(fields),
                    raw=_jsonable({k: v for k, v in rec.raw.items()}),
                    event_time=t.get("event_time"),
                    event_ts=t.get("event_time_ts"),
                    valid_from=t.get("valid_from"),
                    valid_from_ts=t.get("valid_from_ts"),
                    valid_to=t.get("valid_to"),
                    valid_to_ts=t.get("valid_to_ts"),
                    observed_at=t.get("observed_at"),
                    time_confidence=rec.time_confidence,
                    dq_flags=rec.flags,
                    dq_codes=sorted({f.code for f in rec.flags}),
                    policy_meta=({k: pmeta.get(k) for k in ("doc_id", "version", "effective_date", "title", "owner")} if pmeta else None),
                    ingested_at=now,
                )
                docs.append(doc)
                recs.append(rec)
                icfgs.append(scfg.get("intensity", {}))
    return docs, recs, icfgs


def _version_key(v: str | None) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "0"))


def update_policy_validity() -> None:
    """Versions of the same policy doc_id: older versions get valid_to = next version's effective date."""
    metas = store.scroll(models.Filter(must=[models.FieldCondition(key="doc_kind", match=models.MatchValue(value="policy_meta"))]))
    by_doc: dict[str, list[dict]] = {}
    for m in metas:
        pm = m.get("policy_meta") or {}
        by_doc.setdefault(pm.get("doc_id") or m["source_file"], []).append(m)
    for versions in by_doc.values():
        versions.sort(key=lambda m: _version_key((m.get("policy_meta") or {}).get("version")))
        for cur, nxt in zip(versions, versions[1:] + [None]):
            flt = models.Filter(must=[models.FieldCondition(key="source_file", match=models.MatchValue(value=cur["source_file"]))])
            if nxt is None:
                store.set_payload({"valid_to": None, "valid_to_ts": None, "superseded_by": None, "is_current_version": True}, flt)
            else:
                eff = (nxt.get("policy_meta") or {}).get("effective_date")
                ts = datetime.fromisoformat(eff).replace(tzinfo=UTC).timestamp() if eff else None
                store.set_payload(
                    {
                        "valid_to": eff,
                        "valid_to_ts": ts,
                        "is_current_version": False,
                        "superseded_by": (nxt.get("policy_meta") or {}).get("version"),
                    },
                    flt,
                )


def discover(root: Path, base: Path) -> list[tuple[Path, str]]:
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    out = []
    for p in files:
        try:
            sid = str(p.relative_to(base))
        except ValueError:
            sid = p.name
        out.append((p, sid))
    return out


def run_ingest(files: list[tuple[Path, str]], as_of: date, log: Callable[[str], None] = print, full: bool = False) -> dict[str, Any]:
    """`full=True`: the whole dataset is being (re-)evaluated, so the intensity ensemble is refitted."""
    t0 = time.time()
    cfg = load_config()
    st = get_state()
    batches, skipped, errors = [], [], []
    for path, sid in files:
        loader = loader_for(path)
        if loader is None:
            skipped.append({"file": sid, "reason": f"unsupported extension {path.suffix!r}"})
            continue
        try:
            b = loader.load(path, sid, source_config(sid, cfg))
            b.meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            batches.append(b)
            log(f"loaded {sid}: {len(b.records)} records, {len(b.quarantine)} quarantined")
        except Exception as e:  # keep going: one bad file must not block the rest
            errors.append({"file": sid, "error": f"{type(e).__name__}: {e}"})
            log(f"FAILED to load {sid}: {e}")
    if not batches:
        return {"sources": [], "skipped": skipped, "errors": errors}

    pp = preprocess(batches, cfg, as_of, st.registries())
    log("preprocessing + data-quality checks done")
    docs, recs, icfgs = build_documents(batches, pp["configs"], as_of)
    log(f"rendered {len(docs)} documents")

    scores = score_records(recs, docs, icfgs, log=log, refit=full)
    for d, s in zip(docs, scores):
        d.intensity, d.intensity_source, d.needs_review = s["intensity"], s["source"], s["needs_review"]
    log("intensity scored")

    texts = [d.text for d in docs]
    dense = embed.embed_docs(texts)
    sparse = embed.sparse_docs(texts)
    log("embedded")
    store.ensure_collection(len(dense[0]))
    payloads = [{"doc_id": d.id, **d.model_dump(exclude={"id"})} for d in docs]
    for b in batches:
        store.delete_source(b.source_file)
    store.upsert(payloads, dense, sparse)
    if any(b.source_type == "pdf" for b in batches):
        update_policy_validity()
    log("stored in Qdrant")

    now = datetime.now(UTC).isoformat()
    summary = []
    for b in batches:
        n = sum(1 for d in docs if d.source_file == b.source_file)
        report = pp["reports"][b.source_file]
        st.save_source(b.source_file, b.meta["sha256"], now, as_of.isoformat(), n, report, {"columns": report.get("columns")})
        summary.append(
            {
                "source_file": b.source_file,
                "documents": n,
                "records": report["records"],
                "records_with_warnings": report["records_with_warnings"],
                "flags": {k: v["count"] for k, v in report["flags"].items()},
            }
        )
    st.save_registries(pp["registries"])
    assessment = None
    if full:  # verdicts need the whole dataset (coverage, cross-source references)
        from . import assurance
        from .intensity import ensemble

        models = {
            "embedding": embed.EMBED_MODEL,
            "intensity": (scores[0]["source"].get("model_name") if scores else None),
            "ensemble_threshold_points": ensemble.THRESHOLD if ensemble.ENABLED else None,
        }
        rec = assurance.run(docs, batches, as_of, {b.source_file: b.meta.get("sha256") for b in batches}, models, log=log)
        assessment = {"assessment_id": rec["assessment_id"], **{k: rec["summary"][k] for k in ("counts", "entities_failing")}}
        from .llm import jobs as llm_jobs

        if llm_jobs.AUTORUN:  # Part B runs in the background on this evaluation; never blocks readiness
            llm_jobs.start(docs, rec)
        from .forecast import service as forecast

        forecast.warm()  # deep dive, also in the background
    return {
        "sources": summary,
        "skipped": skipped,
        "errors": errors,
        "documents": len(docs),
        "seconds": round(time.time() - t0, 1),
        "as_of": as_of.isoformat(),
        "assessment": assessment,
    }
