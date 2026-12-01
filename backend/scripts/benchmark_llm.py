"""Benchmark Part B (incident -> clause) and Part B2 (drafted bindings) on the mounted data.

Part B - weak gold labels from root_cause_category (masked from the classifier input):
    certificate->RS-6, backup->RS-4, dr->RS-3, dependency->RS-5, capacity->RS-2, network->RS-2, change->none
  methods: bge top-1 | NLI-only (threshold sweep) | LLM alone | LLM+NLI agreement (the shipped decision)
  metrics: accuracy (abstentions count as wrong), coverage, accuracy when answered, macro-F1, "none" accuracy,
           shortlist recall@3, quote verification rate, seconds / incident

Part B2 - leave-one-out on the standard that has hand-written bindings:
  draft without them, compare element by element, dry-run verdict agreement; then the same on a reworded,
  renumbered copy of the policy (robustness: same drafts expected).

  docker compose run --rm benchmark-llm [--quick] [--skip-b2] [--skip-b]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.assurance import engine  # noqa: E402
from app.config import DATA_DIR, load_config, source_config  # noqa: E402
from app.llm import classify as cl  # noqa: E402
from app.llm import draft as dr  # noqa: E402
from app.llm.runtime import get_runtime  # noqa: E402
from app.loaders import loader_for  # noqa: E402
from app.pipeline import build_documents, discover  # noqa: E402
from app.preprocess.run import preprocess  # noqa: E402

GOLD = {"certificate": "RS-6", "backup": "RS-4", "dr": "RS-3", "dependency": "RS-5", "capacity": "RS-2", "network": "RS-2", "change": None}
SWEEP = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load(data_dir: Path, as_of: date, mutate=None):
    cfg = load_config()
    batches = []
    for path, sid in discover(data_dir, data_dir):
        loader = loader_for(path)
        if loader:
            batches.append(loader.load(path, sid, source_config(sid, cfg)))
    if mutate:
        mutate(batches)
    pp = preprocess(batches, cfg, as_of, {})
    docs, _, _ = build_documents(batches, pp["configs"], as_of)
    return cfg, batches, docs


# ---------------------------------------------------------------- metrics
def macro_f1(pred: list, gold: list) -> float:
    labels = sorted({g or "none" for g in gold})
    f1s = []
    for lab in labels:
        tp = sum((p or "none") == lab and (g or "none") == lab for p, g in zip(pred, gold))
        fp = sum((p or "none") == lab and (g or "none") != lab for p, g in zip(pred, gold))
        fn = sum((p or "none") != lab and (g or "none") == lab for p, g in zip(pred, gold))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    return round(sum(f1s) / len(f1s), 3)


ABSTAIN = "__abstain__"


def metrics(pred: list, gold: list) -> dict:
    n = len(gold)
    answered = [(p, g) for p, g in zip(pred, gold) if p != ABSTAIN]
    nones = [(p, g) for p, g in zip(pred, gold) if g is None]
    return {
        "n": n,
        "accuracy": round(sum(p == g for p, g in zip(pred, gold)) / n, 3),
        "coverage": round(len(answered) / n, 3),
        "accuracy_when_answered": round(sum(p == g for p, g in answered) / len(answered), 3) if answered else None,
        "macro_f1": macro_f1([None if p == ABSTAIN else p for p in pred], gold),
        "none_accuracy": round(sum(p is None for p, _ in nones) / len(nones), 3) if nones else None,
    }


def nli_only(cands, t):
    top = max(cands, key=lambda c: c["nli"]) if cands else None
    return top["clause"] if top and top["nli"] >= t else None


def agreed(d):
    return {"corroborated": d["clause"], "none": None}.get(d["state"], ABSTAIN)


# ---------------------------------------------------------------- Part B
def bench_b(docs, assessment, quick: bool) -> dict:
    index = cl.ClauseIndex(assessment["catalogue"])
    inc = [d for d in docs if d.record_type == "incident" and d.doc_kind == "record"]
    labelled = [d for d in inc if (d.fields or {}).get("root_cause_category") in GOLD]
    unlabelled = len(inc) - len(labelled)
    if quick:  # stratified subset
        by = {}
        for d in labelled:
            by.setdefault(d.fields["root_cause_category"], []).append(d)
        labelled = [d for v in by.values() for d in v[:4]]
    rows, rt = [], get_runtime()
    t0 = time.time()
    for i, d in enumerate(labelled):
        text = cl.narrative(d)
        cands = index.shortlist(text)
        out, prov = rt.generate_json(cl.messages(text, cands, index), cl.schema([c["clause"] for c in cands]), max_tokens=cl.MAX_TOKENS)
        rows.append(
            {
                "id": d.id,
                "gold": GOLD[d.fields["root_cause_category"]],
                "cat": d.fields["root_cause_category"],
                "text": text,
                "cands": cands,
                "llm": out,
                "seconds": prov["seconds"],
            }
        )
        print(
            f"  B {i + 1}/{len(labelled)} {d.fields['incident_id']} gold={rows[-1]['gold']} llm={out.get('clause_id')} "
            f"({prov['seconds']}s)",
            flush=True,
        )
    gold = [r["gold"] for r in rows]
    res = {
        "incidents": len(inc),
        "labelled_scored": len(rows),
        "unlabelled_excluded": unlabelled,
        "gold_mapping": GOLD,
        "class_counts": dict(Counter(str(g) for g in gold)),
        "shortlist_recall_at_3": round(
            sum(r["gold"] is None or r["gold"] in {c["clause"] for c in r["cands"]} for r in rows) / len(rows), 3
        ),
        "seconds_per_incident": round(sum(r["seconds"] for r in rows) / len(rows), 2),
        "wall_seconds": round(time.time() - t0, 1),
        "model": rt.name,
    }
    m = {"bge_top1": metrics([r["cands"][0]["clause"] if r["cands"] else None for r in rows], gold)}

    def agree_metrics(mode, t):
        ds = [cl.decide(r["llm"], r["cands"], r["text"], index, t, agreement=mode) for r in rows]
        ag = metrics([agreed(d) for d in ds], gold)
        corr = [(r, d) for r, d in zip(rows, ds) if d["state"] == "corroborated"]
        ag["corroborated"] = len(corr)
        ag["corroborated_precision"] = round(sum(r["gold"] == d["clause"] for r, d in corr) / len(corr), 3) if corr else None
        ag["states"] = dict(Counter(d["state"] for d in ds))
        return ag

    sweep = [
        {
            "threshold": t,
            "nli_only": metrics([nli_only(r["cands"], t) for r in rows], gold),
            "llm_nli": agree_metrics("nli", t),
            "llm_either": agree_metrics("either", t),
        }
        for t in SWEEP
    ]
    m["llm_alone"] = metrics(
        [None if (r["llm"].get("clause_id") in (None, "none") or not r["llm"].get("relevant")) else r["llm"]["clause_id"] for r in rows],
        gold,
    )
    best_nli = max(sweep, key=lambda s: (s["nli_only"]["accuracy"], s["threshold"]))
    m["nli_only@best"] = {**best_nli["nli_only"], "threshold": best_nli["threshold"]}
    best_ln = max(sweep, key=lambda s: ((s["llm_nli"]["corroborated_precision"] or 0), s["llm_nli"]["corroborated"], s["threshold"]))
    best_le = max(sweep, key=lambda s: ((s["llm_either"]["corroborated_precision"] or 0), s["llm_either"]["corroborated"], s["threshold"]))
    m["llm+nli@best"] = {**best_ln["llm_nli"], "threshold": best_ln["threshold"]}
    m["llm+retrieval"] = agree_metrics("retrieval", 1.0)
    m["llm+either@best"] = {**best_le["llm_either"], "threshold": best_le["threshold"]}
    # recommend the partner with the highest precision of corroborated links (what an auditor is shown as
    # "corroborated"), ties -> more corroborated links
    opts = {
        "retrieval": (m["llm+retrieval"], None),
        "nli": (m["llm+nli@best"], best_ln["threshold"]),
        "either": (m["llm+either@best"], best_le["threshold"]),
    }
    rec = max(opts, key=lambda k: ((opts[k][0]["corroborated_precision"] or 0), opts[k][0]["corroborated"]))
    best = {"threshold": opts[rec][1] if opts[rec][1] is not None else cl.NLI_AGREEMENT}
    quotes = [
        cl.verbatim(r["llm"].get("incident_quote", ""), r["text"])
        and cl.verbatim(r["llm"].get("clause_quote", ""), index.text(r["llm"]["clause_id"]))
        for r in rows
        if r["llm"].get("clause_id") not in (None, "none")
    ]
    res.update(
        methods=m,
        sweep=sweep,
        recommended_threshold=best["threshold"],
        recommended_agreement=rec,
        quote_verification_rate=round(sum(quotes) / len(quotes), 3) if quotes else None,
        per_category={
            c: {
                "n": sum(r["cat"] == c for r in rows),
                "llm_correct": sum(
                    r["cat"] == c
                    and (
                        (r["llm"].get("clause_id") if r["llm"].get("relevant") and r["llm"].get("clause_id") != "none" else None)
                        == r["gold"]
                    )
                    for r in rows
                ),
                "bge_correct": sum(r["cat"] == c and r["cands"] and r["cands"][0]["clause"] == r["gold"] for r in rows),
            }
            for c in GOLD
        },
    )
    return res


# ---------------------------------------------------------------- Part B2
def reword(batches, shift: int = 10):
    """Deterministic rewording + renumbering of the policy text (as the loader would read a new edition)."""
    ren = lambda s: re.sub(r"\bRS-(\d+)\b", lambda m: f"RS-{int(m.group(1)) + shift}", s)
    subs = [
        (r"\bmust not\b", "shall not"),
        (r"\bmust\b", "shall"),
        (r"\bat least\b", "no fewer than"),
        (r"\bwithin the last\b", "in the preceding"),
        (r"\bensure\b", "make sure"),
    ]
    for b in batches:
        if b.source_type != "pdf":
            continue
        for r in b.records:
            for k in ("clause_id", "text", "title"):
                if isinstance(r.raw.get(k), str):
                    v = ren(r.raw[k])
                    if k == "text":
                        for a, z in subs:
                            v = re.sub(a, z, v)
                    r.raw[k] = v
            for row in r.raw.get("rows") or []:
                for k, v in list(row.items()):
                    if isinstance(v, str):
                        row[k] = ren(v)


def bench_b2(data_dir, as_of, quick: bool) -> dict:
    cfg, batches, docs = load(data_dir, as_of)
    official = engine.assess(docs, batches, as_of)
    pol = official["catalogue"]["policies"][0]["doc_id"]
    hand = next(s for s in engine.load_bindings()["standards"] if s["policy"] == pol)
    only = None
    if quick:
        only = ["RS-3.1", "RS-4.1", "RS-6.1", "RS-2.1"]
    ctx = {"docs": docs, "batches": batches, "as_of": as_of}
    t0 = time.time()
    d = dr.draft(pol, ctx, official["catalogue"], cfg, only=only, progress=lambda m: print("  B2", m, flush=True))
    if only:
        reqs = [q for q in official["catalogue"]["requirements"] if q["id"] in only]
        hand = {
            **hand,
            "bindings": [b for b in hand["bindings"] if not b["match"].get("table_rows") and engine.find_requirement(reqs, b["match"])],
        }
        official = {**official, "verdicts": [v for v in official["verdicts"] if (v.get("requirement") or {}).get("id") in only]}
    comp = dr.compare(d, hand, ctx, official)
    out = {
        "policy": pol,
        "seconds": round(time.time() - t0, 1),
        "drafted": len(d["bindings"]),
        "manual": len(d["manual"]),
        "valid": sum(b["validation"]["ok"] for b in d["bindings"]),
        "comparison": {k: v for k, v in comp.items() if k != "rows"},
        "rows": comp["rows"],
        "manual_reasons": [{"requirement": m["requirement"], "reason": m["reason"]} for m in d["manual"]],
        "standard_blocks": d["standard"],
        "bindings": [
            {
                "id": b["binding"]["id"],
                "requirement": b["requirement"],
                "valid": b["validation"]["ok"],
                "problems": b["validation"]["problems"],
                "dry_run": b["dry_run"]["counts"],
            }
            for b in d["bindings"]
        ],
    }
    # robustness: reworded + renumbered edition
    cfg2, batches2, docs2 = load(data_dir, as_of, reword)
    off2 = engine.assess(docs2, batches2, as_of, bindings={"standards": []})
    only2 = [re.sub(r"RS-(\d+)", lambda m: f"RS-{int(m.group(1)) + 10}", x) for x in only] if only else None
    d2 = dr.draft(
        pol,
        {"docs": docs2, "batches": batches2, "as_of": as_of},
        off2["catalogue"],
        cfg2,
        only=only2,
        progress=lambda m: print("  B2-reworded", m, flush=True),
    )
    back = lambda s: re.sub(r"RS-(\d+)", lambda m: f"RS-{int(m.group(1)) - 10}", s)
    a = {b["requirement"]: b["binding"] for b in d["bindings"]}
    z = {back(b["requirement"]): b["binding"] for b in d2["bindings"]}
    common = sorted(set(a) | set(z))
    same = lambda k, f: k in a and k in z and f(a[k]) == f(z[k])
    fields = lambda b: json.dumps({k: v for k, v in b["params"].items()}, sort_keys=True)
    out["reworded"] = {
        "requirements": len(common),
        "drafted_original": len(a),
        "drafted_reworded": len(z),
        "same_template": round(sum(same(k, lambda b: b["check"]) for k in common) / max(1, len(common)), 3),
        "same_params": round(sum(same(k, fields) for k in common) / max(1, len(common)), 3),
    }
    return out


# ---------------------------------------------------------------- report
def write(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "llm_benchmark.json").write_text(json.dumps(res, indent=2, default=str))
    L = [
        "# LLM benchmark (Part B / B2)\n",
        f"Generated {res['generated_at']} - model `{res['model']}` - as_of {res['as_of']}"
        + (" - **quick subset**" if res["quick"] else "")
        + "\n",
    ]
    b = res.get("b")
    if b:
        L += [
            "## Part B: incident -> clause\n",
            f"{b['labelled_scored']} labelled incidents scored ({b['unlabelled_excluded']} unlabelled excluded); "
            f"gold from `root_cause_category` (masked from the input): {b['gold_mapping']}.\n",
            f"Classes: {b['class_counts']}. Shortlist recall@3: **{b['shortlist_recall_at_3']}**. "
            f"LLM {b['seconds_per_incident']} s/incident. Quote verification: {b['quote_verification_rate']}.\n",
            "| Method | Accuracy | Coverage | Acc. when answered | Macro-F1 | 'none' acc. | corroborated | corr. precision |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, v in b["methods"].items():
            L.append(
                f"| {k}{' (t=' + str(v['threshold']) + ')' if 'threshold' in v else ''} | {v['accuracy']} | {v['coverage']} | "
                f"{v['accuracy_when_answered']} | {v['macro_f1']} | {v['none_accuracy']} | {v.get('corroborated', '')} | "
                f"{v.get('corroborated_precision', '') if v.get('corroborated_precision') is not None else ''} |"
            )
        L += [
            "\nAbstentions (needs_review / unverified) count as wrong in accuracy; they go to a human.\n",
            "### NLI threshold sweep\n",
            "| t | NLI-only acc. | LLM+NLI corroborated (precision) | LLM+either corroborated (precision) |",
            "|---|---|---|---|",
        ]
        for s in b["sweep"]:
            L.append(
                f"| {s['threshold']} | {s['nli_only']['accuracy']} | {s['llm_nli']['corroborated']} ({s['llm_nli']['corroborated_precision']}) | "
                f"{s['llm_either']['corroborated']} ({s['llm_either']['corroborated_precision']}) |"
            )
        L += [
            f"\nRecommended: `LLM_AGREEMENT={b['recommended_agreement']}`, `LLM_NLI_AGREEMENT={b['recommended_threshold']}` "
            "(highest precision of corroborated links; ties -> more links).\n",
            "### Per category\n",
            "| category | n | LLM correct | bge top-1 correct |",
            "|---|---|---|---|",
        ]
        L += [f"| {c} | {v['n']} | {v['llm_correct']} | {v['bge_correct']} |" for c, v in b["per_category"].items()]
    b2 = res.get("b2")
    if b2:
        c = b2["comparison"]
        L += [
            "\n## Part B2: drafted bindings (leave-one-out)\n",
            f"Policy {b2['policy']}: {b2['drafted']} bindings drafted ({b2['valid']} pass validation + dry run), "
            f"{b2['manual']} requirements left manual, {b2['seconds']} s.\n",
            f"Against the {c['hand_bindings']} hand-written bindings ({c['drafted_for']} drafted for): "
            + ", ".join(f"{k} {v}" for k, v in c["rates"].items())
            + f"; dry-run verdict agreement **{c['verdict_agreement']}** over {c['verdicts_compared']} (requirement, service) pairs.\n",
            "| requirement | hand | drafted | template | record type | fields | units | scope |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in b2["rows"]:
            yn = lambda k, r=r: "✓" if r.get(k) else "✗"
            L.append(
                f"| {r['requirement']} | {r['hand']} | {r['drafted'] or '-'} | {yn('template')} | {yn('record_type')} | "
                f"{yn('fields')} ({r.get('fields_overlap', 0)}) | {yn('units')} | {yn('scope')} |"
            )
        if b2["manual_reasons"]:
            L += ["\nLeft manual:\n"] + [f"- {m['requirement']}: {m['reason']}" for m in b2["manual_reasons"]]
        rw = b2["reworded"]
        L += [
            "\n### Robustness (reworded + renumbered policy)\n",
            f"Same template: **{rw['same_template']}**, same params: **{rw['same_params']}** over {rw['requirements']} requirements "
            f"({rw['drafted_original']} vs {rw['drafted_reworded']} drafted).\n",
        ]
    (out_dir / "llm_benchmark.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    ap.add_argument("--as-of", default=os.environ.get("AS_OF"))
    a = ap.parse_args()
    from app import asof

    as_of = date.fromisoformat(a.as_of) if a.as_of else asof.resolve(DATA_DIR)[0]
    res = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": str(as_of),
        "quick": a.quick,
        "model": get_runtime().name,
    }
    if not a.skip_b:
        cfg, batches, docs = load(DATA_DIR, as_of)
        res["b"] = bench_b(docs, engine.assess(docs, batches, as_of), a.quick)
    if not a.skip_b2:
        res["b2"] = bench_b2(DATA_DIR, as_of, a.quick)
    out = Path(os.environ.get("REPORT_DIR", "/reports"))
    write(res, out)
    print((out / "llm_benchmark.md").read_text())


if __name__ == "__main__":
    main()
