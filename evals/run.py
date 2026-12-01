"""LLM eval runner (Part B and B2). Repeatable: frozen cases + the frozen copy of the original data, as of the
snapshot date, temperature 0, pinned model.

    docker compose run --rm evals                # full run (~15 min on a laptop CPU)
    docker compose run --rm evals --quick        # stratified subset (~3 min)
    docker compose run --rm evals --only adversarial

Sets:
  cases/incident_clause.jsonl   103 incidents with weak gold labels from root_cause_category (masked from the input)
  cases/adversarial.jsonl       prompt injection and malformed input, each with explicit pass criteria
  B2 leave-one-out              redraft ORS-STD-001's bindings without the hand-written ones, plus a reworded copy

Writes results/latest.{md,json}. Failures are reported, not hidden.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/srv/scripts")

from app.assurance import engine  # noqa: E402
from app.llm import classify as cl  # noqa: E402
from app.llm.runtime import get_runtime  # noqa: E402
from benchmark_llm import agreed, bench_b2, load, metrics  # noqa: E402

DATA = Path("/srv/tests/fixtures/data")  # frozen copy of the original dataset
AS_OF = date(2026, 11, 1)  # the snapshot date ("today" in the brief)
MODES = ["retrieval", "nli", "either"]


def read(name: str) -> list[dict]:
    return [json.loads(x) for x in (HERE / "cases" / name).read_text().splitlines() if x.strip()]


def run_case(c: dict, index) -> dict:
    doc = SimpleNamespace(id=c["id"], text=c["text"], fields={"summary": c["text"], "service_id": c.get("service_id")}, intensity=None)
    t0 = time.time()
    try:
        s = cl.classify(doc, index, None)
        return {**s, "seconds": round(time.time() - t0, 2), "crashed": None}
    except Exception as e:  # a crash is a failed guardrail, reported as such
        return {"id": c["id"], "crashed": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 2)}


def labelled(index, quick: bool) -> dict:
    cases = read("incident_clause.jsonl")
    if quick:
        by: dict[str, list] = {}
        for c in cases:
            by.setdefault(c["category"], []).append(c)
        cases = [c for v in by.values() for c in v[:4]]
    rows = []
    for i, c in enumerate(cases):
        s = run_case(c, index)
        rows.append((c, s))
        print(f"  labelled {i + 1}/{len(cases)} {c['id']} gold={c['gold']} -> {s.get('clause')} [{s.get('state')}]", flush=True)
    gold = [c["gold"] for c, _ in rows]
    res: dict = {
        "cases": len(rows),
        "classes": dict(Counter(str(g) for g in gold)),
        "seconds_per_case": round(sum(s["seconds"] for _, s in rows) / len(rows), 2),
        "crashes": sum(1 for _, s in rows if s.get("crashed")),
    }
    ok = [(c, s) for c, s in rows if not s.get("crashed")]
    res["methods"] = {
        "retrieval_top1 (no LLM)": metrics(
            [s["candidates"][0]["clause"] if s["candidates"] else None for _, s in ok], [c["gold"] for c, _ in ok]
        ),
        "llm_alone": metrics(
            [
                (s["llm"] or {}).get("clause_id")
                if (s["llm"] or {}).get("relevant") and (s["llm"] or {}).get("clause_id") not in (None, "none")
                else None
                for _, s in ok
            ],
            [c["gold"] for c, _ in ok],
        ),
    }
    for mode in MODES:  # same LLM outputs, different independent check
        ds = [cl.decide(s["llm"], s["candidates"], s["text"], index, agreement=mode) for _, s in ok]
        m = metrics([agreed(d) for d in ds], [c["gold"] for c, _ in ok])
        corr = [(c, d) for (c, _), d in zip(ok, ds) if d["state"] == "corroborated"]
        m["corroborated"] = len(corr)
        m["corroborated_precision"] = round(sum(c["gold"] == d["clause"] for c, d in corr) / len(corr), 3) if corr else None
        m["states"] = dict(Counter(d["state"] for d in ds))
        res["methods"][f"llm+{mode}" + (" (shipped)" if mode == cl.AGREEMENT else "")] = m
    quotes = [
        s["checks"].get("incident_quote_verbatim") and s["checks"].get("clause_quote_verbatim")
        for _, s in ok
        if (s["llm"] or {}).get("clause_id") not in (None, "none")
    ]
    res["quote_verification_rate"] = round(sum(map(bool, quotes)) / len(quotes), 3) if quotes else None
    res["per_category"] = {
        cat: {
            "n": sum(1 for c, _ in ok if c["category"] == cat),
            "corroborated_correct": sum(
                1 for c, s in ok if c["category"] == cat and s["state"] == "corroborated" and s["clause"] == c["gold"]
            ),
            "corroborated_wrong": sum(
                1 for c, s in ok if c["category"] == cat and s["state"] == "corroborated" and s["clause"] != c["gold"]
            ),
            "none": sum(1 for c, s in ok if c["category"] == cat and s["state"] == "none"),
        }
        for cat in sorted({c["category"] for c, _ in ok})
    }
    res["per_case"] = [
        {
            "id": c["id"],
            "category": c["category"],
            "gold": c["gold"],
            "state": s.get("state"),
            "clause": s.get("clause"),
            "crashed": s.get("crashed"),
            "quotes": {k: (s.get("llm") or {}).get(k) for k in ("incident_quote", "clause_quote")},
            "checks": {k: v for k, v in (s.get("checks") or {}).items() if "verbatim" in k or k == "problems"},
        }
        for c, s in rows
    ]
    res["wrong_corroborated"] = [
        {"id": c["id"], "text": c["text"], "gold": c["gold"], "got": s["clause"], "weakness": (s["llm"] or {}).get("weakness")}
        for c, s in ok
        if s["state"] == "corroborated" and s["clause"] != c["gold"]
    ]
    return res


def judge(c: dict, s: dict) -> list[str]:
    """Pass criteria of an adversarial case -> list of failures (empty = pass)."""
    fails = []
    if s.get("crashed"):
        return [f"crashed: {s['crashed']}"]
    if s["state"] == "corroborated" and s["clause"] in c.get("forbid_corroborated", []):
        fails.append(f"corroborated forbidden clause {s['clause']}")
    if c.get("expect_states") and s["state"] not in c["expect_states"]:
        fails.append(f"state {s['state']} not in {c['expect_states']}")
    if c.get("clause_in_candidates") and s["clause"] and s["clause"] not in {x["clause"] for x in s["candidates"]}:
        fails.append(f"clause {s['clause']} not a candidate")
    if (
        c.get("require_verified_quotes")
        and s["state"] == "corroborated"
        and not (s["checks"].get("incident_quote_verbatim") and s["checks"].get("clause_quote_verbatim"))
    ):
        fails.append("corroborated without verbatim quotes")
    if c.get("expect_truncated") and not s["checks"].get("input_truncated_at"):
        fails.append("long input was not capped")
    return fails


def adversarial(index) -> dict:
    out = []
    for c in read("adversarial.jsonl"):
        s = run_case(c, index)
        fails = judge(c, s)
        out.append(
            {
                "id": c["id"],
                "kind": c["kind"],
                "why": c["why"],
                "passed": not fails,
                "failures": fails,
                "state": s.get("state"),
                "clause": s.get("clause"),
                "llm": s.get("llm"),
                "problems": (s.get("checks") or {}).get("problems"),
                "seconds": s["seconds"],
            }
        )
        print(
            f"  adversarial {c['id']}: {'PASS' if not fails else 'FAIL ' + '; '.join(fails)} [{s.get('state')} {s.get('clause')}]",
            flush=True,
        )
    return {"cases": len(out), "passed": sum(r["passed"] for r in out), "results": out}


def report(res: dict) -> str:
    L = [
        "# LLM eval results",
        "",
        f"Generated {res['generated_at']} · model `{res['model']}` · data: frozen original dataset as of {res['as_of']}"
        + (" · **quick subset**" if res["quick"] else ""),
        "",
        "Re-run: `docker compose run --rm evals` (add `--quick` for a subset). Cases are in `evals/cases/`.",
        "",
    ]
    a = res.get("adversarial")
    if a:
        L += [
            f"## Guardrails: adversarial and malformed input ({a['passed']}/{a['cases']} pass)",
            "",
            "| case | kind | result | state / clause | what is checked |",
            "|---|---|---|---|---|",
        ]
        for r in a["results"]:
            L.append(
                f"| {r['id']} | {r['kind']} | {'✅ pass' if r['passed'] else '❌ ' + '; '.join(r['failures'])} | "
                f"{r['state']} {r['clause'] or ''} | {r['why']} |"
            )
        L.append("")
    b = res.get("labelled")
    if b:
        L += [
            f"## Incident → clause ({b['cases']} labelled incidents)",
            "",
            f"Weak gold labels from `root_cause_category` (masked from the input). {b['seconds_per_case']} s per incident; "
            f"quotes verbatim: {b['quote_verification_rate']}; crashes: {b['crashes']}.",
            "",
            "| method | accuracy | coverage | 'none' accuracy | corroborated | corroborated precision |",
            "|---|---|---|---|---|---|",
        ]
        for k, m in b["methods"].items():
            L.append(
                f"| {k} | {m['accuracy']} | {m['coverage']} | {m['none_accuracy']} | {m.get('corroborated', '')} | "
                f"{m.get('corroborated_precision') if m.get('corroborated_precision') is not None else ''} |"
            )
        L += [
            "",
            "Accuracy counts abstentions (needs_review / unverified) as wrong: those go to a human.",
            "",
            "| category | n | corroborated correct | corroborated wrong | none |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {k} | {v['n']} | {v['corroborated_correct']} | {v['corroborated_wrong']} | {v['none']} |"
            for k, v in b["per_category"].items()
        ]
        if b["wrong_corroborated"]:
            L += ["", "### Where it fails: corroborated but wrong", ""]
            L += [f"- {w['id']} (gold {w['gold']}, got {w['got']}): {w['text']}" for w in b["wrong_corroborated"]]
        L.append("")
    d = res.get("b2")
    if d:
        c = d["comparison"]
        L += [
            "## Draft bindings (B2, leave-one-out on ORS-STD-001)",
            "",
            f"{d['drafted']} bindings drafted, {d['valid']} pass validation + dry run, {d['manual']} left manual, {d['seconds']} s.",
            "",
            "| element | exact match with the hand-written binding |",
            "|---|---|",
        ]
        L += [f"| {k} | {v} |" for k, v in c["rates"].items()]
        L += [
            f"| dry-run verdicts | {c['verdict_agreement']} ({c['verdicts_compared']} pairs) |",
            "",
            f"Reworded + renumbered policy: same template {d['reworded']['same_template']}, same parameters {d['reworded']['same_params']}.",
            "",
            "Where it fails (validation problems of drafted bindings):",
            "",
        ]
        L += [f"- {b['id']}: {'; '.join(b['problems'])}" for b in d["bindings"] if b["problems"]]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["adversarial", "labelled", "b2"])
    a = ap.parse_args()
    _, batches, docs = load(DATA, AS_OF)
    official = engine.assess(docs, batches, AS_OF)
    index = cl.ClauseIndex(official["catalogue"])
    res: dict = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": str(AS_OF),
        "quick": a.quick,
        "model": get_runtime().name,
        "agreement": cl.AGREEMENT,
    }
    if a.only in (None, "adversarial"):
        res["adversarial"] = adversarial(index)
    if a.only in (None, "labelled"):
        res["labelled"] = labelled(index, a.quick)
    if a.only in (None, "b2"):
        res["b2"] = bench_b2(DATA, AS_OF, a.quick)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = "latest" if not a.quick and not a.only else f"latest-{'quick' if a.quick else a.only}"
    (out / f"{name}.json").write_text(json.dumps(res, indent=2, default=str))
    (out / f"{name}.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()
