"""Part B / B2 pipeline logic with a deterministic stub LLM (fast, offline). The real model is smoke-tested in
test_llm_model.py; quality is measured by scripts/benchmark_llm.py."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import yaml
from app.assurance import engine
from app.llm import classify as cl
from app.llm import draft as dr
from app.llm import runtime

from .conftest import AS_OF
from .test_assurance import evaluate


class StubRuntime:
    name = "stub"

    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def generate_json(self, messages, schema, max_tokens=256):
        self.calls.append((messages, schema))
        return self.fn(messages, schema), {"model": "stub", "prompt_sha": "p", "schema_sha": "s", "seconds": 0.0}


@pytest.fixture(scope="module")
def ev():
    return evaluate()


@pytest.fixture(scope="module")
def index(ev):
    return cl.ClauseIndex(ev[2]["catalogue"])


@pytest.fixture(autouse=True)
def _restore_runtime():
    yield
    runtime.set_runtime(None)


CERT = "Incident INC-9 (SEV2) on api-edge (SVC-001, T1). TLS certificate for api-edge expired; clients failed handshakes."


def cands(index, **nli):
    return [{"clause": c, "title": index.clauses[c]["title"], "similarity": 0.5, "best_sentence": "", "nli": p} for c, p in nli.items()]


def llm(clause, iq="TLS certificate for api-edge expired", cq=None, relevant=True, index=None):
    cq = cq if cq is not None else (index.clauses[clause]["sentences"][0][:60] if index and clause in index.clauses else "")
    return {"clause_id": clause, "relevant": relevant, "weakness": "w", "incident_quote": iq, "clause_quote": cq, "confidence": "high"}


# ---------------------------------------------------------------- Part B: verification + agreement
def test_quote_verification_is_verbatim_after_normalisation():
    assert cl.verbatim("tls   CERTIFICATE for api-edge", CERT)
    assert not cl.verbatim("certificate was revoked by the CA", CERT)
    assert not cl.verbatim("TLS", CERT)  # too short to be evidence


def test_corroborated_needs_candidate_verbatim_quotes_and_nli(index):
    c = cands(index, **{"RS-6": 0.9, "RS-4": 0.1})
    d = cl.decide(llm("RS-6", index=index), c, CERT, index, threshold=0.5, agreement="nli")
    assert d["state"] == "corroborated" and d["clause"] == "RS-6"
    d = cl.decide(llm("RS-6", index=index), c, CERT, index, threshold=0.5, agreement="retrieval")
    assert d["state"] == "corroborated" and d["checks"]["retrieval_rank"] == 1


def test_fabricated_quote_is_unverified(index):
    c = cands(index, **{"RS-6": 0.9})
    d = cl.decide(llm("RS-6", iq="certificate was revoked by the CA", index=index), c, CERT, index, 0.5)
    assert d["state"] == "unverified" and "verbatim" in d["checks"]["problems"][0]
    d = cl.decide(llm("RS-6", cq="Certificates must be rotated by a robot every hour", index=index), c, CERT, index, 0.5)
    assert d["state"] == "unverified"


def test_clause_outside_candidates_is_rejected(index):
    d = cl.decide(llm("RS-3", index=index), cands(index, **{"RS-6": 0.9}), CERT, index, 0.5)
    assert d["state"] == "unverified" and d["clause"] is None


def test_disagreement_goes_to_review_both_ways(index):
    low = cl.decide(llm("RS-6", index=index), cands(index, **{"RS-6": 0.2}), CERT, index, 0.5, "nli")
    assert low["state"] == "needs_review"  # LLM says yes, NLI says no
    none_hi = cl.decide(llm("none", relevant=False), cands(index, **{"RS-6": 0.8}), CERT, index, 0.5, "nli")
    assert none_hi["state"] == "needs_review"  # LLM says none, NLI supports a clause
    none_lo = cl.decide(llm("none", relevant=False), cands(index, **{"RS-6": 0.1}), CERT, index, 0.5, "nli")
    assert none_lo["state"] == "none"


def test_retrieval_agreement_requires_top_ranked_clause(index):
    c = cands(index, **{"RS-4": 0.9, "RS-6": 0.9})  # retrieval order: RS-4 first
    d = cl.decide(llm("RS-6", index=index), c, CERT, index, 0.5, "retrieval")
    assert d["state"] == "needs_review" and d["checks"]["retrieval_rank"] == 2
    assert cl.decide(llm("RS-6", index=index), c, CERT, index, 0.5, "either")["state"] == "corroborated"


def test_invalid_json_and_disabled_llm(index):
    assert cl.decide({"_invalid_json": "{"}, cands(index, **{"RS-6": 0.9}), CERT, index, 0.5)["state"] == "unverified"
    d = cl.decide(None, cands(index, **{"RS-6": 0.9}), CERT, index, 0.5)
    assert d["state"] == "nli_only" and d["clause"] == "RS-6"


def test_schema_limits_clause_to_candidates():
    s = cl.schema(["RS-6", "RS-4"])
    assert s["properties"]["clause_id"]["enum"] == ["RS-6", "RS-4", "none"]
    assert s["additionalProperties"] is False


def test_root_cause_label_is_masked_from_the_input(ev, index):
    docs = ev[1]
    inc = next(d for d in docs if d.record_type == "incident" and "Root cause category" in d.text)
    seen = {}

    def fn(messages, schema):
        seen["prompt"] = messages[1]["content"]
        return llm("none", relevant=False)

    runtime.set_runtime(StubRuntime(fn))
    cl.classify(inc, index, ev[2])
    assert "Root cause category" not in seen["prompt"]
    assert inc.fields["service_id"] not in seen["prompt"]  # rendered header (ids, tier) is not the input


def test_weakness_candidate_only_when_rules_say_compliant(ev, index):
    res = ev[2]
    v = next(v for v in res["verdicts"] if v["clause"] == "RS-6" and v["status"] == "compliant")
    bad = next(v for v in res["verdicts"] if v["clause"] == "RS-6" and v["status"] == "non_compliant")
    text = "TLS certificate for the edge expired; clients failed handshakes for 40 minutes."

    def run(entity):
        doc = SimpleNamespace(id=f"x/{entity}", text=text, fields={"service_id": entity, "incident_id": "INC-X"}, intensity=0.9)
        cq = index.clauses["RS-6"]["sentences"][0][:50]
        runtime.set_runtime(StubRuntime(lambda m, s: llm("RS-6", iq="TLS certificate for the edge expired", cq=cq)))
        old = cl.nli.entailment
        cl.nli.entailment = lambda p, h: [0.95 if "certificate" in x.lower() else 0.05 for x in h]
        try:
            return cl.classify(doc, index, res, threshold=0.5, agreement="nli")
        finally:
            cl.nli.entailment = old

    ok = run(v["entity"])
    assert ok["state"] == "corroborated" and ok["weakness_candidate"] is True
    assert all(x["status"] in cl.RULE_OK for x in ok["rule_verdicts"]) or not ok["weakness_candidate"]
    nb = run(bad["entity"])
    assert nb["state"] == "corroborated" and nb["weakness_candidate"] is False  # the rules already see it


def test_reviews_persist_across_runs_by_content(tmp_path, monkeypatch):
    from app import state as st_mod
    from app.llm import jobs

    s = st_mod.State(tmp_path / "s.db")
    monkeypatch.setattr(st_mod, "get_state", lambda: s)
    sug = {"id": "incidents.csv#row=3", "clause": "RS-6", "text": "cert expired"}
    key = jobs.review_key(sug)
    s.save_llm_review(key, "accept", "matches the RCA")
    assert jobs._attach_review(dict(sug))["review"]["decision"] == "accept"
    changed = {**sug, "text": "cert expired after renewal job failed"}  # new evidence -> needs a new review
    assert jobs._attach_review(changed)["review"] is None


# ---------------------------------------------------------------- Part B2: draft validation + export
def _hand(pol):
    return next(s for s in engine.load_bindings()["standards"] if s["policy"] == pol)


def _draft_from_hand(ev, ids):
    """A 'draft' that copies hand-written bindings verbatim (what a perfect drafter would output)."""
    batches, docs, res = ev
    pol = res["catalogue"]["policies"][0]["doc_id"]
    hand = _hand(pol)
    std = {k: v for k, v in hand.items() if k not in ("bindings", "policy")}
    bs = []
    for b in hand["bindings"]:
        if b["id"] in ids:
            q = engine.find_requirement([q for q in res["catalogue"]["requirements"]], b["match"])
            bs.append({"requirement": q["id"], "text": q["text"], "binding": copy.deepcopy(b), "problems": [], "review": None})
    return {
        "doc_id": pol,
        "policy": res["catalogue"]["policies"][0],
        "created_at": "t",
        "standard": std,
        "bindings": bs,
        "manual": [],
        "provenance": {"model": "stub"},
    }, {"docs": docs, "batches": batches, "as_of": AS_OF}


def test_validation_flags_unknown_fields_literal_numbers_and_bad_units(ev):
    d, ctx = _draft_from_hand(ev, {"RS-3.dr_tier1", "RS-6.certificates"})
    dr.validate(d, ctx)
    assert all(b["validation"]["ok"] for b in d["bindings"]), [b["validation"] for b in d["bindings"]]
    bad = copy.deepcopy(d)
    b0 = bad["bindings"][0]["binding"]
    b0["params"]["date_field"] = "no_such_field"
    bad["bindings"][1]["binding"]["params"]["threshold"] = 14  # a literal number
    dr.validate(bad, ctx)
    p0, p1 = bad["bindings"][0]["validation"]["problems"], bad["bindings"][1]["validation"]["problems"]
    assert any("no_such_field" in p for p in p0)
    assert any("literal number" in p for p in p1)
    wrong_unit = copy.deepcopy(d)
    wrong_unit["bindings"][0]["binding"]["params"]["window"] = {"from_policy": {"unit": "region"}}
    dr.validate(wrong_unit, ctx)
    v = wrong_unit["bindings"][0]
    assert not v["validation"]["ok"] and v["dry_run"]["counts"].get("insufficient_evidence")


def test_dry_run_matches_official_for_copied_bindings_and_export_round_trips(ev):
    batches, docs, res = ev
    ids = {"RS-3.dr_tier1", "RS-4.backups", "RS-6.certificates", "RS-9.controls"}
    d, ctx = _draft_from_hand(ev, ids)
    # RS-9 is a table-row binding: expand to one drafted binding per row, like the drafter does
    rows = [q for q in res["catalogue"]["requirements"] if q["clause"] == "RS-9" and q["kind"] == "table_row"]
    t = next(b for b in d["bindings"] if b["binding"]["id"] == "RS-9.controls")
    d["bindings"].remove(t)
    for q in rows:
        b = copy.deepcopy(t["binding"])
        b["id"] = f"RS-9.controls[{q['row_key']}]".replace("[", "_").replace("]", "")
        b["match"] = {"clause": "RS-9", "table_row": q["row_key"]}
        d["bindings"].append({**t, "requirement": q["id"], "binding": b})
    dr.validate(d, ctx)
    for b in d["bindings"]:
        b["review"] = {"decision": "accept"}
    y = yaml.safe_load(dr.export_yaml(d))
    out = engine.assess(docs, batches, ctx["as_of"], bindings=y)
    norm = lambda vs: sorted((v["requirement"]["id"], v["entity"], v["status"]) for v in vs if v.get("requirement"))
    off = [v for v in res["verdicts"] if v["binding"].split("[")[0] in ids]
    assert norm(out["verdicts"]) == norm(off)
    comp = dr.compare(
        d, {**_hand(d["doc_id"]), "bindings": [b for b in _hand(d["doc_id"])["bindings"] if b["id"] in ids]}, ctx, {**res, "verdicts": off}
    )
    assert comp["rates"]["template"] == 1.0 and comp["verdict_agreement"] == 1.0


def test_export_contains_only_accepted(ev):
    d, ctx = _draft_from_hand(ev, {"RS-3.dr_tier1", "RS-6.certificates"})
    dr.validate(d, ctx)
    d["bindings"][0]["review"] = {"decision": "accept"}
    d["bindings"][1]["review"] = {"decision": "reject"}
    y = yaml.safe_load(dr.export_yaml(d))
    assert [b["id"] for b in y["standards"][0]["bindings"]] == [d["bindings"][0]["binding"]["id"]]


def test_fill_schema_has_no_numeric_slots_and_units_from_the_sentence(ev):
    res = ev[2]
    q = next(q for q in res["catalogue"]["requirements"] if q["id"] == "RS-3.1")
    sch = {"svc": {"rows": 1, "fields": {"last_dr_test": {"type": "date", "null_rate": 0, "samples": ["2026-01-01"]}}}}
    fields = [("dr_test", "test_date", {"type": "date", "samples": ["2026-01-01"]}, 0.9)]
    s = dr.fill_schema("recent_successful_event", q, fields, sch, "service", ["T1", "T2"])
    js = json.dumps(s)
    assert '"number"' not in js and '"integer"' not in js
    assert s["properties"]["window"]["enum"] == dr.units_of(q) and "month" in dr.units_of(q)
    p, problems = dr.to_params(
        "recent_successful_event",
        {
            "record_type": "dr_test",
            "date_field": "dr_test::test_date",
            "success_all_true": ["dr_test::rto_met"],
            "recorded_result_field": "dr_test::result",
            "window": "month",
        },
        q,
    )
    assert p["window"] == {"from_policy": {"unit": "month"}} and p["date_field"] == "test_date" and not problems


def test_standard_blocks_are_drafted_from_registry_and_data(ev):
    batches, docs, res = ev
    pol = res["catalogue"]["policies"][0]["doc_id"]
    reqs = [q for q in res["catalogue"]["requirements"]]
    blocks = dr.standard_blocks(pol, docs, reqs, load_cfg()["registries"], "production services")
    hand = _hand(pol)
    assert blocks["entities"]["record_type"] == hand["entities"]["record_type"]
    assert blocks["entities"]["key"] == hand["entities"]["key"]
    assert blocks["entities"]["tier_field"] == hand["entities"].get("tier_field", "tier")
    assert blocks["exceptions"]["record_type"] == hand["exceptions"]["record_type"]
    assert blocks["exceptions"]["clause_field"] == hand["exceptions"]["clause_field"]


def load_cfg():
    from app.config import load_config

    return load_config()
