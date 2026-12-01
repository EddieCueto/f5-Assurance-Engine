"""Live, dataset-agnostic tests against the running stack (whatever dataset is mounted at /data).

The key check recomputes the expected documents from /data inside the test container and compares them
with what the engine serves, proving results are re-evaluated from the current data, not cached."""

import os
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from app.config import DATA_DIR, load_config
from app.pipeline import build_documents
from app.preprocess.run import preprocess

from .conftest import AS_OF, load_dir

ENGINE_URL = os.environ.get("ENGINE_URL", "http://localhost:8000")
UI_URL = os.environ.get("UI_URL", "http://localhost:8080")
client = httpx.Client(base_url=ENGINE_URL, timeout=120)
try:
    HEALTH = client.get("/health")
    READY = HEALTH.status_code == 200
except Exception:
    READY = False

pytestmark = pytest.mark.skipif(not READY, reason="engine not reachable or not ready")


def search(**body):
    r = client.post("/search", json=body)
    assert r.status_code == 200, r.text
    return r.json()["results"]


@pytest.fixture(scope="module")
def expected():
    """Recompute documents from the mounted dataset with the engine's own code path."""
    cfg = load_config()
    batches = load_dir(Path(DATA_DIR), cfg)
    srcs = client.get("/sources").json()
    as_of = srcs[0]["as_of"] if srcs else AS_OF.isoformat()
    out = preprocess(batches, cfg, date.fromisoformat(as_of), {})
    docs, _, _ = build_documents(batches, out["configs"], date.fromisoformat(as_of))
    return {"docs": docs, "reports": out["reports"]}


def test_health_ready():
    body = HEALTH.json()
    assert body["status"] == "ok" and body["bootstrap"]["ready"] and body["qdrant_documents"] > 0


def test_index_matches_mounted_data(expected):
    want = Counter(d.source_file for d in expected["docs"])
    got = {s["source_file"]: s["doc_count"] for s in client.get("/sources").json()}
    assert got == dict(want)
    assert client.get("/health").json()["qdrant_documents"] == sum(want.values())


def test_quality_reports_match_recomputation(expected):
    for src, rep in expected["reports"].items():
        live = client.get(f"/sources/{src}/quality").json()
        assert {k: v["count"] for k, v in live["flags"].items()} == {k: v["count"] for k, v in rep["flags"].items()}, src


def test_sample_documents_match_text(expected):
    for d in expected["docs"][:: max(1, len(expected["docs"]) // 25)]:
        live = client.get("/documents/" + quote(d.id, safe=""))
        assert live.status_code == 200, d.id
        assert live.json()["text"] == d.text


def test_every_result_traceable():
    for r in search(query="failure", top_k=30):
        assert r["source_ref"] and "#" in r["source_ref"]


def test_intensity_and_time_filters():
    res = search(query="incident outage failure", top_k=30, min_intensity=0.5, time_from="2000-01-01", time_to="2100-01-01")
    assert all(r["intensity"] >= 0.5 for r in res)
    assert all(r["event_time"] and "2000" <= r["event_time"][:4] <= "2100" for r in res)


def test_entity_filter():
    services = client.get("/registries/service")
    if services.status_code != 200 or not services.json():
        pytest.skip("no service registry in this dataset")
    sid = sorted(services.json())[0]
    res = search(query="service", entities={"service": [sid]}, top_k=10)
    assert res and all(sid in r["entities"]["service"] for r in res)


def test_dq_filter(expected):
    codes = Counter(c for d in expected["docs"] for c in d.dq_codes)
    if not codes:
        pytest.skip("dataset has no DQ flags")
    code, n = codes.most_common()[-1]
    res = search(query="data", dq_codes=[code], top_k=max(n, 5))
    assert len(res) == min(n, max(n, 5)) and all(code in r["dq_codes"] for r in res)


def test_exact_id_query_ranks_matching_docs_first():
    services = client.get("/registries/service").json()
    if not services:
        pytest.skip("no service registry")
    sid = sorted(services)[-1]
    res = search(query=sid, top_k=3)
    assert res and all(sid in r["entities"].get("mentions", []) for r in res)


def test_ui_served_and_proxies_api():
    ui = httpx.Client(base_url=UI_URL, timeout=30)
    assert ui.get("/healthz").status_code == 200
    page = ui.get("/")  # Part C: the built React app
    assert page.status_code == 200 and '<div id="root">' in page.text
    import re

    js = re.search(r'src="(/assets/[^"]+\.js)"', page.text)
    assert js and ui.get(js.group(1)).status_code == 200 and "assurance/posture" in ui.get(js.group(1)).text
    old = ui.get("/explorer/")  # the original static page, kept for search / DQ / model review
    assert old.status_code == 200 and "Text Engine" in old.text
    assert ui.get("/api/health").json()["status"] == "ok"
    # every API call the React app makes goes through the proxy
    for path in (
        "/api/assurance/posture",
        "/api/assurance/matrix",
        "/api/assurance/findings?status=non_compliant",
        "/api/assurance/requirements",
        "/api/assurance/assessments",
        "/api/llm/status",
        "/api/llm/suggestions?limit=5",
        "/api/assurance/weaknesses",
    ):
        r = ui.get(path)
        assert r.status_code == 200, (path, r.status_code)
    p = ui.get("/api/assurance/posture").json()
    assert {"accepted", "by_entity", "awaiting_review"} <= set(p["incident_links"])
    m = ui.get("/api/assurance/matrix").json()
    assert sum(len(r["cells"]) for r in m["rows"]) == p["verdicts"]
    assert ui.post("/api/llm/suggestions/nope/review", json={"decision": "accept"}).status_code == 404  # POST proxied


def test_accepted_incident_links_appear_in_posture():
    sug = client.get("/llm/suggestions?limit=2000").json()["suggestions"]
    s = next((x for x in sug if x.get("clause")), None)
    if s is None:
        pytest.skip("no incident suggestion with a clause yet")
    r = client.post(f"/llm/suggestions/{quote(s['id'], safe='')}/review", json={"decision": "accept", "note": "live test"})
    assert r.status_code == 200
    p = client.get("/assurance/posture").json()
    il = p["incident_links"]
    link = next(x for x in il["accepted"] if x["id"] == s["id"])
    assert link["clause"] == s["clause"] and link["review"]["note"] == "live test"
    assert s["id"] in {x["id"] for x in il["by_entity"].get(s["entity"], [])}
    before = client.get("/assurance/findings?status=non_compliant").json()["total"]
    assert p["counts"]["non_compliant"] == before  # annotations never change verdict counts
    client.delete(f"/llm/suggestions/{quote(s['id'], safe='')}/review")  # leave no test state
    assert s["id"] not in {x["id"] for x in client.get("/assurance/posture").json()["incident_links"]["accepted"]}


# ---------------------------------------------------------------- RF + neural ensemble (live)
ENS = HEALTH.json().get("intensity_ensemble", {}) if READY else {}
needs_ensemble = pytest.mark.skipif(not ENS.get("fitted"), reason="intensity ensemble disabled or not fitted")


@needs_ensemble
def test_ensemble_fitted_on_whole_dataset():
    assert ENS["documents"] == HEALTH.json()["qdrant_documents"]
    assert 0 <= ENS["rf_oof_mae"] <= 1 and ENS["threshold_points"] > 0


@needs_ensemble
def test_every_document_has_ensemble_and_flag_matches_rule():
    from app import store  # tests share the Qdrant network with the engine

    docs = store.scroll(limit=100_000)
    assert docs
    for d in docs:
        e = d["intensity_source"]["ensemble"]
        assert e is not None and e["oof"] is True and 0 <= e["rf"] <= 1
        if e["nn_cal"] is None or e.get("human_label") is not None:
            assert not d["needs_review"]
        else:
            assert d["needs_review"] == (e["diff"] > e["threshold"] + 1e-9)
            assert e["diff"] == pytest.approx(abs(e["rf"] - e["nn_cal"]) * 100, abs=0.02)
    resolved = sum(
        1
        for d in docs
        if d["intensity_source"]["ensemble"].get("human_label") is not None
        and d["intensity_source"]["ensemble"]["diff"] > d["intensity_source"]["ensemble"]["threshold"]
    )
    assert sum(d["needs_review"] for d in docs) == ENS["flagged"] - resolved


@needs_ensemble
def test_review_queue_sorted_and_complete():
    body = client.get("/intensity/review", params={"limit": 100_000}).json()
    assert body["total"] == len(body["items"]) <= ENS["flagged"]
    diffs = [i["diff"] for i in body["items"]]
    assert diffs == sorted(diffs, reverse=True)
    assert all(d > body["threshold_points"] for d in diffs)


@needs_ensemble
def test_needs_review_search_filter():
    for flag in (True, False):
        res = search(query="service failure", top_k=20, needs_review=flag)
        assert all(r["needs_review"] is flag for r in res)


# ---------------------------------------------------------------- assurance (live)
def test_assessment_matches_recomputation_from_mounted_data():
    import hashlib

    from app.assurance import engine
    from app.config import load_config as _lc

    post = client.get("/assurance/posture")
    assert post.status_code == 200, post.text
    body = post.json()
    as_of = date.fromisoformat(body["as_of"])
    cfg = _lc()
    batches = load_dir(Path(DATA_DIR), cfg)
    pp = preprocess(batches, cfg, as_of, {})
    docs, _, _ = build_documents(batches, pp["configs"], as_of)
    want = engine.assess(docs, batches, as_of)
    got = client.get(
        "/assurance/findings",
        params={"status": "non_compliant,insufficient_evidence,observation,accepted_risk,compliant,not_applicable", "limit": 100_000},
    ).json()
    assert {f["id"]: f["status"] for f in got["findings"]} == {v["id"]: v["status"] for v in want["verdicts"]}
    assert body["counts"] == want["posture"]["counts"]
    # the assessment record fingerprints exactly the mounted files
    rec = client.get(f"/assurance/assessments/{body['assessment_id']}").json()
    for p, sid in [(p, str(p.relative_to(DATA_DIR))) for p in Path(DATA_DIR).rglob("*") if p.is_file() and sid_ok(p)]:
        assert rec["inputs"]["data_files"][sid] == hashlib.sha256(p.read_bytes()).hexdigest()


def sid_ok(p):
    from app.loaders import loader_for

    return loader_for(p) is not None


def test_findings_evidence_resolves_to_documents():
    fs = client.get("/assurance/findings", params={"status": "non_compliant", "limit": 15}).json()["findings"]
    for f in fs:
        d = client.get("/assurance/findings/" + quote(f["id"], safe="")).json()["finding"]
        assert d["evidence"] and all(e["document"] is not None for e in d["evidence"])
        assert d["requirement"]["text"]


def test_assurance_endpoints_and_health():
    h = client.get("/health").json()
    assert h["assessment"]["assessment_id"] == client.get("/assurance/assessments").json()["current"]
    reqs = client.get("/assurance/requirements").json()["requirements"]
    assert reqs and all("status" in q for q in reqs)
    ex = client.get("/assurance/exceptions").json()["exceptions"]
    assert all(x["valid"] or x["problems"] for x in ex)
    assert client.get("/assurance/coverage").status_code == 200


# ---------------------------------------------------------------- Part B / B2 (live; the LLM job runs in the background)
def _wait(fn, timeout=600, every=5):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        out = fn()
        if out:
            return out
        time.sleep(every)
    return None


def test_llm_job_runs_in_background_and_suggestions_are_verified():
    st = client.get("/llm/status").json()
    assert st["state"] in ("running", "done", "idle", "cancelled"), st
    if st["state"] == "idle":
        assert client.post("/llm/classify").status_code == 202
    got = _wait(lambda: (r := client.get("/llm/suggestions").json())["suggestions"] and r, timeout=600)
    assert got, "no incident was classified within 10 minutes"
    for s in got["suggestions"]:
        assert s["label"] in ("AI-suggested", "NLI-suggested")
        assert "Root cause category" not in s["text"]  # label masked from the input
        assert s["entity"] is None or s["entity"] not in s["text"]  # narrative only, no rendered header
        cands = {c["clause"] for c in s["candidates"]}
        if s["state"] == "corroborated":
            assert s["clause"] in cands
            assert s["checks"]["incident_quote_verbatim"] and s["checks"]["clause_quote_verbatim"]
            a = s["checks"]["agreement"]
            assert (a in ("retrieval", "either") and s["checks"]["retrieval_rank"] == 1) or s["checks"]["nli"] >= st.get("nli_agreement", 0)
        if s["weakness_candidate"]:
            assert s["state"] == "corroborated" and all(v["status"] in ("compliant", "accepted_risk") for v in s["rule_verdicts"])
    # human review round-trips and is attached to the suggestion
    s = got["suggestions"][0]
    r = client.post(f"/llm/suggestions/{quote(s['id'], safe='')}/review", json={"decision": "reject", "note": "test"})
    assert r.status_code == 200 and r.json()["review"]["decision"] == "reject"
    assert client.post(f"/llm/suggestions/{quote(s['id'], safe='')}/review", json={"decision": "maybe"}).status_code == 422
    w = client.get("/assurance/weaknesses").json()
    assert s["id"] not in {x["id"] for x in w["weaknesses"]}  # rejected links never show as weaknesses
    assert client.delete(f"/llm/suggestions/{quote(s['id'], safe='')}/review").json()["review"] is None  # leave no test state


def test_drafted_bindings_are_validated_dry_run_and_exportable():
    reqs = client.get("/assurance/requirements").json()["requirements"]
    pol = reqs[0]["policy"]["doc_id"]
    ids = [
        q["id"]
        for q in reqs
        if q["policy"]["doc_id"] == pol and q.get("modality") == "obligation" and q.get("kind") != "table_row" and q.get("thresholds")
    ][:2]
    r = client.post(f"/drafts/bindings?policy={pol}&compare=true&only={','.join(ids)}")
    assert r.status_code in (202, 409), r.text
    assert client.post("/drafts/bindings?policy=NO-SUCH-POLICY").status_code == 404
    d = _wait(
        lambda: (x := client.get(f"/drafts/bindings/{pol}").json()).get("job", {}).get("state") in ("done", "failed") and x,
        timeout=900,
        every=10,
    )
    assert d and d["job"]["state"] == "done", d
    assert {b["requirement"] for b in d["bindings"]} | {m["requirement"] for m in d["manual"]} == set(ids)
    for b in d["bindings"]:
        assert "validation" in b and "dry_run" in b
        assert '"value"' not in str(b["binding"]["params"]) or "from_policy" in str(b["binding"]["params"])
    assert "comparison" in d and d["provenance"]["model"]
    if d["bindings"]:
        bid = d["bindings"][0]["binding"]["id"]
        assert client.post(f"/drafts/bindings/{pol}/{quote(bid, safe='')}/review", json={"decision": "accept"}).status_code == 200
        y = client.get(f"/drafts/bindings/{pol}/export.yaml")
        assert y.status_code == 200 and bid in y.text and "standards:" in y.text
    assert client.delete(f"/drafts/bindings/{pol}").status_code == 200  # leave no test state
    assert client.get(f"/drafts/bindings/{pol}").status_code == 404
    # the official assessment is untouched by drafting
    assert client.get("/assurance/posture").json()["assessment_id"] == client.get("/health").json()["assessment"]["assessment_id"]
