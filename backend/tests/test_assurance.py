"""Assurance engine on the frozen fixtures: catalogue, policy-linked rules, verdicts, coverage, exceptions,
assessment record. Expected values below were worked out by hand from the fixture rows."""

from __future__ import annotations

import copy
from datetime import date

import pytest
from app.assurance import engine, record
from app.config import load_config
from app.pipeline import build_documents
from app.preprocess.run import preprocess

from .conftest import AS_OF, FIXTURE_DATA, load_dir


def evaluate(mutate=None, drop_pdf=False):
    cfg = load_config()
    batches = load_dir(FIXTURE_DATA, cfg)
    if drop_pdf:
        batches = [b for b in batches if b.source_type != "pdf"]
    if mutate:
        mutate(batches)
    pp = preprocess(batches, cfg, AS_OF, {})
    docs, recs, _ = build_documents(batches, pp["configs"], AS_OF)
    return batches, docs, engine.assess(docs, batches, AS_OF)


@pytest.fixture(scope="module")
def base():
    return evaluate()


def V(res, binding, entity):
    return next(v for v in res["verdicts"] if v["binding"] == binding and v["entity"] == entity)


def _edit_clause(batches, clause, old, new):
    """Simulate a new PDF wording (before preprocessing, i.e. as the loader would read it)."""
    r = next(
        r
        for b in batches
        if b.source_type == "pdf"
        for r in b.records
        if r.doc_kind == "policy_clause" and r.raw.get("clause_id") == clause
    )
    assert old in r.raw["text"]
    r.raw["text"] = r.raw["text"].replace(old, new)


# ---------------------------------------------------------------- catalogue (gap 2)
def test_catalogue_covers_every_clause_with_provenance(base):
    batches, _, res = base
    c = res["catalogue"]
    assert c["clauses"] == [f"RS-{i}" for i in range(1, 10)]
    q = next(q for q in c["requirements"] if q["id"] == "RS-3.1")
    assert q["text"].startswith("Tier 1 services must have completed a successful DR test")
    assert q["scope"]["tiers"] == ["T1"] and (q["thresholds"][0]["op"], q["thresholds"][0]["value"], q["thresholds"][0]["unit"]) == (
        "<=",
        6.0,
        "month",
    )
    assert q["source_ref"].endswith("clause=RS-3") and q["policy"]["version"] == "2.3"
    rows = {q["row_key"] for q in c["requirements"] if q["kind"] == "table_row"}
    assert rows == {"CT-BKP-01", "CT-REP-02", "CT-FO-03", "CT-PAT-04"}
    rs5 = [q for q in c["requirements"] if q["clause"] == "RS-5"]
    assert len(rs5) == 1 and "e.g. T1 depending on T2 or T3" in rs5[0]["text"]  # abbreviation is not a sentence break


def test_every_requirement_has_a_status_and_none_is_dropped(base):
    _, _, res = base
    st = res["requirement_status"]
    assert set(st) == {q["id"] for q in res["catalogue"]["requirements"]}
    assert {s["status"] for s in st.values()} <= {"bound", "applied", "by_design"}
    assert st["RS-9.4"]["status"] == "by_design" and st["RS-3.3"]["cited_by"] == ["RS-3.dr_tier1", "RS-3.dr_tier2"]


# ---------------------------------------------------------------- rules follow the policy (gap 1)
def test_binding_values_come_from_the_pdf_sentence(base):
    _, _, res = base
    v = V(res, "RS-3.dr_tier1", "SVC-001")
    p = v["params"]["window"]
    assert p["value"] == 6.0 and p["source"]["text"].startswith("Tier 1 services must have completed")
    assert p["source"]["policy"] == "ORS-STD-001 v2.3"


def test_policy_change_changes_the_check():
    def tighten(batches):
        _edit_clause(batches, "RS-3", "within the last 6 months", "within the last 3 months")

    _, _, base_res = evaluate()
    _, _, res = evaluate(tighten)
    assert V(res, "RS-3.dr_tier1", "SVC-001")["params"]["window"]["value"] == 3.0
    nc = lambda r: {v["entity"] for v in r["verdicts"] if v["binding"] == "RS-3.dr_tier1" and v["status"] == "non_compliant"}
    assert nc(base_res) < nc(res)  # strictly more T1 services fail with the tighter policy


def test_policy_value_removed_becomes_unresolved_not_a_fallback():
    def remove(batches):
        _edit_clause(batches, "RS-3", "within the last 6 months", "regularly")

    _, _, res = evaluate(remove)
    assert res["requirement_status"]["RS-3.1"]["status"] == "unresolved"
    v = V(res, "RS-3.dr_tier1", "SVC-001")
    assert v["status"] == "insufficient_evidence" and "no 'month' value" in v["reasons"][0]


def test_telemetry_thresholds_come_from_the_policy_table():
    def raise_patch_bar(batches):
        for b in batches:
            for r in b.records:
                for th in r.extra.get("thresholds") or []:
                    if (th.get("row") or {}).get("Control") == "CT-PAT-04":
                        th["value"] = 99.5

    _, docs, _ = evaluate()
    _, docs2, _ = evaluate(raise_patch_bar)
    pat = lambda ds: [d for d in ds if d.record_type == "control_measurement" and d.fields.get("control_id") == "CT-PAT-04"]
    assert all(d.fields["derived.threshold_source"].startswith("ORS-STD-001 v2.3 RS-9 table") for d in pat(docs))
    assert {d.fields["derived.threshold"] for d in pat(docs2)} == {">= 99.5"}
    assert sum(d.fields["derived.breach"] is True for d in pat(docs2)) > sum(d.fields["derived.breach"] is True for d in pat(docs))


def test_no_policy_mounted_means_no_invented_thresholds():
    _, docs, res = evaluate(drop_pdf=True)
    tel = [d for d in docs if d.record_type == "control_measurement" and d.doc_kind == "record"]
    assert tel and all("threshold_unavailable" in d.dq_codes for d in tel)
    assert all("derived.breach" not in d.fields for d in tel)
    assert res["verdicts"] == [] and res["catalogue"]["policies"] == []


# ---------------------------------------------------------------- verdicts (gap 3), hand-checked
@pytest.mark.parametrize(
    "binding,entity,status,needle",
    [
        ("RS-1.registered", "SVC-041", "non_compliant", "running but not registered"),
        ("RS-1.registered", "SVC-009", "non_compliant", "without owner_team"),
        ("RS-2.regions", "SVC-003", "non_compliant", "= 1 (fails >= 2)"),
        (
            "RS-3.dr_tier1",
            "SVC-007",
            "non_compliant",
            "DR-0019 on 2026-08-22: not successful (within_rto_target not met; recorded result PASS is overridden)",
        ),
        ("RS-3.dr_tier1", "SVC-001", "compliant", "successful test on"),
        ("RS-4.backups", "SVC-033", "non_compliant", "backups.encrypted = False"),
        ("RS-4.restore_test", "SVC-020", "non_compliant", "170 days ago; required within 90 days"),
        ("RS-5.dependencies", "SVC-004", "non_compliant", "SVC-004 -> SVC-013 -> SVC-040 (T1 depends on T3)"),
        ("RS-6.certificates", "SVC-010", "non_compliant", "24 days remaining"),
        ("RS-7.oncall", "SVC-009", "non_compliant", "oncall_rotation = None"),
        ("RS-9.controls[CT-PAT-04]", "SVC-027", "non_compliant", "2 consecutive weeks in breach"),
        ("RS-9.controls[CT-BKP-01]", "SVC-014", "observation", "single-week breach"),
        ("RS-9.controls[CT-BKP-01]", "SVC-025", "insufficient_evidence", "invalid value"),
    ],
)
def test_hand_checked_verdicts(base, binding, entity, status, needle):
    v = V(base[2], binding, entity)
    assert v["status"] == status, v["reasons"]
    assert any(needle in r for r in v["reasons"]), v["reasons"]


def test_scope_not_applicable(base):
    _, _, res = base
    t3 = next(v for v in res["verdicts"] if v["binding"] == "RS-3.dr_tier1" and v["entity_tier"] == "T3")
    assert t3["status"] == "not_applicable" and "not in scope" in t3["reasons"][0]
    rep = next(v for v in res["verdicts"] if v["binding"] == "RS-9.controls[CT-REP-02]" and v["entity_tier"] == "T2")
    assert rep["status"] == "not_applicable"


def test_every_verdict_is_explained_and_traceable(base):
    _, docs, res = base
    ids = {d.id for d in docs}
    for v in res["verdicts"]:
        assert v["reasons"], v["id"]
        assert all(e["doc_id"] in ids for e in v["evidence"]), v["id"]
        if v["status"] == "non_compliant":
            assert v["evidence"], v["id"]
        if v["status"] != "not_applicable" and v["requirement"]:
            assert v["requirement"]["text"] and v["policy"]["version"] == "2.3"


# ---------------------------------------------------------------- coverage (gap 4)
def test_missing_evidence_is_insufficient_and_listed(base):
    _, _, res = base
    v = V(res, "RS-9.controls[CT-BKP-01]", "SVC-022")
    assert v["status"] == "insufficient_evidence" and v["measured"]["missing_weeks"][:2] == ["2026-09-20", "2026-09-27"]
    assert any(e.get("note") == "missing week" for e in v["evidence"])
    assert V(res, "RS-9.controls[CT-PAT-04]", "SVC-036")["reasons"][0] == "CT-PAT-04 never reported for SVC-036"
    cov = next(c for c in res["coverage"] if c["binding"] == "RS-5.dependencies")
    assert any(m["entity"] == "SVC-036" for m in cov["missing"])


# ---------------------------------------------------------------- exceptions (gap 6)
def test_exception_validity(base):
    ex = {x["id"]: x for x in base[2]["exceptions"]}
    assert ex["EXC-002"]["problems"] == ["expired on 2026-09-30"]
    assert ex["EXC-005"]["problems"] == ["SVC-099 is not in the inventory (void)"]
    assert set(ex["EXC-006"]["problems"]) >= {"no named approver", "marked as pending approval"}
    assert ex["EXC-004"]["valid"] and ex["EXC-001"]["valid"]


def test_valid_exception_turns_breach_into_accepted_risk_for_its_clause_only(base):
    _, _, res = base
    v = V(res, "RS-2.regions", "SVC-012")
    assert v["status"] == "accepted_risk" and v["underlying_status"] == "non_compliant" and v["exception"]["id"] == "EXC-004"
    others = [x for x in res["verdicts"] if x["entity"] == "SVC-012" and x["clause"] != "RS-2"]
    assert all(x.get("exception") is None for x in others)  # RS-8: one clause only
    v = V(res, "RS-5.dependencies", "SVC-011")  # expired exception does not apply
    assert v["status"] == "non_compliant" and v["exceptions_rejected"][0]["id"] == "EXC-002"
    v = V(res, "RS-6.certificates", "SVC-031")  # pending exception does not apply
    assert v["status"] == "non_compliant" and v["exceptions_rejected"][0]["id"] == "EXC-006"


# ---------------------------------------------------------------- posture + assessment record (gap 5)
def test_posture_rollup(base):
    p = base[2]["posture"]
    assert sum(p["counts"].values()) == p["verdicts"] == len(base[2]["verdicts"])
    ent = {e["entity"]: e for e in p["by_entity"]}
    assert ent["SVC-007"]["would_fail_audit"] and ent["SVC-041"]["tier"] is None
    assert p["by_tier"]["unregistered"] == {"entities": 1, "failing": 1}


def test_assessment_record_is_complete_and_reproducible(base):
    batches, _, res = base
    hashes = {b.source_file: f"sha-{b.source_file}" for b in batches}
    r1 = record.build(res, AS_OF, hashes, {"intensity": "x"})
    r2 = record.build(copy.deepcopy(res), AS_OF, hashes, {"intensity": "y"})
    assert r1["inputs"]["data_files"] == dict(sorted(hashes.items()))
    assert r1["inputs"]["policies"][0]["version"] == "2.3" and len(r1["inputs"]["bindings"]["sha256"]) == 64
    assert len(r1["inputs"]["assurance_code_sha256"]) == 64 and r1["as_of"] == AS_OF.isoformat()
    assert r1["inputs_sha256"] == r2["inputs_sha256"] and r1["verdicts_sha256"] == r2["verdicts_sha256"]
    assert r1["assessment_id"] != r2["assessment_id"]
    r3 = record.build(res, date(2026, 12, 31), hashes, {})
    assert r3["inputs_sha256"] != r1["inputs_sha256"]


# ---------------------------------------------------------------- reference date, severity, plain-English wording
def test_as_of_defaults_to_the_snapshot_date_not_the_wall_clock(monkeypatch):
    from app import asof

    monkeypatch.delenv("AS_OF", raising=False)
    d, src = asof.resolve(FIXTURE_DATA)
    assert d == date(2026, 11, 1) and "snapshot_taken_at" in src  # the brief: "treat 2026-11-01 as today"
    monkeypatch.setenv("AS_OF", "2026-12-31")
    assert asof.resolve(FIXTURE_DATA) == (date(2026, 12, 31), "AS_OF environment variable")


def test_severity_follows_the_reviewable_rule(base):
    _, _, res = base
    v = V(res, "RS-3.dr_tier1", "SVC-007")  # T1 DR gap: high, recoverability clause -> critical
    assert (v["status"], v["severity"]) == ("non_compliant", "critical") and "RS-3 -1" in v["severity_basis"]
    for x in res["verdicts"]:
        if x["status"] in ("compliant", "not_applicable"):
            assert x["severity"] is None
        if x["status"] == "observation":  # two levels below a confirmed gap
            assert x["severity"] in ("medium", "low")
        if x["status"] == "accepted_risk":  # excepted keeps the underlying severity
            assert x["severity"] and x["underlying_status"]
        if x["status"] in ("non_compliant", "insufficient_evidence") and not x["entity_tier"]:
            assert x["severity"] in ("critical", "high", "medium")  # unregistered: assume critical-ish


def test_every_open_verdict_has_a_plain_english_explanation(base):
    _, _, res = base
    for v in res["verdicts"]:
        assert v["explanation"] and "{{" not in v["explanation"] and "template error" not in v["explanation"], v
    v = V(res, "RS-6.certificates", "SVC-031")
    assert "public-website" in v["explanation"] and "more than 30 days" in v["explanation"]
    ex = next(x for x in res["verdicts"] if x["status"] == "accepted_risk")
    assert "exception" in ex["explanation"] and ex["exception"]["id"] in ex["explanation"]


def test_binding_can_override_its_wording_without_code(base):
    batches, docs, _ = base
    b = engine.load_bindings()
    for bd in b["standards"][0]["bindings"]:
        if bd["id"] == "RS-6.certificates":
            bd["explain"] = "CERT {{ e }} {{ m.min_days }}"
    res = engine.assess(docs, batches, AS_OF, bindings=b)
    assert V(res, "RS-6.certificates", "SVC-031")["explanation"].startswith("CERT public-website (SVC-031)")
