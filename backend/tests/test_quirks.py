"""Every data quirk found while profiling the sample data, asserted exactly."""

from .conftest import find


def codes(rec):
    return {f.code for f in rec.flags}


def test_result_whitespace_and_case(processed):
    dr = processed["recs"]["dr_tests.csv"]
    (r,) = [r for r in dr if r.raw["result"] == "pass "]
    assert r.values["result"] == "PASS"
    assert {"whitespace_trimmed", "case_normalized"} <= codes(r)
    assert r.raw["result"] == "pass "  # raw is never modified


def test_dayfirst_dates_normalized_and_corroborated(processed):
    rep = processed["reports"]["dr_tests.csv"]
    col = next(c for c in rep["columns"]["date_columns"] if c["field"] == "test_date")
    assert col["order"] == "dayfirst" and col["normalized"] == 14 and col["conflicts"] == 0
    (r,) = find(processed["recs"]["dr_tests.csv"], test_id="DR-0019")
    assert r.raw["test_date"] == "22/08/2026" and r.values["test_date"] == "2026-08-22"
    assert r.time_confidence == "corroborated"


def test_truly_ambiguous_date_resolved_by_evidence(processed):
    (r,) = [r for r in processed["recs"]["dr_tests.csv"] if r.raw["test_date"] == "03/06/2026"]
    assert r.values["test_date"] == "2026-06-03"
    assert "ambiguous_date_resolved" in codes(r)


def test_missing_evidence_kept_as_null(processed):
    miss = [r for r in processed["recs"]["dr_tests.csv"] if r.raw["evidence_ref"] == ""]
    assert len(miss) == 9
    assert all(r.values["evidence_ref"] is None and "missing_value" in codes(r) for r in miss)


def test_dr_pass_contradicts_targets(processed):
    (r,) = find(processed["recs"]["dr_tests.csv"], test_id="DR-0019")
    assert r.extra["derived"]["within_rto_target"] is False
    assert "result_contradicts_targets" in codes(r)
    (f,) = find(processed["recs"]["dr_tests.csv"], test_id="DR-0028")
    assert f.values["result"] == "FAIL" and "result_contradicts_targets" not in codes(f)


def test_mixed_type_value_column(processed):
    tel = [r for r in processed["recs"]["control_telemetry.csv"] if r.doc_kind == "record"]
    hc = [r for r in tel if r.values["unit"] == "health_check"]
    assert all(r.values["value_num"] is None and r.values["value_cat"] in ("pass", "fail") for r in hc)
    assert sum(r.values["value_cat"] == "fail" for r in hc) == 9
    pct = [r for r in tel if r.values["unit"] == "pct_success"]
    assert all(isinstance(r.values["value_num"], float) for r in pct)


def test_scale_error_flagged_not_overwritten(processed):
    (r,) = [r for r in processed["recs"]["control_telemetry.csv"] if r.has_flag("suspected_scale_error")]
    assert r.raw["value"] == "9850.0" and r.values["value_num"] == 9850.0
    assert r.values["suggested_value"] == 98.5
    assert r.extra["derived"]["breach"] is None  # undetermined, not "met"


def test_telemetry_gaps_are_explicit_records(processed):
    gaps = [r for r in processed["recs"]["control_telemetry.csv"] if r.doc_kind == "gap"]
    assert len(gaps) == 21
    assert {r.values["service_id"] for r in gaps} == {"SVC-022"}
    assert {r.values["control_id"] for r in gaps} == {"CT-BKP-01", "CT-FO-03", "CT-PAT-04"}


def test_consecutive_breach_runs(processed):
    tel = processed["recs"]["control_telemetry.csv"]
    runs = [r for r in tel if (r.extra.get("derived") or {}).get("consecutive_breaches", 0) >= 2]
    assert runs and runs[0].values["control_id"] == "CT-PAT-04" and runs[0].values["service_id"] == "SVC-027"


def test_multi_value_cells_split(processed):
    (s,) = find(processed["recs"]["services.csv"], service_id="SVC-001")
    assert s.values["regions_declared"] == ["northeurope", "westeurope"]
    assert s.raw["regions_declared"] == "northeurope,westeurope"


def test_lowercase_id_canonicalized_and_orphaned(processed):
    for src in ("incidents.csv", "infra_snapshot.json"):
        recs = [r for r in processed["recs"][src] if r.parent_ref is None and r.values.get("service_id") == "SVC-041"]
        assert recs, src
        assert {"id_case_normalized", "orphan_ref"} <= codes(recs[0])


def test_registry_entry_missing_from_infra(processed):
    gaps = [r for r in processed["recs"]["infra_snapshot.json"] if r.record_type.endswith("_missing_entity")]
    assert [g.values["service_id"] for g in gaps] == ["SVC-036"]


def test_exceptions(processed):
    ex = {r.values["exception_id"]: r for r in processed["recs"]["exceptions.csv"]}
    assert "orphan_ref" in codes(ex["EXC-005"])  # SVC-099 not in inventory
    d6 = ex["EXC-006"].extra["derived"]
    assert d6["has_approver"] is False and d6["pending_marker"] is True
    assert ex["EXC-004"].extra["derived"]["pending_marker"] is False  # "pending vendor support" is not an approval state
    assert ex["EXC-002"].extra["derived"]["is_expired"] is True


def test_null_semantics_backups(processed):
    infra = [r for r in processed["recs"]["infra_snapshot.json"] if r.parent_ref is None and r.doc_kind == "record"]
    (shadow,) = [r for r in infra if r.values["service_id"] == "SVC-041"]
    assert {f.field for f in shadow.flags if f.code == "not_applicable"} >= {"backups.frequency_hours", "backups.last_restore_test"}
    enabled_missing = [r for r in infra if r.values["backups.enabled"] and r.values["backups.last_restore_test"] is None]
    assert enabled_missing and all(
        any(f.code == "missing_value" and f.field == "backups.last_restore_test" for f in r.flags) for r in enabled_missing
    )


def test_schema_drift_tags(processed):
    drift = processed["reports"]["infra_snapshot.json"]["columns"]["schema_drift"]
    assert drift == {"infra_service": ["tags.env", "tags.name"]}


def test_missing_owner_required(processed):
    (s,) = find(processed["recs"]["services.csv"], service_id="SVC-009")
    assert "missing_required" in codes(s)


def test_nothing_dropped(processed):
    reps = processed["reports"]
    assert reps["control_telemetry.csv"]["records_by_kind"]["record"] == 3333
    assert reps["incidents.csv"]["records"] == 136
    assert all(not r["quarantine"] for r in reps.values())
