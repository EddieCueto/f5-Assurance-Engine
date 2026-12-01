import pytest
from app.loaders import loader_for

from .conftest import FIXTURE_DATA

PDF = FIXTURE_DATA / "policies" / "resilience_standard_v2.3.pdf"


@pytest.fixture(scope="module")
def batch():
    if not PDF.exists():
        pytest.skip("policy PDF not mounted")
    return loader_for(PDF).load(PDF, "policies/x.pdf", {})


def test_metadata(batch):
    m = batch.meta["policy_meta"]
    assert (m["doc_id"], m["version"], m["effective_date"]) == ("ORS-STD-001", "2.3", "2026-07-01")


def test_clauses(batch):
    ids = [r.raw["clause_id"] for r in batch.records if r.record_type == "policy_clause"]
    assert ids == [f"RS-{i}" for i in range(1, 10)]
    rs1 = next(r for r in batch.records if r.raw.get("clause_id") == "RS-1")
    assert "Every production service must be registered" in rs1.raw["text"]  # word spacing repaired


def test_tables_and_thresholds(batch):
    t = next(r for r in batch.records if r.record_type == "policy_table" and r.raw["clause_id"] == "RS-9")
    th = {x["row"]["Control"]: (x["op"], x["value"]) for x in t.extra["thresholds"]}
    assert th == {"CT-BKP-01": (">=", 98.0), "CT-REP-02": ("<=", 60.0), "CT-FO-03": ("==", "pass"), "CT-PAT-04": (">=", 95.0)}
    rs6 = next(r for r in batch.records if r.raw.get("clause_id") == "RS-6")
    assert [(x["op"], x["value"], x["unit"]) for x in rs6.extra["thresholds"]] == [(">", 30.0, "day")]
    assert any(f["detail"].startswith("page_number") for f in batch.source_flags)
