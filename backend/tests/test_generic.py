"""Unknown sources must work with zero config: auto-detection + quarantine instead of dropping."""

from datetime import date
from pathlib import Path

from app.config import load_config, source_config
from app.loaders import loader_for
from app.normalize.text import render
from app.preprocess.dates import infer_column_order, interpretations
from app.preprocess.run import preprocess


def test_interpretations():
    assert len(interpretations("03/06/2026", ["iso", "%d/%m/%Y", "%m/%d/%Y"])) == 2
    assert len(interpretations("22/08/2026", ["iso", "%d/%m/%Y", "%m/%d/%Y"])) == 1
    assert interpretations("2026-06-12T09:27:00Z", ["iso"])[0][1] == "iso"
    assert infer_column_order(["01/13/2026", "02/02/2026"])["order"] == "monthfirst"
    assert infer_column_order(["13/01/2026", "01/13/2026"])["order"] == "conflict"


def test_unknown_csv(tmp_path: Path):
    p = tmp_path / "vendor_audit.csv"
    p.write_bytes(
        "﻿Audit ID;Vendor;Audit Date;Score;Sites;Notes\n"
        "AUD-1;acme;01/13/2026;87.5;a,b;All good\n"
        "aud-2;  Globex ;02/02/2026;N/A;c;\n"
        "AUD-3;Initech;02/14/2026;91;d;Late report\n"
        "AUD-4;Broken\n".encode()
    )
    cfg = load_config()
    b = loader_for(p).load(p, p.name, source_config(p.name, cfg))
    assert len(b.records) == 3 and len(b.quarantine) == 1
    preprocess([b], cfg, date(2026, 11, 29), {})
    r1, r2, r3 = b.records
    assert r1.values["audit_date"] == "2026-01-13"  # month-first inferred from 01/13
    assert r2.values["audit_date"] == "2026-02-02"
    assert r2.values["audit_id"] == "AUD-2" and r2.has_flag("id_case_normalized")
    assert r2.values["vendor"] == "Globex" and r2.has_flag("whitespace_trimmed")
    assert r2.values["score"] is None and r2.has_flag("missing_value")
    assert r1.values["score"] == 87.5
    assert r1.values["sites"] == ["a", "b"]
    txt = render(r2, source_config(p.name, cfg))
    assert "AUD-2" in txt and "missing" in txt
