"""Random Forest + neural ensemble: features, agreement rule, out-of-fold fitting, benchmark smoke test.
Runs on the frozen fixtures (no Qdrant, no neural model needed)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from app.intensity import ensemble
from app.intensity.features import features
from app.pipeline import build_documents
from app.preprocess.run import preprocess

from .conftest import AS_OF, FIXTURE_DATA, load_dir


@pytest.fixture(scope="module")
def built():
    from app.config import load_config

    cfg = load_config()
    batches = load_dir(FIXTURE_DATA, cfg)
    pp = preprocess(batches, cfg, AS_OF, {})
    return build_documents(batches, pp["configs"], AS_OF)


def _first(docs, **kv):
    return next(d for d in docs if all((d.fields or {}).get(k) == v for k, v in kv.items()))


# ---------------------------------------------------------------- features
def test_features_same_for_document_and_payload(built):
    docs, _, _ = built
    for d in docs[:: max(1, len(docs) // 200)]:
        payload = json.loads(json.dumps({"doc_id": d.id, **d.model_dump(exclude={"id"})}))
        assert features(d) == features(payload)
        assert features(d) == features(d)  # deterministic


def test_mixed_type_value_gets_numeric_and_categorical_slots(built):
    docs, _, _ = built
    num = _first(docs, value="98.8")
    cat = next(d for d in docs if str((d.fields or {}).get("value", "")).lower() == "pass")
    assert features(num)["value__num"] == 98.8 and features(num)["value_num"] == 98.8
    fc = features(cat)
    assert fc["value=pass"] == 1.0 and "value__num" not in fc


def test_multi_value_cells_and_missing_values(built):
    docs, _, _ = built
    svc = next(d for d in docs if d.record_type == "service" and len(d.fields.get("regions_declared") or []) == 2)
    f = features(svc)
    assert f["regions_declared__len"] == 2.0
    regions = [k for k in f if k.startswith("regions_declared[]=")]
    assert len(regions) == 2
    dr_empty = next(d for d in docs if d.record_type == "dr_test" and d.fields.get("evidence_ref") is None)
    assert features(dr_empty)["evidence_ref__missing"] == 1.0


def test_features_never_use_text_or_neural_scores(built):
    docs, _, _ = built
    d = docs[0]
    assert not any(k.startswith(("intensity", "text", "nn_")) for k in features(d))
    altered = d.model_copy(update={"text": "CATASTROPHIC OUTAGE " * 20, "intensity": 0.99})
    assert features(altered) == features(d)


def test_severity_drop_removes_label(built):
    docs, _, _ = built
    inc = next(d for d in docs if d.record_type == "incident")
    assert any("severity" in k for k in features(inc))
    assert not any("severity" in k for k in features(inc, drop=("severity",)))
    from scripts.benchmark_intensity import SEV_MASK

    assert not re.search(r"SEV\s*\d", SEV_MASK.sub("", inc.text), re.I)


# ---------------------------------------------------------------- agreement rule
def test_agreement_rule_user_example():
    e = ensemble.decide(0.985, 0.979, threshold_points=0.8)  # |98.5 - 97.9| = 0.6 <= 0.8
    assert e["agreed"] and not e["needs_review"]
    assert e["diff"] == pytest.approx(0.6, abs=1e-6)
    assert e["model_score"] == pytest.approx(0.982)
    e = ensemble.decide(0.985, 0.979, threshold_points=0.5)
    assert not e["agreed"] and e["needs_review"]
    assert e["model_score"] == pytest.approx(0.985)  # disagree -> higher score


def test_agreement_rule_boundary_and_rf_only():
    assert ensemble.decide(0.50, 0.55, threshold_points=5)["agreed"]  # exactly on the threshold
    e = ensemble.decide(0.4, None, threshold_points=5)
    assert e["agreed"] is None and not e["needs_review"] and e["model_score"] == 0.4


# ---------------------------------------------------------------- out-of-fold fitting
def _matrix(docs):
    from sklearn.feature_extraction import DictVectorizer

    return DictVectorizer(sparse=True).fit_transform([features(d) for d in docs]).tocsr()


def test_oof_score_does_not_see_own_label(built, monkeypatch):
    monkeypatch.setattr(ensemble, "TREES", 30)
    docs, recs, icfgs = built
    sub = [i for i, d in enumerate(docs) if d.record_type in ("incident", "dr_test", "service")]
    docs_s = [docs[i] for i in sub]
    groups = [recs[i].source_ref for i in sub]
    X = _matrix(docs_s)
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, len(sub))
    w = np.ones(len(sub))
    rf1, _ = ensemble.oof_scores(X, y, w, groups, None)
    y2 = y.copy()
    y2[0] = 1.0 - y2[0]  # corrupt one row's own label
    rf2, _ = ensemble.oof_scores(X, y2, w, groups, None)
    assert rf1[0] == pytest.approx(rf2[0])  # its OOF score is unaffected


def test_calibration_monotonic():
    cal = ensemble.make_calibrator().fit(np.linspace(0, 1, 50), np.linspace(0, 1, 50) ** 2)
    out = cal.predict(np.linspace(-0.5, 1.5, 100))
    assert np.all(np.diff(out) >= 0) and out.min() >= 0 and out.max() <= 1


def test_fit_and_score_end_to_end(built, monkeypatch):
    monkeypatch.setattr(ensemble, "TREES", 30)
    docs, recs, icfgs = built
    from app.intensity.rules import score_rules

    y = [score_rules(r, c)[0] for r, c in zip(recs, icfgs)]
    nn = list(np.clip(np.asarray(y) + np.random.default_rng(1).normal(0, 0.1, len(y)), 0, 1))
    out = ensemble.fit_and_score(docs, y, [1.0] * len(y), nn, [r.source_ref for r in recs], log=lambda m: None)
    assert len(out) == len(docs)
    for e in out[::50]:
        assert 0 <= e["rf"] <= 1 and 0 <= e["nn_cal"] <= 1 and e["oof"]
        assert e["needs_review"] == (e["diff"] > e["threshold"] + 1e-9)
    assert ensemble.stats["fitted"] and ensemble.stats["rf_oof_mae"] < 0.1
    later = ensemble.score(docs[:5], nn[:5])  # uploads use the full-data fit
    assert len(later) == 5 and not later[0]["oof"]


def test_too_few_rows_skips(built):
    docs, _, _ = built
    assert ensemble.fit_and_score(docs[:10], [0.5] * 10, [1.0] * 10, None, [str(i) for i in range(10)], log=lambda m: None) is None
    assert "only 10 documents" in ensemble.stats["skipped"]


# ---------------------------------------------------------------- benchmark smoke
def test_benchmark_quick_writes_report(tmp_path):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_intensity.py",
            "--quick",
            "--models",
            "majority,rf",
            "--data",
            str(FIXTURE_DATA),
            "--as-of",
            AS_OF.isoformat(),
            "--out",
            str(tmp_path),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((tmp_path / "intensity_benchmark.json").read_text())
    assert rep["A"]["masked_text_leaks"] == 0 and "rf" in rep["A"]["models"]
    assert "rf" in rep["B"]["models"] and (tmp_path / "intensity_benchmark.md").exists()
