"""Deep dive (Option 1): forecast mechanics on synthetic series, plus the scheduled projection on the fixture data."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
from app.forecast import scheduled
from app.forecast import telemetry as T

FIXTURE_DATA = Path(__file__).resolve().parent / "fixtures" / "data"

TH = {"op": ">=", "value": 98.0}


def _series(values, start=date(2026, 5, 10)):
    return [(start + timedelta(weeks=i), (v < 98.0) if v is not None else None, v) for i, v in enumerate(values)]


def test_run_probability_is_exact_for_known_parameters():
    # p01 = p11 = 1: every week breaches -> a 2-week run happens in week 2 for sure; 0 -> never
    one, zero = np.ones(1), np.zeros(1)
    assert T.p_run_within(one, one, 0, 2, 2)[0] == 1.0
    assert T.p_run_within(one, one, 0, 2, 1)[0] == 0.0
    assert T.p_run_within(zero, zero, 0, 2, 8)[0] == 0.0
    assert T.p_run_within(one, one, 1, 2, 1)[0] == 1.0  # already one week in: the next breach makes the finding
    # independent weeks with p = 0.5: P(no "11" in 3 weeks) = 5/8 -> 3/8
    h = np.full(1, 0.5)
    assert abs(T.p_run_within(h, h, 0, 2, 3)[0] - 3 / 8) < 1e-12


def test_drift_towards_the_threshold_is_flagged_and_a_flat_series_is_not():
    rng = np.random.default_rng(0)
    drifting = _series(list(np.linspace(99.6, 98.3, 12) + rng.normal(0, 0.05, 12)))
    flat = _series(list(99.5 + rng.normal(0, 0.05, 12)))
    d = T.trend_risk(drifting, TH, 2, 8, np.random.default_rng(1))
    f = T.trend_risk(flat, TH, 2, 8, np.random.default_rng(1))
    assert d["p"] > 0.8 and d["watch"] and d["slope_per_week"] < 0
    assert f["p"] < 0.05 and not f["watch"]


def test_values_the_preprocessing_rejected_do_not_drive_the_trend():
    pts = _series([99.0] * 11 + [None])
    pts.insert(6, (pts[5][0] + timedelta(days=3), None, 9850.0))  # out-of-range "%" kept as raw value, breach unknown
    r = T.trend_risk(pts, TH, 2, 8, np.random.default_rng(1))
    assert r["p"] < 0.05 and abs(r["slope_per_week"]) < 0.01


def test_transitions_skip_unknown_weeks_and_gaps():
    pts = _series([99, 97, None, 97, 99])
    n = T.transitions(pts)
    assert n.sum() == 2 and n[0, 1] == 1 and n[1, 0] == 1  # 99->97 and 97->99 only; pairs touching None dropped


def test_scheduled_projection_only_lists_new_date_driven_failures():
    as_of = date(2026, 11, 1)
    out = scheduled.project(FIXTURE_DATA, as_of, 4)
    ids = {x["id"] for x in out}
    assert "RS-6.certificates|SVC-010" in ids  # compliant on 11-01, fails before 11-29 (see the as_of fix)
    for x in out:
        assert x["now"] not in ("non_compliant", "insufficient_evidence") and x["becomes"] in ("non_compliant", "insufficient_evidence")
        assert as_of < date.fromisoformat(x["by"]) <= as_of + timedelta(weeks=4)
        assert x["explanation"] and x["probability"] == 1.0
