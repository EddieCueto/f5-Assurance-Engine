"""Deep dive, Option 1: which services are likely to breach a control or clause in the next N weeks if nothing changes.

Two kinds of risk, deliberately kept apart because their uncertainty is different:
  scheduled  - date-driven rules (DR test windows, restore-test age, certificate validity, exception expiry). The same
               reviewed rules are re-run at each future week on the same data; a flip is certain unless someone acts.
  telemetry  - weekly control measurements (RS-9). A two-state Markov model per (service, control) with Beta priors
               pooled per control (empirical Bayes) gives P(>= finding_run consecutive breaches within N weeks) with
               an 80% credible interval; validated by a backtest (fit on early weeks, score the later ones).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from . import scheduled, telemetry

HORIZON_WEEKS = 8


def run(data_dir: Path, as_of: date, official: dict, weeks: int = HORIZON_WEEKS) -> dict[str, Any]:
    sched = scheduled.project(data_dir, as_of, weeks)
    tele = telemetry.forecast(data_dir, as_of, official, weeks)
    return {"as_of": as_of.isoformat(), "weeks": weeks, "scheduled": sched, **tele}
