from datetime import date
from pathlib import Path

import pytest
from app.config import load_config, source_config
from app.loaders import loader_for
from app.preprocess.run import preprocess

AS_OF = date(2026, 11, 29)
# Frozen copy of the original sample data: the exact-quirk tests prove the preprocessing logic
# independently of whatever dataset is mounted at /data (which may be modified by a reviewer).
FIXTURE_DATA = Path(__file__).resolve().parent / "fixtures" / "data"


def load_dir(root: Path, cfg=None):
    cfg = cfg or load_config()
    batches = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and loader_for(p):
            sid = str(p.relative_to(root))
            batches.append(loader_for(p).load(p, sid, source_config(sid, cfg)))
    return batches


@pytest.fixture(scope="session")
def processed():
    cfg = load_config()
    batches = load_dir(FIXTURE_DATA, cfg)
    out = preprocess(batches, cfg, AS_OF, {})
    recs = {b.source_file: b.records for b in batches}
    return {"recs": recs, "reports": out["reports"], "regs": out["registries"], "batches": batches}


def find(recs, **kv):
    return [r for r in recs if all(r.values.get(k) == v for k, v in kv.items())]
