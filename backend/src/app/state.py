"""Small SQLite state: source reports, registries, jobs, intensity feedback, model-score cache."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .config import STATE_DIR

_lock = threading.Lock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (source_file TEXT PRIMARY KEY, file_sha TEXT, ingested_at TEXT, as_of TEXT,
    doc_count INTEGER, report TEXT, schema TEXT);
CREATE TABLE IF NOT EXISTS registries (name TEXT PRIMARY KEY, data TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT, created_at REAL, updated_at REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, text TEXT, label REAL,
    note TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS assessments (id TEXT PRIMARY KEY, created_at TEXT, as_of TEXT, inputs_sha TEXT,
    verdicts_sha TEXT, summary TEXT, record TEXT);
CREATE TABLE IF NOT EXISTS llm_reviews (key TEXT PRIMARY KEY, decision TEXT, note TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS binding_drafts (doc_id TEXT PRIMARY KEY, created_at TEXT, draft TEXT);
CREATE TABLE IF NOT EXISTS intensity_cache (text_hash TEXT, model TEXT, score REAL, PRIMARY KEY (text_hash, model));
"""


class State:
    def __init__(self, path: Path | None = None):
        path = path or STATE_DIR / "engine.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def _exec(self, sql: str, args: tuple = ()) -> list[tuple]:
        with _lock:
            cur = self.conn.execute(sql, args)
            rows = cur.fetchall()
            self.conn.commit()
            return rows

    # sources
    def save_source(self, source_file: str, sha: str, ingested_at: str, as_of: str, n: int, report: dict, schema: dict):
        self._exec(
            "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?)",
            (source_file, sha, ingested_at, as_of, n, json.dumps(report, default=str), json.dumps(schema, default=str)),
        )

    def sources(self) -> list[dict]:
        return [
            {"source_file": r[0], "file_sha": r[1], "ingested_at": r[2], "as_of": r[3], "doc_count": r[4]}
            for r in self._exec("SELECT source_file, file_sha, ingested_at, as_of, doc_count FROM sources ORDER BY source_file")
        ]

    def report(self, source_file: str) -> dict | None:
        rows = self._exec("SELECT report FROM sources WHERE source_file=?", (source_file,))
        return json.loads(rows[0][0]) if rows else None

    def delete_source(self, source_file: str) -> None:
        self._exec("DELETE FROM sources WHERE source_file=?", (source_file,))

    def reset_derived(self) -> None:
        """Forget everything derived from the data (reports, registries, model-score cache).
        Human feedback labels are kept: they are inputs, not results."""
        self._exec("DELETE FROM sources")
        self._exec("DELETE FROM registries")
        self._exec("DELETE FROM intensity_cache")

    # assessments: an append-only audit log (latest N kept); the API serves the current evaluation's record
    def save_assessment(self, rec: dict, keep: int = 100) -> None:
        self._exec(
            "INSERT INTO assessments VALUES (?,?,?,?,?,?,?)",
            (
                rec["assessment_id"],
                rec["created_at"],
                rec["as_of"],
                rec["inputs_sha256"],
                rec["verdicts_sha256"],
                json.dumps(rec["summary"], default=str),
                json.dumps(rec, default=str),
            ),
        )
        self._exec("DELETE FROM assessments WHERE id NOT IN (SELECT id FROM assessments ORDER BY created_at DESC LIMIT ?)", (keep,))

    def assessments(self) -> list[dict]:
        return [
            {
                "assessment_id": r[0],
                "created_at": r[1],
                "as_of": r[2],
                "inputs_sha256": r[3],
                "verdicts_sha256": r[4],
                "summary": json.loads(r[5]),
            }
            for r in self._exec("SELECT id, created_at, as_of, inputs_sha, verdicts_sha, summary FROM assessments ORDER BY created_at DESC")
        ]

    def assessment(self, aid: str) -> dict | None:
        rows = self._exec("SELECT record FROM assessments WHERE id=?", (aid,))
        return json.loads(rows[0][0]) if rows else None

    # human reviews of AI suggestions (inputs, like feedback labels: kept across evaluations)
    def save_llm_review(self, key: str, decision: str, note: str | None) -> dict:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._exec("INSERT OR REPLACE INTO llm_reviews VALUES (?,?,?,?)", (key, decision, note, now))
        return {"decision": decision, "note": note, "at": now}

    def delete_llm_review(self, key: str) -> None:
        self._exec("DELETE FROM llm_reviews WHERE key=?", (key,))

    def llm_review(self, key: str) -> dict | None:
        rows = self._exec("SELECT decision, note, created_at FROM llm_reviews WHERE key=?", (key,))
        return {"decision": rows[0][0], "note": rows[0][1], "at": rows[0][2]} if rows else None

    # LLM-drafted rule bindings (B2), with per-binding review state
    def save_draft(self, doc_id: str, draft: dict) -> None:
        self._exec(
            "INSERT OR REPLACE INTO binding_drafts VALUES (?,?,?)", (doc_id, draft.get("created_at"), json.dumps(draft, default=str))
        )

    def delete_draft(self, doc_id: str) -> None:
        self._exec("DELETE FROM binding_drafts WHERE doc_id=?", (doc_id,))

    def draft(self, doc_id: str) -> dict | None:
        rows = self._exec("SELECT draft FROM binding_drafts WHERE doc_id=?", (doc_id,))
        return json.loads(rows[0][0]) if rows else None

    def source_hashes(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self._exec("SELECT source_file, file_sha FROM sources")}

    # registries
    def save_registries(self, regs: dict[str, dict]) -> None:
        for name, data in regs.items():
            self._exec("INSERT OR REPLACE INTO registries VALUES (?,?,?)", (name, json.dumps(data, default=str), time.strftime("%FT%TZ")))

    def registries(self) -> dict[str, dict]:
        return {n: json.loads(d) for n, d in self._exec("SELECT name, data FROM registries")}

    # jobs
    def job_put(self, job_id: str, status: str, detail: dict) -> None:
        now = time.time()
        self._exec(
            "INSERT INTO jobs VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status, "
            "updated_at=excluded.updated_at, detail=excluded.detail",
            (job_id, status, now, now, json.dumps(detail, default=str)),
        )

    def job_get(self, job_id: str) -> dict | None:
        rows = self._exec("SELECT id, status, created_at, updated_at, detail FROM jobs WHERE id=?", (job_id,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r[0], "status": r[1], "created_at": r[2], "updated_at": r[3], **json.loads(r[4])}

    def jobs(self, limit: int = 20) -> list[dict]:
        return [
            {"id": r[0], "status": r[1], "updated_at": r[2]}
            for r in self._exec("SELECT id, status, updated_at FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        ]

    # feedback
    def add_feedback(self, doc_id: str, text: str, label: float, note: str | None) -> int:
        self._exec(
            "INSERT INTO feedback (doc_id, text, label, note, created_at) VALUES (?,?,?,?,?)", (doc_id, text, label, note, time.time())
        )
        return self._exec("SELECT count(*) FROM feedback")[0][0]

    def feedback(self) -> list[dict[str, Any]]:
        return [{"doc_id": r[0], "text": r[1], "label": r[2]} for r in self._exec("SELECT doc_id, text, label FROM feedback")]

    # model cache
    def cached_scores(self, hashes: list[str], model: str) -> dict[str, float]:
        out = {}
        for i in range(0, len(hashes), 500):
            part = hashes[i : i + 500]
            q = ",".join("?" * len(part))
            out.update(
                {
                    h: s
                    for h, s in self._exec(
                        f"SELECT text_hash, score FROM intensity_cache WHERE model=? AND text_hash IN ({q})", (model, *part)
                    )
                }
            )
        return out

    def cache_scores(self, scores: dict[str, float], model: str) -> None:
        with _lock:
            self.conn.executemany("INSERT OR REPLACE INTO intensity_cache VALUES (?,?,?)", [(h, model, s) for h, s in scores.items()])
            self.conn.commit()


_state: State | None = None


def get_state() -> State:
    global _state
    if _state is None:
        _state = State()
    return _state
