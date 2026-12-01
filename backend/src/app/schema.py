"""Core data contracts. `Document` is the contract consumed by part 2 (RAG / compliance)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

# Flags that are pure normalisation trivia (value changed form, meaning unchanged).
INFO_FLAGS = {
    "whitespace_trimmed",
    "case_normalized",
    "unicode_normalized",
    "date_format_normalized",
    "id_case_normalized",
    "list_split",
    "header_normalized",
    "numeric_cast",
    "repeated_text",
    "not_applicable",
    "ambiguous_date_resolved",
}


class DQFlag(BaseModel):
    code: str
    field: Optional[str] = None
    detail: Optional[str] = None
    severity: Literal["info", "warn"] = "warn"

    @classmethod
    def make(cls, code: str, field: str | None = None, detail: str | None = None) -> DQFlag:
        return cls(code=code, field=field, detail=detail, severity="info" if code in INFO_FLAGS else "warn")


@dataclass
class Record:
    """A single logical record moving through preprocessing.

    raw    -> original values exactly as read (strings / JSON scalars), never modified
    values -> normalised, typed values
    """

    source_file: str
    source_type: str
    source_ref: str
    record_type: str
    raw: dict[str, Any]
    values: dict[str, Any] = field(default_factory=dict)
    flags: list[DQFlag] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    times: dict[str, Any] = field(default_factory=dict)  # event_time / valid_from / valid_to / observed_at
    time_confidence: str = "none"
    entities: dict[str, list[str]] = field(default_factory=dict)
    parent_ref: Optional[str] = None
    doc_kind: str = "record"
    text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. policy_meta, thresholds

    def flag(self, code: str, field: str | None = None, detail: str | None = None) -> None:
        self.flags.append(DQFlag.make(code, field, detail))

    def has_flag(self, code: str) -> bool:
        return any(f.code == code for f in self.flags)


class Document(BaseModel):
    id: str
    source_file: str
    source_type: str
    source_ref: str
    record_type: str
    doc_kind: Literal["record", "gap", "policy_clause", "policy_table", "policy_meta", "chunk"] = "record"
    parent_ref: Optional[str] = None
    entities: dict[str, list[str]] = Field(default_factory=dict)
    text: str
    text_hash: str
    fields: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    event_time: Optional[str] = None
    event_ts: Optional[float] = None
    valid_from: Optional[str] = None
    valid_from_ts: Optional[float] = None
    valid_to: Optional[str] = None
    valid_to_ts: Optional[float] = None
    observed_at: Optional[str] = None
    time_confidence: str = "none"
    dq_flags: list[DQFlag] = Field(default_factory=list)
    dq_codes: list[str] = Field(default_factory=list)
    intensity: float = 0.0
    intensity_source: dict[str, Any] = Field(default_factory=dict)
    needs_review: bool = False  # RF and neural scores disagree beyond ENSEMBLE_THRESHOLD
    policy_meta: Optional[dict[str, Any]] = None
    ingested_at: str
