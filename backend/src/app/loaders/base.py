"""Loader registry. Add a new format by writing one module with a @register_loader class."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schema import Record

_LOADERS: dict[str, type[Loader]] = {}


@dataclass
class SourceBatch:
    source_file: str  # relative path used as source id
    source_type: str  # csv | json | pdf | ...
    records: list[Record] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    quarantine: list[dict[str, Any]] = field(default_factory=list)
    source_flags: list[dict[str, Any]] = field(default_factory=list)


class Loader:
    source_type = "unknown"
    extensions: tuple[str, ...] = ()

    def load(self, path: Path, source_id: str, cfg: dict) -> SourceBatch:  # pragma: no cover - interface
        raise NotImplementedError


def register_loader(cls: type[Loader]) -> type[Loader]:
    for ext in cls.extensions:
        _LOADERS[ext.lower()] = cls
    return cls


def loader_for(path: Path) -> Loader | None:
    cls = _LOADERS.get(path.suffix.lower())
    return cls() if cls else None


def supported_extensions() -> list[str]:
    return sorted(_LOADERS)


def read_text_detect(path: Path) -> tuple[str, str, list[str]]:
    """Read bytes, detect encoding (BOM aware). Returns (text, encoding, notes)."""
    from charset_normalizer import from_bytes

    data = path.read_bytes()
    notes: list[str] = []
    if data.startswith(b"\xef\xbb\xbf"):
        notes.append("utf8_bom_stripped")
        return data[3:].decode("utf-8"), "utf-8-sig", notes
    try:
        return data.decode("utf-8"), "utf-8", notes
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        enc = best.encoding if best else "latin-1"
        notes.append(f"non_utf8_encoding:{enc}")
        return data.decode(enc, errors="replace"), enc, notes
