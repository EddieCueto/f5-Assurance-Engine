from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from ..schema import Record
from .base import Loader, SourceBatch, read_text_detect, register_loader


def snake(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name.strip())
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.strip("_").lower() or "col"


def detect_delimiter(text: str, default: str = ",", sample_rows: int = 200) -> str:
    """Pick the delimiter whose rows most consistently match the header's column count.
    (csv.Sniffer is fooled by delimiters inside multi-value cells such as 'a,b'.)"""
    best, best_score = default, (-1.0, 0)
    lines = text.splitlines()[: sample_rows + 1]
    for d in [default] + [c for c in (",", ";", "\t", "|") if c != default]:
        rows = [r for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=d) if any(c.strip() for c in r)]
        if not rows or len(rows[0]) < 2:
            continue
        n = len(rows[0])
        consistency = sum(len(r) == n for r in rows[1:]) / max(1, len(rows) - 1)
        score = (round(consistency, 3), n)
        if score > best_score:
            best, best_score = d, score
    return best


@register_loader
class CsvLoader(Loader):
    source_type = "csv"
    extensions = (".csv", ".tsv")

    def load(self, path: Path, source_id: str, cfg: dict) -> SourceBatch:
        text, enc, notes = read_text_detect(path)
        batch = SourceBatch(source_id, self.source_type, meta={"encoding": enc})
        for n in notes:
            batch.source_flags.append({"code": n})
        delim = cfg.get("delimiter") or detect_delimiter(text, default="\t" if path.suffix.lower() == ".tsv" else ",")
        batch.meta["delimiter"] = delim
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows = list(reader)
        if not rows:
            return batch
        header_raw = rows[0]
        header = [snake(h) for h in header_raw]
        # de-duplicate header names
        seen: dict[str, int] = {}
        for i, h in enumerate(header):
            if h in seen:
                seen[h] += 1
                header[i] = f"{h}_{seen[h]}"
            else:
                seen[h] = 0
        if header != [h.strip() for h in header_raw]:
            batch.source_flags.append({"code": "header_normalized", "detail": dict(zip(header, header_raw))})
        batch.meta["columns"] = header
        batch.meta["original_columns"] = header_raw
        rtype = cfg.get("record_type") or Path(source_id).stem
        for i, row in enumerate(rows[1:], start=2):  # line number in file (1 = header)
            if not any(c.strip() for c in row):
                continue  # blank line, not a record
            if len(row) != len(header):
                batch.quarantine.append(
                    {
                        "ref": f"{source_id}#line={i}",
                        "reason": "column_count_mismatch",
                        "expected": len(header),
                        "got": len(row),
                        "raw": row,
                    }
                )
                continue
            raw = dict(zip(header, row))
            batch.records.append(Record(source_id, self.source_type, f"{source_id}#line={i}", rtype, raw=raw))
        return batch
