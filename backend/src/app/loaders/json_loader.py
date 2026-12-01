"""Generic JSON loader.

* `record_path` (dotted, e.g. `services`) selects the array of records; otherwise the first/largest
  array of objects is used, or the document itself if it is an object.
* Top-level scalars become *context* (e.g. snapshot_taken_at) inherited by every record.
* Nested dicts are flattened with dot keys; lists of dicts become child records; lists of scalars stay lists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import Record
from .base import Loader, SourceBatch, read_text_detect, register_loader


def _flatten(obj: dict, prefix: str = "") -> tuple[dict, dict[str, list]]:
    flat: dict[str, Any] = {}
    children: dict[str, list] = {}
    for k, v in obj.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            f, c = _flatten(v, key + ".")
            if not v:
                flat[key] = None
            flat.update(f)
            children.update(c)
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            children[key] = v
        else:
            flat[key] = v
    return flat, children


def _get_path(doc: Any, path: str) -> Any:
    cur = doc
    for part in path.split("."):
        cur = cur[part]
    return cur


@register_loader
class JsonLoader(Loader):
    source_type = "json"
    extensions = (".json", ".jsonl", ".ndjson")

    def load(self, path: Path, source_id: str, cfg: dict) -> SourceBatch:
        text, enc, notes = read_text_detect(path)
        batch = SourceBatch(source_id, self.source_type, meta={"encoding": enc})
        for n in notes:
            batch.source_flags.append({"code": n})
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            doc: Any = []
            for i, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        doc.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        batch.quarantine.append({"ref": f"{source_id}#line={i}", "reason": f"json_error: {e}"})
        else:
            doc = json.loads(text)

        context: dict[str, Any] = {}
        rpath = cfg.get("record_path")
        if isinstance(doc, dict):
            context = {k: v for k, v in doc.items() if not isinstance(v, (dict, list))}
            if rpath:
                items = _get_path(doc, rpath)
            else:
                arrays = {k: v for k, v in doc.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)}
                if arrays:
                    rpath, items = max(arrays.items(), key=lambda kv: len(kv[1]))
                else:
                    rpath, items = "$", [doc]
        else:
            rpath, items = rpath or "$", doc
        batch.meta.update({"record_path": rpath, "context": context})

        rtype = cfg.get("record_type") or Path(source_id).stem
        for idx, item in enumerate(items):
            ref = f"{source_id}#{rpath}[{idx}]"
            if not isinstance(item, dict):
                batch.quarantine.append({"ref": ref, "reason": "non_object_record", "raw": item})
                continue
            flat, children = _flatten(item)
            rec = Record(source_id, self.source_type, ref, rtype, raw=flat, context=dict(context))
            batch.records.append(rec)
            for ckey, clist in children.items():
                for cidx, child in enumerate(clist):
                    cflat, _ = _flatten(child)
                    batch.records.append(
                        Record(
                            source_id,
                            self.source_type,
                            f"{ref}.{ckey}[{cidx}]",
                            f"{rtype}.{ckey}",
                            raw=cflat,
                            context=dict(context),
                            parent_ref=ref,
                        )
                    )
            rec.extra["children"] = {k: len(v) for k, v in children.items()}
            rec.extra["child_items"] = children
        return batch
