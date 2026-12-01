"""Generic policy/standard PDF loader.

Produces:
  * one `policy_meta` record (title, doc id, version, effective date ... from the header block)
  * one `policy_clause` record per heading-delimited section (clause regexes are configurable)
  * one `policy_table` record per detected table (ruled/booktabs tables rebuilt from word positions)
All text is unicode/hyphenation/page-artifact cleaned. Thresholds are extracted to fields.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from ..preprocess.pdf_clean import drop_page_artifacts, extract_thresholds, normalize_unicode, repair_hyphenation, table_row_thresholds
from ..schema import Record
from .base import Loader, SourceBatch, register_loader

DEFAULT_HEADING_PATTERNS = [
    r"^(?P<id>[A-Z]{1,8}(?:-[A-Z]{1,8})?-\d+(?:\.\d+)*)[:.]?\s+(?P<title>[A-Z].{1,120})$",
    r"^(?P<id>(?:Section|Clause|Article|Control|Requirement)\s+[\dA-Z]+(?:\.\d+)*)[:.\s-]+(?P<title>.{1,120})$",
    r"^(?P<id>\d+(?:\.\d+){0,4})\.?\s+(?P<title>[A-Z][A-Za-z0-9 ,&/()'-]{2,100})$",
]
META_KEYS = {
    "doc_id": r"(?:document|doc|standard|policy)\s*(?:id|no\.?|number|ref(?:erence)?)",
    "version": r"version|rev(?:ision)?",
    "effective": r"effective(?:\s+date)?|valid\s+from",
    "owner": r"owner|owned\s+by",
    "applies_to": r"applies\s+to|scope",
    "approved_by": r"approved\s+by",
    "review_date": r"(?:next\s+)?review(?:\s+date)?",
}
DATE_FORMATS = ["%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%d/%m/%Y", "%B %Y"]


def parse_doc_date(s: str) -> str | None:
    s = s.strip().rstrip(".")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _is_bold(fontname: str) -> bool:
    return bool(re.search(r"bold|black|heavy|semibold", fontname, re.I))


def _table_regions(page) -> list[tuple[float, float, float, float]]:
    """Ruled tables: >= 2 horizontal rules sharing the same x-extent (booktabs top/mid/bottom rule)."""
    groups: dict[tuple[int, int], list[float]] = {}
    for ln in page.lines:
        if abs(ln["top"] - ln["bottom"]) < 2 and ln["x1"] - ln["x0"] > 80:
            groups.setdefault((round(ln["x0"]), round(ln["x1"])), []).append(ln["top"])
    cands = [(x0 - 2, min(tops), x1 + 2, max(tops)) for (x0, x1), tops in groups.items() if len(tops) >= 2]
    cands += [t.bbox for t in page.find_tables()]  # tables with full grid lines
    regions: list[tuple] = []
    for c in cands:  # de-duplicate overlapping detections of the same table
        if not any(_overlap(c, r) > 0.6 for r in regions):
            regions.append(c)
    return regions


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1
    return inter / smaller


def _center_in(obj, regions) -> bool:
    cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def _rebuild_table(page, bbox, x_tol: float) -> list[list[str]]:
    words = page.filter(lambda o: o.get("object_type") != "char" or _center_in(o, [bbox])).extract_words(x_tolerance=x_tol)
    if not words:
        return []
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if rows and abs(rows[-1][0]["top"] - w["top"]) < 3:
            rows[-1].append(w)
        else:
            rows.append([w])
    header = sorted(rows[0], key=lambda w: w["x0"])
    # column starts = header words separated by a gap larger than a normal space
    starts = [header[0]["x0"]]
    for prev, cur in zip(header, header[1:]):
        if cur["x0"] - prev["x1"] > 8:
            starts.append(cur["x0"])

    def col_of(w):
        idx = 0
        for i, s in enumerate(starts):
            if w["x0"] >= s - 3:
                idx = i
        return idx

    table: list[list[str]] = []
    for r_i, row in enumerate(rows):
        cells = [""] * len(starts)
        for w in sorted(row, key=lambda w: w["x0"]):
            c = col_of(w)
            cells[c] = (cells[c] + " " + w["text"]).strip()
        if r_i > 1 and not cells[0] and table:  # wrapped continuation line -> merge into previous row
            table[-1] = [(a + " " + b).strip() for a, b in zip(table[-1], cells)]
        else:
            table.append(cells)
    return [[normalize_unicode(c) for c in r] for r in table]


@register_loader
class PdfLoader(Loader):
    source_type = "pdf"
    extensions = (".pdf",)

    def load(self, path: Path, source_id: str, cfg: dict) -> SourceBatch:
        import pdfplumber

        pcfg = cfg.get("pdf", {})
        x_tol = float(pcfg.get("x_tolerance", 1.5))
        patterns = [re.compile(p) for p in (pcfg.get("heading_patterns") or DEFAULT_HEADING_PATTERNS)]
        batch = SourceBatch(source_id, self.source_type)

        pages_items: list[list[dict]] = []
        heights = []
        with pdfplumber.open(path) as pdf:
            batch.meta["pdf_metadata"] = {k: str(v) for k, v in (pdf.metadata or {}).items()}
            batch.meta["pages"] = len(pdf.pages)
            for pno, page in enumerate(pdf.pages, 1):
                heights.append(page.height)
                regions = _table_regions(page)
                items = []
                for bbox in regions:
                    rows = _rebuild_table(page, bbox, x_tol)
                    if len(rows) >= 2:
                        items.append({"kind": "table", "top": bbox[1], "rows": rows, "page": pno})
                text_page = page.filter(lambda o, rg=regions: o.get("object_type") != "char" or not _center_in(o, rg))
                for ln in text_page.extract_text_lines(x_tolerance=x_tol):
                    chars = [c for c in ln["chars"] if c["text"].strip()]
                    if not chars:
                        continue
                    bold = sum(_is_bold(c["fontname"]) for c in chars) / len(chars)
                    size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
                    items.append(
                        {"kind": "text", "top": ln["top"], "text": normalize_unicode(ln["text"]), "bold": bold, "size": size, "page": pno}
                    )
                pages_items.append(sorted(items, key=lambda it: it["top"]))

        pages_items, removed = drop_page_artifacts(pages_items, heights)
        for r in removed:
            batch.source_flags.append({"code": "pdf_artifact_removed", "detail": r})

        stream = [it for pg in pages_items for it in pg]
        texts = [it for it in stream if it["kind"] == "text"]
        body_size = Counter(it["size"] for it in texts).most_common(1)[0][0] if texts else 10
        vocab = {w.lower() for it in texts for w in re.findall(r"[A-Za-z]+", it["text"])}

        def heading(it) -> tuple[str | None, str] | None:
            t = it["text"]
            if len(t) > 140 or t.endswith((".", ",", ";")):
                return None
            styled = it["bold"] > 0.8 or it["size"] > body_size * 1.15
            for p in patterns:
                m = p.match(t)
                if m and (styled or pcfg.get("headings_without_style", False)):
                    return m.group("id"), m.group("title").strip()
            if styled and len(t.split()) <= 12:
                return None, t
            return None

        # --- header block / title / metadata -------------------------------------------------
        sections: list[dict] = []
        cur = {"id": None, "title": "_preamble", "lines": [], "page": 1, "tables": []}
        title = None
        for it in stream:
            if it["kind"] == "table":
                cur["tables"].append(it)
                continue
            h = heading(it)
            if h and title is None and it["page"] == 1 and not sections and not cur["lines"]:
                title = it["text"]
                continue
            if h:
                sections.append(cur)
                cur = {"id": h[0], "title": h[1], "lines": [], "page": it["page"], "tables": []}
            else:
                cur["lines"].append(it["text"])
        sections.append(cur)

        preamble = next((s for s in sections if s["title"] == "_preamble"), None)
        meta: dict = {"title": title or path.stem, "source_file": source_id}
        if preamble:
            header_text = " ".join(repair_hyphenation(preamble["lines"], vocab))
            keys_alt = "|".join(f"(?P<{k}>{v})" for k, v in META_KEYS.items())
            parts = list(re.finditer(rf"(?:^|\s)(?:{keys_alt})\s*:\s*", header_text, re.I))
            for i, m in enumerate(parts):
                key = m.lastgroup
                end = parts[i + 1].start() if i + 1 < len(parts) else len(header_text)
                val = header_text[m.end() : end].strip()
                if key in ("version",):
                    vm = re.match(r"v?(\d+(?:\.\d+)*)", val)
                    val = vm.group(1) if vm else val
                elif key == "doc_id":
                    val = val.split()[0]
                elif key in ("applies_to",):
                    val = re.split(r"(?<=\.)\s", val)[0]
                meta[key] = val
            if meta.get("effective"):
                meta["effective_date"] = parse_doc_date(meta["effective"])
                if not meta["effective_date"]:
                    batch.source_flags.append({"code": "unparsed_date", "detail": f"effective={meta['effective']}"})
            meta["preamble"] = header_text
        meta["standards_referenced"] = sorted(
            set(re.findall(r"\b(ISO(?:/IEC)?\s*\d{4,5}(?::\d{4})?)", " ".join(it["text"] for it in texts)))
        )
        if not meta.get("version"):
            vm = re.search(r"[_\s-]v?(\d+\.\d+(?:\.\d+)?)$", path.stem)
            if vm:
                meta["version"] = vm.group(1)
                batch.source_flags.append({"code": "version_from_filename", "detail": vm.group(1)})
        batch.meta["policy_meta"] = meta
        doc_key = meta.get("doc_id") or path.stem

        base_ctx = {"policy_doc_id": doc_key, "policy_version": meta.get("version"), "policy_effective": meta.get("effective_date")}
        batch.records.append(
            Record(
                source_id,
                "pdf",
                f"{source_id}#meta",
                "policy_meta",
                raw={k: v for k, v in meta.items()},
                context=dict(base_ctx),
                doc_kind="policy_meta",
            )
        )

        for s in sections:
            body = " ".join(repair_hyphenation(s["lines"], vocab)).strip()
            if s["title"] == "_preamble":
                continue
            slug = re.sub(r"\W+", "_", s["title"]).strip("_")
            ref = f"{source_id}#page={s['page']}" + (f"&clause={s['id']}" if s["id"] else f"&section={slug}")
            if body or not s["tables"]:
                rec = Record(
                    source_id,
                    "pdf",
                    ref,
                    "policy_clause",
                    raw={"clause_id": s["id"], "title": s["title"], "text": body},
                    context=dict(base_ctx),
                    doc_kind="policy_clause",
                )
                rec.extra["thresholds"] = extract_thresholds(body)
                rec.extra["obligation_terms"] = sorted(
                    set(re.findall(r"\b(must not|must|shall not|shall|required|should|may)\b", body, re.I))
                )
                batch.records.append(rec)
            for t_i, t in enumerate(s["tables"]):
                header, rows = t["rows"][0], t["rows"][1:]
                lines = [" | ".join(header)] + [" | ".join(r) for r in rows]
                row_dicts = [dict(zip(header, r)) for r in rows]
                trec = Record(
                    source_id,
                    "pdf",
                    f"{ref}&table={t_i}",
                    "policy_table",
                    raw={"clause_id": s["id"], "title": s["title"], "header": header, "rows": row_dicts, "text": "\n".join(lines)},
                    context=dict(base_ctx),
                    doc_kind="policy_table",
                    parent_ref=ref,
                )
                trec.extra["thresholds"] = [dict(th, row=r) for r in row_dicts for th in table_row_thresholds(r)]
                trec.extra["table_rows"] = row_dicts
                batch.records.append(trec)
        return batch
