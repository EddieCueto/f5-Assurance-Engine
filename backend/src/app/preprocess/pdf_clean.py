"""PDF text hygiene + machine-readable threshold extraction (generic, not tied to one standard)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

DASHES = {"–": "-", "—": " - ", "−": "-", "‐": "-", "‑": "-"}
QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"'}


def normalize_unicode(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)  # also expands ligatures (ﬁ -> fi)
    for a, b in {**DASHES, **QUOTES}.items():
        s = s.replace(a, b)
    s = s.replace(" ", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def repair_hyphenation(lines: list[str], vocabulary: set[str]) -> list[str]:
    """Join words split across lines with a trailing hyphen.

    The hyphen is dropped only if the de-hyphenated word appears elsewhere in the document
    (true line-break hyphenation); otherwise it is a real compound (e.g. single-week) and is kept.
    """
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        while line.endswith("-") and i + 1 < len(lines) and re.match(r"^[a-z]", lines[i + 1]):
            head = re.search(r"(\w+)-$", line)
            nxt = lines[i + 1]
            tail = re.match(r"^(\w+)", nxt)
            if head and tail and (head.group(1) + tail.group(1)).lower() in vocabulary:
                line = line[:-1] + nxt
            else:
                line = line + nxt
            i += 1
        out.append(line)
        i += 1
    return out


def drop_page_artifacts(pages: list[list[dict]], page_heights: list[float]) -> tuple[list[list[dict]], list[str]]:
    """Remove page numbers (digit-only lines in the bottom 12% of a page) and running headers/footers
    (identical lines appearing on >= 60% of pages when there are >= 3 pages)."""
    removed: list[str] = []
    repeated: set[str] = set()
    if len(pages) >= 3:
        cnt = Counter()
        for pg in pages:
            cnt.update({ln["text"] for ln in pg if ln["kind"] == "text"})
        repeated = {t for t, c in cnt.items() if c >= 0.6 * len(pages) and len(t) < 120}
    cleaned = []
    for pg, h in zip(pages, page_heights):
        keep = []
        for ln in pg:
            if ln["kind"] == "text":
                t = ln["text"].strip()
                if re.fullmatch(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", t, re.I) and ln["top"] > 0.88 * h:
                    removed.append(f"page_number:{t}")
                    continue
                if t in repeated:
                    removed.append(f"running_header:{t}")
                    continue
            keep.append(ln)
        cleaned.append(keep)
    return cleaned, removed


_NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "twenty-four": 24,
    "thirty": 30,
}
_UNIT = r"(%|percent|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|replicas?|regions?|copies|zones?)"
_OPS = [
    (r"(?:≥|>=|at least|no (?:less|fewer) than|minimum of)", ">="),
    (r"(?:≤|<=|at most|no more than|maximum of|within(?: the last)?|every)", "<="),
    (r"(?:>|more than|greater than|over)", ">"),
    (r"(?:<|less than|fewer than|under)", "<"),
]
_THRESH_RE = re.compile(
    r"(?P<op>"
    + "|".join(p for p, _ in _OPS)
    + r")\s*(?P<num>\d+(?:\.\d+)?|"
    + "|".join(_NUM_WORDS)
    + r")\s*(?P<unit>"
    + _UNIT
    + r")(?!\w)",
    re.I,
)
_COUNT_RE = re.compile(r"\bin (?P<num>\d+|" + "|".join(_NUM_WORDS) + r") or more consecutive (?P<unit>weeks?|days?|months?|periods?)", re.I)


def extract_thresholds(text: str) -> list[dict]:
    """Pull machine-readable thresholds out of policy prose/tables. The source sentence is kept."""
    out = []
    sentences = re.split(r"(?<=[.;])\s+|\n", text)
    for sent in sentences:
        for m in _THRESH_RE.finditer(sent):
            op_txt = m.group("op").lower()
            op = next(sym for pat, sym in _OPS if re.fullmatch(pat, op_txt, re.I))
            num = m.group("num").lower()
            val = float(_NUM_WORDS.get(num, num)) if num not in _NUM_WORDS else float(_NUM_WORDS[num])
            unit = m.group("unit").lower().rstrip("s") if m.group("unit") != "%" else "%"
            if unit == "percent":
                unit = "%"
            out.append({"op": op, "value": val, "unit": unit, "phrase": m.group(0), "sentence": sent.strip()})
        for m in _COUNT_RE.finditer(sent):
            num = m.group("num").lower()
            out.append(
                {
                    "op": ">=",
                    "value": float(_NUM_WORDS.get(num, num)),
                    "unit": "consecutive_" + m.group("unit").lower().rstrip("s"),
                    "phrase": m.group(0),
                    "sentence": sent.strip(),
                }
            )
    return out


def table_row_thresholds(row: dict[str, str]) -> list[dict]:
    """Thresholds from a table row. Columns named like threshold/target/limit may hold a bare symbol
    expression (e.g. '≥ 98%') or a categorical expected value (e.g. 'pass')."""
    out = []
    for col, val in row.items():
        if not re.search(r"threshold|target|limit|tolerance|expected|minimum|maximum", col, re.I) or not val:
            continue
        found = extract_thresholds(val)
        if found:
            out.extend(dict(t, column=col) for t in found)
            continue
        m = re.fullmatch(r"\s*(≥|>=|≤|<=|>|<|=)?\s*(\d+(?:\.\d+)?)\s*(%|\w+)?\s*", val)
        if m:
            op = {"≥": ">=", "≤": "<="}.get(m.group(1) or "=", m.group(1) or "==")
            out.append(
                {"op": op if op != "=" else "==", "value": float(m.group(2)), "unit": m.group(3) or "", "phrase": val, "column": col}
            )
        elif re.fullmatch(r"[A-Za-z][\w-]{0,30}", val.strip()):
            out.append({"op": "==", "value": val.strip().lower(), "unit": "category", "phrase": val, "column": col})
    return out
