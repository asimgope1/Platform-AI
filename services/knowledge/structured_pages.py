"""Generic structure recovery for extracted document pages.

Turns raw page text (PDF-style: running headers, wrapped lines, bullet glyphs,
numbered headings, ALL-CAPS sub-labels) into *units* that know which section and
sub-label they belong to, even when a section continues across pages.

Nothing here is specific to any one document or tenant.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional

_BULLET_CHARS = "\x7f\u2022\u25cf\u25aa\u25e6\u2023"
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d{1,2})\.\s+([A-Z][A-Za-z0-9 ,&/()\u2019'\-\u2013\u2014]{2,90})\s*$")
_PAGE_MARKER_RE = re.compile(r"^\s*--\s*\d+\s+of\s+\d+\s*--\s*$|^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE)
_ALLCAPS_LABEL_RE = re.compile(r"^[A-Z][A-Z0-9 &/,'\u2019()\-\u2013\u2014:]{4,80}$")
_NAMED_LABELS = frozenset(
    {"important notes", "important note", "notes", "note", "key points", "summary", "warning", "warnings", "tips"}
)
_NAV_SECTION_RE = re.compile(r"^(contents|table of contents|index)$", re.IGNORECASE)
_OVERVIEW_SECTION_RE = re.compile(r"\b(scope|how to use|about this guide|introduction|overview)\b", re.IGNORECASE)

@dataclass
class Unit:
    """One bullet or paragraph, with the structural context it appeared in."""

    text: str
    section: str
    section_no: Optional[str]
    sublabel: str
    page: int
    kind: str  # content | overview | navigation
    is_bullet: bool = False


def detect_running_headers(page_texts: List[str], min_ratio: float = 0.5) -> set[str]:
    """Lines repeated on at least ``min_ratio`` of pages *at the very top or bottom* (banners/footers).

    Position matters: sub-labels such as "WHO THIS APPLIES TO" also repeat on most pages but sit in
    the body, so they must never be mistaken for a running header.
    """
    if len(page_texts) < 3:
        return set()
    counts: Counter[str] = Counter()
    for text in page_texts:
        non_empty = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        edge = set(non_empty[:3]) | set(non_empty[-2:])
        counts.update(edge)
    need = max(2, int(len(page_texts) * min_ratio))
    return {line for line, n in counts.items() if n >= need and len(line) < 140 and not _NUMBERED_HEADING_RE.match(line)}


def _is_label(line: str) -> bool:
    s = line.strip()
    if s.lower() in _NAMED_LABELS:
        return True
    if not _ALLCAPS_LABEL_RE.match(s):
        return False
    words = [w for w in re.split(r"\s+", s) if re.search(r"[A-Za-z]", w)]
    # Acronym-only lines like "PM-KISAN" or "KVK" are not labels.
    return len(words) >= 2 and not s.endswith(".")


def _tidy_title(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip(" -\u2013\u2014:")


def _mark_toc_lines(lines: List[str]) -> set[int]:
    """Indices of numbered lines that sit in a run of >=2 consecutive numbered entries (a table of contents)."""
    flagged: set[int] = set()
    run: List[int] = []
    for i, ln in enumerate(lines):
        if _NUMBERED_HEADING_RE.match(ln.strip().lstrip(_BULLET_CHARS + " ")):
            run.append(i)
            continue
        if not ln.strip():
            continue
        if len(run) >= 2:
            flagged.update(run)
        run = []
    if len(run) >= 2:
        flagged.update(run)
    return flagged


_TABLE_CELL_MAX = 70
_TABLE_MIN_CELLS = 6


def _is_table_cell(line: str, idx: int, toc_idx: set[int]) -> bool:
    s = line.strip()
    if not s or idx in toc_idx or s[0] in _BULLET_CHARS:
        return False
    if len(s) >= _TABLE_CELL_MAX or s.endswith((".", "!", "?")):
        return False
    return not _NUMBERED_HEADING_RE.match(s) and not _is_label(s)


def _render_table(cells: List[str]) -> tuple[List[str], Optional[str]]:
    """Turn flattened table cells into one sentence per row when the column count can be inferred.

    pypdf emits a table as one cell per line. Lower-case lines are wrapped continuations of the
    previous cell. If the cell count divides evenly into 3, 2, 4 or 5 columns the first row is the
    header and each following row becomes ``"<first cell>: <header2> <cell2>; <header3> <cell3>"``
    so facts stay together. When it only divides after dropping the first cell, that cell is a
    caption (e.g. "Farming topics at a glance"). Returns ``(rows, caption)``.
    """
    merged: List[str] = []
    for c in cells:
        if merged and c[:1].islower():
            merged[-1] = f"{merged[-1]} {c}"
        else:
            merged.append(c)

    for caption in (False, True):
        body = merged[1:] if caption else merged
        for cols in (3, 2, 4, 5):
            if len(body) % cols == 0 and len(body) // cols >= 2:
                header, rows = body[:cols], [body[i : i + cols] for i in range(cols, len(body), cols)]
                rendered = [
                    f"{row[0]}: " + "; ".join(f"{header[j]} {row[j]}" for j in range(1, cols)) for row in rows
                ]
                return rendered, (merged[0] if caption else None)
    return [" | ".join(merged)], None


def _group_tables(lines: List[str], toc_idx: set[int]) -> List[tuple]:
    """Return ``[("line", idx, text) | ("table", idx, rows, label)]`` with flattened tables collapsed."""
    items: List[tuple] = []
    i, n = 0, len(lines)
    while i < n:
        if _is_table_cell(lines[i], i, toc_idx):
            j = i
            while j < n and (_is_table_cell(lines[j], j, toc_idx) or not lines[j].strip()):
                j += 1
            cells = [ln.strip() for ln in lines[i:j] if ln.strip()]
            if len(cells) >= _TABLE_MIN_CELLS:
                rows, label = _render_table(cells)
                if label is None and items and items[-1][0] == "line":
                    prev = items[-1][2].strip()
                    if prev and prev[0] not in _BULLET_CHARS and not prev.endswith((".", "!", "?", ":")) and len(prev) <= 90:
                        label = re.sub(r"\s*\(.*$", "", prev).strip() or prev
                        items.pop()
                items.append(("table", i, rows, label))
                i = j
                continue
        items.append(("line", i, lines[i]))
        i += 1
    return items


def parse_units(pages: Iterable, *, cover_section: str = "Cover") -> List[Unit]:
    """Parse pages (objects with ``page_number`` and ``text``) into ordered ``Unit``s."""
    page_list = list(pages)
    headers = detect_running_headers([getattr(p, "text", "") or "" for p in page_list])

    units: List[Unit] = []
    section = cover_section
    section_no: Optional[str] = None
    sublabel = "Overview"
    kind = "overview"  # material before the first real heading is cover matter; only TOC lines are 'navigation'
    buf: List[str] = []
    buf_is_bullet = False
    buf_page = 1
    prev_len = 999

    def flush(page: int) -> None:
        nonlocal buf, buf_is_bullet
        if buf:
            text = re.sub(r"\s+", " ", " ".join(buf)).strip()
            if text:
                units.append(Unit(text, section, section_no, sublabel, buf_page, kind, buf_is_bullet))
        buf, buf_is_bullet = [], False

    for page in page_list:
        pn = int(getattr(page, "page_number", 1) or 1)
        raw_lines = [ln.rstrip() for ln in (getattr(page, "text", "") or "").splitlines()]
        lines = [ln for ln in raw_lines if ln.strip() not in headers and not _PAGE_MARKER_RE.match(ln)]
        toc_idx = _mark_toc_lines(lines)

        for item in _group_tables(lines, toc_idx):
            if item[0] == "table":
                _, _, rows, label = item
                flush(pn)
                if label:
                    sublabel = _tidy_title(label)
                for row in rows:
                    units.append(Unit(row, section, section_no, sublabel, pn, kind, True))
                prev_len = 999
                continue

            i, raw = item[1], item[2]
            stripped = raw.strip()
            if not stripped:
                continue

            is_bullet = stripped[0] in _BULLET_CHARS
            body = stripped.lstrip(_BULLET_CHARS + " ").strip() if is_bullet else stripped
            if not body:
                continue

            if i in toc_idx:
                flush(pn)
                units.append(Unit(body, "Contents", None, "Overview", pn, "navigation", True))
                continue

            m = None if is_bullet else _NUMBERED_HEADING_RE.match(stripped)
            if m:
                flush(pn)
                section_no, section = m.group(1), _tidy_title(m.group(2))
                sublabel = "Overview"
                kind = "overview" if _OVERVIEW_SECTION_RE.search(section) else "content"
                prev_len = 999
                continue

            if not is_bullet and _is_label(stripped):
                flush(pn)
                sublabel = _tidy_title(stripped).title() if stripped.isupper() else _tidy_title(stripped)
                prev_len = 999
                continue

            if _NAV_SECTION_RE.match(stripped):
                flush(pn)  # a bare "Contents" caption carries no information of its own
                continue

            if is_bullet:
                flush(pn)
                buf_page, buf_is_bullet = pn, True
                buf = [body]
            else:
                if _continues_item(buf, body, prev_len, buf_is_bullet):
                    buf.append(body)
                else:
                    flush(pn)
                    buf_page = pn
                    buf = [body]
            prev_len = len(body)

    flush(page_list[-1].page_number if page_list else 1)
    return units


def _continues_item(buf: List[str], body: str, prev_len: int, in_bullet: bool) -> bool:
    """Decide whether a non-bullet line is the wrapped continuation of the buffered item."""
    if not buf:
        return False
    if body[0].islower():
        return True
    ended = buf[-1].rstrip().endswith((".", "!", "?"))
    if ended and prev_len < 70:
        return False  # short sentence-final line followed by a Capitalised start: new paragraph
    if not in_bullet and len(buf) == 1 and prev_len < 45:
        return False  # title-like line (e.g. "Advisory ≠ Approval") followed by body text
    return True


def has_document_structure(units: List[Unit], min_sections: int = 2) -> bool:
    """True when at least ``min_sections`` distinct real (numbered) sections were recovered."""
    return len({u.section for u in units if u.section_no and u.kind != "navigation"}) >= min_sections
